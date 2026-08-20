"""Neural sphere: bounded module with local surface physics.

Points sit on a unit sphere. Each point's next state depends on itself,
its K nearest neighbors, and its own incoming x. Distant points are not
in that equation. Information crosses the sphere only by multi-hop
propagation.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch

from kernel.permissions import Field, Origin
from kernel.signal import EmissionRequest, Signal, payload_is_safe
from kernel.sockets import ENV_OUTPUT, SOCKET_ACCESS, Access
from substrate.module import ActivationContext, Module, PlasticityContext
from substrate.plasticity import LocalPlasticity, PlasticityConfig, _clip
from substrate.sphere_geometry import (
    DEFAULT_KNN_RECOMPUTE_EVERY,
    DEFAULT_NEIGHBORS,
    EXACT_KNN_V1,
    GEOMETRY_FIBONACCI_V1,
    build_geometry,
    geometry_spread_metrics,
    geometry_step,
    mean_cosine_displacement,
    nearest_neighbors,
    neighbor_identity_turnover,
    remap_neighbor_weights,
)


def apply_local_gain_bound(
    w_h_self: torch.Tensor,
    W_h_local: torch.Tensor,
    radius: float,
) -> None:
    """Substrate bound: per-point incoming |self| + |neighbors| ≤ radius."""
    incoming = w_h_self.abs()
    if W_h_local.ndim == 2 and W_h_local.shape[1] > 0:
        incoming = incoming + W_h_local.abs().sum(dim=1)
    factor = (float(radius) / incoming.clamp(min=1e-8)).clamp(max=1.0)
    w_h_self.mul_(factor)
    if W_h_local.ndim == 2 and W_h_local.shape[1] > 0:
        W_h_local.mul_(factor.unsqueeze(1))


def _init_local_recurrent(
    n: int,
    k: int,
    radius: float,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    w_self = torch.randn(n, generator=generator, device=device, dtype=dtype) * 0.1
    if k <= 0:
        w_local = torch.zeros(n, 0, device=device, dtype=dtype)
    else:
        w_local = torch.randn(n, k, generator=generator, device=device, dtype=dtype) * 0.1
    apply_local_gain_bound(w_self, w_local, radius)
    return w_self, w_local


def _channel_mse(due: torch.Tensor, actual: torch.Tensor, n_ch: int = 4) -> list[float] | None:
    n = min(due.numel(), actual.numel())
    if n < n_ch:
        return None
    width = n // n_ch
    if width <= 0:
        return None
    out: list[float] = []
    for i in range(n_ch):
        sl = slice(i * width, (i + 1) * width)
        out.append(float(torch.mean((due[sl] - actual[sl]) ** 2).item()))
    return out


class NeuralSphere(Module):
    def __init__(
        self,
        module_id: int,
        name: str,
        n_points: int,
        *,
        field: Field,
        origin: Origin,
        protected: bool = False,
        anchor: bool = False,
        device: torch.device,
        dtype: torch.dtype,
        leak: float = 0.2,
        spectral_radius: float = 0.9,
        emission_threshold: float = 1.0e-4,
        generator: torch.Generator,
        plasticity: PlasticityConfig | None = None,
        sphere_neighbors: int = DEFAULT_NEIGHBORS,
        sphere_geometry: str = GEOMETRY_FIBONACCI_V1,
        learnable_geometry: bool = False,
        lr_geom: float = 1.0e-4,
        knn_recompute_every: int = DEFAULT_KNN_RECOMPUTE_EVERY,
        knn_algorithm: str = EXACT_KNN_V1,
    ) -> None:
        super().__init__(
            module_id,
            name,
            n_points,
            field=field,
            origin=origin,
            protected=protected,
            anchor=anchor,
            device=device,
            dtype=dtype,
        )
        self.leak = leak
        # r_i in [0,1]: retain H (1) vs overwrite with dynamics (0). Init = 1-leak
        # so the fixed-leak formula is the special case r_i = 1-λ.
        self.r = torch.full((n_points,), 1.0 - leak, device=device, dtype=dtype)
        self.emission_threshold = emission_threshold
        self.spectral_radius = float(spectral_radius)
        self.sphere_geometry = sphere_geometry
        self.sphere_neighbors = int(sphere_neighbors)
        self.learnable_geometry = bool(learnable_geometry)
        self.lr_geom = float(lr_geom) if self.learnable_geometry else 0.0
        self.knn_recompute_every = max(1, int(knn_recompute_every))
        self.knn_algorithm = knn_algorithm
        self._geom_steps = 0
        coords, neighbors = build_geometry(n_points, self.sphere_neighbors, sphere_geometry)
        self.coords = coords.to(device=device, dtype=dtype)
        self.neighbors = neighbors.to(device=device)
        self.k_neighbors = int(self.neighbors.shape[1])
        # Diagnostics only. Not hashed, not a faculty.
        self._geom_coords0 = self.coords.detach().clone()
        self._geom_neighbors0 = self.neighbors.detach().clone()
        self._knn_rebuilds = 0
        self._geom_churn: List[float] = []
        self._geom_cumul: List[float] = []
        self._geom_concentration: List[float] = []
        self._geom_nn_cosine: List[float] = []
        self._geom_displacement: List[float] = []
        self.w_h_self, self.W_h_local = _init_local_recurrent(
            n_points,
            self.k_neighbors,
            spectral_radius,
            generator,
            device,
            dtype,
        )
        self.w_x = torch.ones(n_points, device=device, dtype=dtype)
        self.w_pred_self = torch.zeros(n_points, device=device, dtype=dtype)
        self.W_pred_local = torch.zeros(
            n_points, self.k_neighbors, device=device, dtype=dtype
        )
        self.b = torch.zeros(n_points, device=device, dtype=dtype)
        self.port_gain = torch.ones(n_points, device=device, dtype=dtype)
        self._plasticity = LocalPlasticity(plasticity or PlasticityConfig())
        self.is_router = False
        self.W_r: torch.Tensor | None = None
        self.b_r: torch.Tensor | None = None
        # Pointwise external actuators. Far-side information must propagate.
        self.act_gain: Dict[str, torch.Tensor] = {}
        self.act_bias: Dict[str, torch.Tensor] = {}
        self._act_seed = int(generator.initial_seed())
        self._act_seq = 0
        self._act_H: torch.Tensor | None = None
        self._act_eps: torch.Tensor | None = None
        self._act_raw_abs: float = 0.0
        self._act_eff_abs: float = 0.0
        self._act_saturated: bool = False
        self._act_zero_change: bool = False
        self._route_feat: torch.Tensor | None = None
        self._route_logits: torch.Tensor | None = None
        self._route_chosen: torch.Tensor | None = None
        self._route_ema_l: float = 0.0
        self._pending_x: torch.Tensor | None = None
        self._open_prediction: torch.Tensor | None = None
        self._open_prediction_state: torch.Tensor | None = None
        self._prediction_due: torch.Tensor | None = None
        self._prediction_state_due: torch.Tensor | None = None
        self._open_hprev: torch.Tensor | None = None
        self._open_hhat: torch.Tensor | None = None
        self._hprev_due: torch.Tensor | None = None
        self._hhat_due: torch.Tensor | None = None
        self._last_hhat: torch.Tensor | None = None
        self._last_prediction_mse: float | None = None
        self._last_channel_mse: list[float] | None = None

    def accumulate_input(self, projected: torch.Tensor) -> None:
        if projected.numel() != self.n_points:
            # Harmonic projection should already have matched sizes.
            n = min(projected.numel(), self.n_points)
            padded = torch.zeros(self.n_points, device=self.device, dtype=self.dtype)
            padded[:n] = projected[:n]
            projected = padded
        if self._pending_x is None:
            self._pending_x = projected * self.port_gain
        else:
            self._pending_x = self._pending_x + projected * self.port_gain

    def normalize_local_recurrence(self) -> None:
        """Re-apply the local recurrent gain bound. Substrate physics, not a faculty."""
        apply_local_gain_bound(self.w_h_self, self.W_h_local, self.spectral_radius)

    def neighbor_values(self, H: torch.Tensor) -> torch.Tensor:
        if self.k_neighbors <= 0:
            return H.new_zeros(H.shape[0], 0)
        return H[self.neighbors]

    def one_hop_from(self, src: int) -> set[int]:
        """Points whose next pre-activation can read H[src]."""
        reached = {int(src)}
        if self.k_neighbors > 0:
            mask = self.neighbors == int(src)
            ids = mask.any(dim=1).nonzero(as_tuple=False).view(-1).tolist()
            reached.update(int(i) for i in ids)
        return reached

    def form_prediction(self, H: torch.Tensor | None = None) -> torch.Tensor:
        state = self.H if H is None else H
        acc = torch.zeros_like(state)
        if self.k_neighbors > 0:
            acc = (self.W_pred_local * self.neighbor_values(state)).sum(dim=1)
        return self.w_pred_self * state + acc

    def dynamics(self, x: torch.Tensor) -> torch.Tensor:
        rec = self.w_h_self * self.H
        if self.k_neighbors > 0:
            rec = rec + (self.W_h_local * self.neighbor_values(self.H)).sum(dim=1)
        pre = rec + self.w_x * x + self.b
        pre = torch.clamp(pre, -20.0, 20.0)
        h_new = torch.tanh(pre)
        self._last_hhat = h_new.detach().clone()
        # Residual interface drive so an external impulse is not crushed by
        # a single leaky step before it can leave the sphere.
        # r=1-leak recovers the original scalar-leak mix.
        h = self.r * self.H + (1.0 - self.r) * h_new + 0.25 * x
        return torch.clamp(h, -1.0, 1.0)

    def activate(
        self, incoming: Sequence[Signal], ctx: ActivationContext
    ) -> List[EmissionRequest]:
        x = self._pending_x
        if x is None:
            x = torch.zeros(self.n_points, device=self.device, dtype=self.dtype)
            if incoming:
                # Fallback if the kernel did not pre-project (unit tests).
                acc = torch.zeros_like(x)
                for sig in incoming:
                    n = min(sig.payload.numel(), self.n_points)
                    acc[:n] += sig.payload[:n]
                x = acc * self.port_gain
        self._last_H = self.H.detach().clone()
        self._last_input = x.detach().clone()
        # Due prediction is from the previous activation of *this* sphere.
        self._prediction_due = (
            None if self._open_prediction is None else self._open_prediction.detach().clone()
        )
        self._prediction_state_due = (
            None
            if self._open_prediction_state is None
            else self._open_prediction_state.detach().clone()
        )
        self._hprev_due = None if self._open_hprev is None else self._open_hprev.detach().clone()
        self._hhat_due = None if self._open_hhat is None else self._open_hhat.detach().clone()
        self.H = self.dynamics(x)
        self._pending_x = None
        self._activation_count += 1
        # Measurement only: L = ||P_{t-1} - X_t||^2. Not a reward. P_t is
        # formed after apply_plasticity updates W_pred.
        self._last_prediction_mse = None
        self._last_channel_mse = None
        if self._prediction_due is not None:
            due = self._prediction_due
            n = min(due.numel(), x.numel())
            self._last_prediction_mse = float(torch.mean((due[:n] - x[:n]) ** 2).item())
            self._last_channel_mse = _channel_mse(due, x) if self.name == "Input" else None

        external = any(
            socket.startswith("env.") or socket.startswith("kernel.")
            for _, socket in ctx.allowed_destinations
        )
        if self.H.abs().max().item() < self.emission_threshold and not external:
            return []

        requests: List[EmissionRequest] = []
        for dest_id, dest_socket in ctx.allowed_destinations:
            payload = self.payload_for(dest_socket)
            if not payload_is_safe(payload):
                continue
            requests.append(
                EmissionRequest(
                    source_socket="interface",
                    destination_module=dest_id,
                    destination_socket=dest_socket,
                    payload=payload,
                    delay=1,
                )
            )
        return requests

    def ensure_actuator(self, socket_name: str) -> None:
        """Pointwise identity-init: Y = clamp(gain * H + bias)."""
        n = self.n_points
        existing = self.act_gain.get(socket_name)
        if existing is not None and existing.numel() == n:
            if socket_name in self.act_bias and self.act_bias[socket_name].numel() == n:
                return
        self.act_gain[socket_name] = torch.ones(n, device=self.device, dtype=self.dtype)
        self.act_bias[socket_name] = torch.zeros(n, device=self.device, dtype=self.dtype)

    def payload_for(self, dest_socket: str) -> torch.Tensor:
        """Y = clamp(gain * H + bias) for emit sockets; H for internal dests."""
        legal = SOCKET_ACCESS.get(dest_socket)
        if legal is not None and Access.EMIT in legal:
            self.ensure_actuator(dest_socket)
            y = self.act_gain[dest_socket] * self.H + self.act_bias[dest_socket]
            if dest_socket == ENV_OUTPUT:
                return self._explore_env_output(y)
            return torch.clamp(y, -1.0, 1.0).detach().clone()
        return self.H.detach().clone()

    def _action_width(self, n: int) -> int:
        dims = int(self._plasticity.config.actuator_action_dims)
        if dims <= 0:
            return n
        return min(n, max(0, dims))

    def _explore_env_output(self, y: torch.Tensor) -> torch.Tensor:
        cfg = self._plasticity.config
        sigma = float(cfg.actuator_exploration)
        base = torch.clamp(y, -1.0, 1.0)
        width = self._action_width(base.numel())
        if sigma <= 0 and float(cfg.lr_goal_actuator) <= 0:
            return base.detach().clone()
        raw = torch.zeros_like(base)
        if sigma > 0:
            self._act_seq += 1
            gen = torch.Generator(device="cpu")
            gen.manual_seed((self._act_seed + self._act_seq * 104729) & 0xFFFFFFFF)
            if width > 0:
                noise = torch.randn(width, generator=gen, dtype=torch.float32) * sigma
                raw[:width] = noise.to(device=base.device, dtype=base.dtype)
        explored = torch.clamp(base + raw, -1.0, 1.0)
        effective = explored - base
        self._act_H = self.H.detach().clone()
        self._act_eps = effective.detach().clone()
        if width > 0:
            self._act_raw_abs = float(raw[:width].abs().mean().item())
            self._act_eff_abs = float(effective[:width].abs().mean().item())
            self._act_saturated = bool((base[:width].abs() >= 1.0 - 1.0e-6).any().item())
            self._act_zero_change = bool(effective[:width].abs().max().item() < 1.0e-12)
        else:
            self._act_raw_abs = 0.0
            self._act_eff_abs = 0.0
            self._act_saturated = False
            self._act_zero_change = True
        return explored.detach().clone()

    def last_actuator_stats(self) -> dict | None:
        if self._act_H is None or self._act_eps is None:
            return None
        return {
            "saturated": bool(self._act_saturated),
            "raw_abs": float(self._act_raw_abs),
            "eff_abs": float(self._act_eff_abs),
            "zero_change": bool(self._act_zero_change),
        }

    def apply_actuator_progress(self, progress: float) -> None:
        """Local: s = ||e_t||^2 - ||e_{t+1}||^2 credits effective δa.

        δa = clamp(base+ε) - clamp(base). Unused saturated noise is 0.
        Updates only the env.output head. Not a kernel reward.
        """
        cfg = self._plasticity.config
        eta = float(cfg.lr_goal_actuator)
        if not cfg.enabled or eta <= 0:
            return
        if self.frozen:
            return
        if self._act_H is None or self._act_eps is None:
            return
        self.ensure_actuator(ENV_OUTPUT)
        gain = self.act_gain[ENV_OUTPUT]
        bias = self.act_bias[ENV_OUTPUT]
        h = self._act_H
        delta = self._act_eps
        if h.numel() != gain.numel() or delta.numel() != gain.numel():
            return
        s = float(progress)
        gain += eta * _clip(s * delta * h, cfg.max_delta)
        bias += eta * _clip(s * delta, cfg.max_delta)

    def apply_plasticity(self, ctx: PlasticityContext) -> None:
        del ctx
        if not self.frozen and self._plasticity.config.enabled:
            actual = self._last_input
            if actual is not None and actual.numel() != self.n_points:
                padded = torch.zeros(self.n_points, device=self.device, dtype=self.dtype)
                n = min(actual.numel(), self.n_points)
                padded[:n] = actual[:n]
                actual = padded
            due_p = self._prediction_due
            due_h = self._prediction_state_due
            due_hprev = self._hprev_due
            due_hhat = self._hhat_due
            if due_p is not None and due_p.numel() != self.n_points:
                padded = torch.zeros(self.n_points, device=self.device, dtype=self.dtype)
                n = min(due_p.numel(), self.n_points)
                padded[:n] = due_p[:n]
                due_p = padded
            if due_h is not None and due_h.numel() != self.n_points:
                padded = torch.zeros(self.n_points, device=self.device, dtype=self.dtype)
                n = min(due_h.numel(), self.n_points)
                padded[:n] = due_h[:n]
                due_h = padded
            self._plasticity.update(
                w_h_self=self.w_h_self,
                W_h_local=self.W_h_local,
                w_x=self.w_x,
                w_pred_self=self.w_pred_self,
                W_pred_local=self.W_pred_local,
                neighbors=self.neighbors,
                b=self.b,
                H_pre=self._last_H,
                H_post=self.H,
                x_in=self._last_input,
                prediction_due=due_p,
                prediction_state_due=due_h,
                actual=actual,
                r=self.r,
                hprev_due=due_hprev,
                hhat_due=due_hhat,
            )
            self.normalize_local_recurrence()
        if not self.frozen:
            self._update_geometry()
        # Form P_t after any predictor update so the stored prediction uses
        # the current predictor, not a one-step-stale copy.
        self._open_prediction = self.form_prediction().detach().clone()
        self._open_prediction_state = self.H.detach().clone()
        self._open_hprev = None if self._last_H is None else self._last_H.detach().clone()
        self._open_hhat = None if self._last_hhat is None else self._last_hhat.detach().clone()
        self._prediction_due = None
        self._prediction_state_due = None
        self._hprev_due = None
        self._hhat_due = None

    def _update_geometry(self) -> None:
        """Move surface coords; rebuild exact KNN on a schedule; remap weights."""
        if not self.learnable_geometry or self.lr_geom <= 0:
            return
        old_nb = self.neighbors
        new_coords = geometry_step(self.coords, old_nb, self.H, self.lr_geom)
        self._geom_steps += 1
        if self._geom_steps % self.knn_recompute_every == 0:
            new_nb = nearest_neighbors(
                new_coords, self.sphere_neighbors, algorithm=self.knn_algorithm
            )
            if new_nb.device != old_nb.device:
                new_nb = new_nb.to(device=old_nb.device)
            if new_nb.shape != old_nb.shape or not torch.equal(new_nb, old_nb):
                self.W_h_local = remap_neighbor_weights(old_nb, new_nb, self.W_h_local)
                self.W_pred_local = remap_neighbor_weights(old_nb, new_nb, self.W_pred_local)
                self.neighbors = new_nb
                self.k_neighbors = int(new_nb.shape[1])
                self.normalize_local_recurrence()
            self._record_geometry_rebuild(old_nb, self.neighbors, new_coords)
        self.coords = new_coords

    def _record_geometry_rebuild(
        self,
        old_nb: torch.Tensor,
        new_nb: torch.Tensor,
        coords: torch.Tensor,
    ) -> None:
        self._knn_rebuilds += 1
        spread = geometry_spread_metrics(coords, new_nb)
        self._geom_churn.append(neighbor_identity_turnover(old_nb, new_nb))
        self._geom_cumul.append(neighbor_identity_turnover(self._geom_neighbors0, new_nb))
        self._geom_concentration.append(float(spread["concentration"]))
        self._geom_nn_cosine.append(float(spread["mean_nn_cosine"]))
        self._geom_displacement.append(mean_cosine_displacement(coords, self._geom_coords0))

    def reset_state(self) -> None:
        super().reset_state()
        self._open_prediction = None
        self._open_prediction_state = None
        self._prediction_due = None
        self._prediction_state_due = None
        self._open_hprev = None
        self._open_hhat = None
        self._hprev_due = None
        self._hhat_due = None
        self._last_hhat = None
        self._pending_x = None
        self._last_prediction_mse = None
        self._last_channel_mse = None
        self._route_feat = None
        self._route_logits = None
        self._route_chosen = None
        self._act_H = None
        self._act_eps = None
        self._act_raw_abs = 0.0
        self._act_eff_abs = 0.0
        self._act_saturated = False
        self._act_zero_change = False

    def ensure_router(self, n_routes: int, generator: torch.Generator | None = None) -> None:
        """One learned score per outgoing internal route. Input is [H; P]."""
        self.is_router = True
        cols = 2 * self.n_points
        if self.W_r is not None and self.W_r.shape[0] >= n_routes and self.W_r.shape[1] == cols:
            return
        g = 0.1 / (cols ** 0.5)
        w = torch.empty(n_routes, cols, device=self.device, dtype=self.dtype)
        if generator is None:
            w.normal_(0.0, g)
        else:
            w.normal_(0.0, g, generator=generator)
        if self.W_r is not None:
            r = min(n_routes, self.W_r.shape[0])
            c = min(cols, self.W_r.shape[1])
            w[:r, :c] = self.W_r[:r, :c]
        self.W_r = w
        b = torch.zeros(n_routes, device=self.device, dtype=self.dtype)
        if self.b_r is not None:
            b[: min(n_routes, self.b_r.numel())] = self.b_r[: min(n_routes, self.b_r.numel())]
        self.b_r = b

    def route_logits(self, n_routes: int, *, use_prediction: bool) -> torch.Tensor:
        if self.W_r is None or self.b_r is None:
            self.ensure_router(n_routes)
        assert self.W_r is not None and self.b_r is not None
        zeros = torch.zeros(self.n_points, device=self.device, dtype=self.dtype)
        pred = self._open_prediction if (use_prediction and self._open_prediction is not None) else zeros
        feat = torch.cat([self.H.flatten(), pred.flatten()])
        self._route_feat = feat.detach().clone()
        z = self.W_r[:n_routes] @ feat + self.b_r[:n_routes]
        self._route_logits = z.detach().clone()
        return z

    def select_routes(self, n_routes: int, scores: torch.Tensor, threshold: float) -> List[int]:
        chosen = [i for i in range(n_routes) if float(scores[i].item()) > threshold]
        if not chosen:
            chosen = [int(torch.argmax(scores).item())]
        mask = torch.zeros(n_routes, device=self.device, dtype=self.dtype)
        for i in chosen:
            mask[i] = 1.0
        self._route_chosen = mask
        return chosen

    def apply_routing_update(self, loss: float, lr: float) -> None:
        """Local: Output's own prediction error credits the previous route choice."""
        if self.W_r is None or self.b_r is None:
            return
        if self._route_feat is None or self._route_logits is None or self._route_chosen is None:
            return
        if lr <= 0:
            return
        if self._route_feat.numel() != self.W_r.shape[1]:
            return
        advantage = loss - self._route_ema_l
        self._route_ema_l = 0.9 * self._route_ema_l + 0.1 * loss
        logits = self._route_logits
        stable = logits - logits.max()
        softmax = torch.exp(stable)
        softmax = softmax / softmax.sum().clamp(min=1e-8)
        grad_z = self._route_chosen - softmax
        # Lower loss than baseline: reinforce chosen. Higher: punish.
        self.W_r[: logits.numel()] -= lr * advantage * torch.outer(grad_z, self._route_feat)
        self.b_r[: logits.numel()] -= lr * advantage * grad_z

    def parameters(self) -> Dict[str, torch.Tensor]:
        params = {
            "w_h_self": self.w_h_self,
            "W_h_local": self.W_h_local,
            "w_x": self.w_x,
            "w_pred_self": self.w_pred_self,
            "W_pred_local": self.W_pred_local,
            "b": self.b,
            "r": self.r,
            "port_gain": self.port_gain,
        }
        if self.learnable_geometry:
            params["coords"] = self.coords
        if self.W_r is not None:
            params["W_r"] = self.W_r
        if self.b_r is not None:
            params["b_r"] = self.b_r
        for socket_name in sorted(self.act_gain):
            params[f"act_gain:{socket_name}"] = self.act_gain[socket_name]
            bias = self.act_bias.get(socket_name)
            if bias is not None:
                params[f"act_bias:{socket_name}"] = bias
        return params

    def state_tensors(self) -> Dict[str, torch.Tensor]:
        tensors = super().state_tensors()
        if self.learnable_geometry:
            tensors["neighbors"] = self.neighbors
            if self._geom_steps:
                tensors["_geom_steps"] = torch.tensor(
                    [self._geom_steps], device=self.device, dtype=self.dtype
                )
        if self._last_input is not None:
            tensors["_last_input"] = self._last_input
        if self._open_prediction is not None:
            tensors["_open_prediction"] = self._open_prediction
        if self._open_prediction_state is not None:
            tensors["_open_prediction_state"] = self._open_prediction_state
        if self._open_hprev is not None:
            tensors["_open_hprev"] = self._open_hprev
        if self._open_hhat is not None:
            tensors["_open_hhat"] = self._open_hhat
        if self.is_router:
            tensors["_route_ema_l"] = torch.tensor(
                [self._route_ema_l], device=self.device, dtype=self.dtype
            )
        if self._route_feat is not None:
            tensors["_route_feat"] = self._route_feat
        if self._route_logits is not None:
            tensors["_route_logits"] = self._route_logits
        if self._route_chosen is not None:
            tensors["_route_chosen"] = self._route_chosen
        if self._act_seq:
            tensors["_act_seq"] = torch.tensor(
                [self._act_seq], device=self.device, dtype=self.dtype
            )
        if self._act_H is not None:
            tensors["_act_H"] = self._act_H
        if self._act_eps is not None:
            tensors["_act_eps"] = self._act_eps
        return tensors

    def load_tensors(self, tensors: Dict[str, torch.Tensor]) -> None:
        packed = dict(tensors)
        ema = packed.pop("_route_ema_l", None)
        act_seq = packed.pop("_act_seq", None)
        act_h = packed.pop("_act_H", None)
        act_eps = packed.pop("_act_eps", None)
        act_keys = [
            key
            for key in packed
            if key.startswith("act_gain:") or key.startswith("act_bias:")
        ]
        for key in act_keys:
            value = packed.pop(key)
            socket_name = key.split(":", 1)[1]
            self.ensure_actuator(socket_name)
            tensor = value.to(device=self.device, dtype=self.dtype).flatten()
            if tensor.numel() != self.n_points:
                continue
            if key.startswith("act_gain:"):
                self.act_gain[socket_name] = tensor
            else:
                self.act_bias[socket_name] = tensor
        packed.pop("W_h", None)
        packed.pop("W_x", None)
        packed.pop("W_pred", None)
        neighbors = packed.pop("neighbors", None)
        geom_steps = packed.pop("_geom_steps", None)
        super().load_tensors(packed)
        if neighbors is not None:
            self.neighbors = neighbors.to(device=self.device, dtype=torch.int64)
            self.k_neighbors = int(self.neighbors.shape[1])
        elif self.learnable_geometry:
            self.neighbors = nearest_neighbors(self.coords, self.sphere_neighbors).to(
                device=self.device
            )
            self.k_neighbors = int(self.neighbors.shape[1])
        if ema is not None:
            self._route_ema_l = float(torch.as_tensor(ema).reshape(-1)[0].item())
        if act_seq is not None:
            self._act_seq = int(torch.as_tensor(act_seq).reshape(-1)[0].item())
        if act_h is not None:
            self._act_H = act_h.to(device=self.device, dtype=self.dtype)
        if act_eps is not None:
            self._act_eps = act_eps.to(device=self.device, dtype=self.dtype)
        if geom_steps is not None:
            self._geom_steps = int(torch.as_tensor(geom_steps).reshape(-1)[0].item())
        if self.W_r is not None:
            self.is_router = True
