"""Neural sphere: a bounded recurrent module with an interface surface.

'Spherical' means (1) bounded module, (2) interface points, (3) recurrent
internal computation, (4) structured inter-sphere projections. Literal 3D
geometry is not required and is deferred.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch

from kernel.permissions import Field, Origin
from kernel.signal import EmissionRequest, Signal, payload_is_safe
from substrate.module import ActivationContext, Module, PlasticityContext
from substrate.plasticity import LocalPlasticity, PlasticityConfig


def _spectral_scale(
    w: torch.Tensor, radius: float, generator: torch.Generator
) -> torch.Tensor:
    # Random Gaussian, then scale so the largest |eigenvalue| equals radius.
    n = w.shape[0]
    drawn = torch.randn(n, n, generator=generator, device=w.device, dtype=w.dtype)
    # Symmetric part is enough for a well-defined real spectrum and is
    # cheaper/more stable than a full eigendecomposition of a non-symmetric draw.
    w.copy_(0.5 * (drawn + drawn.T))
    eig = torch.linalg.eigvalsh(w)
    spec = eig.abs().max().clamp(min=1e-8)
    w.mul_(radius / spec)
    return w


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
        self.emission_threshold = emission_threshold
        self.W_h = torch.empty(n_points, n_points, device=device, dtype=dtype)
        _spectral_scale(self.W_h, spectral_radius, generator)
        g = 0.5 / (n_points ** 0.5)
        self.W_x = torch.randn(
            n_points, n_points, generator=generator, device=device, dtype=dtype
        ) * g
        self.W_pred = torch.zeros(n_points, n_points, device=device, dtype=dtype)
        self.b = torch.zeros(n_points, device=device, dtype=dtype)
        self.port_gain = torch.ones(n_points, device=device, dtype=dtype)
        self._plasticity = LocalPlasticity(plasticity or PlasticityConfig())
        self._pending_x: torch.Tensor | None = None
        self._open_prediction: torch.Tensor | None = None
        self._open_prediction_state: torch.Tensor | None = None
        self._prediction_due: torch.Tensor | None = None
        self._prediction_state_due: torch.Tensor | None = None
        self._last_prediction_mse: float | None = None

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

    def dynamics(self, x: torch.Tensor) -> torch.Tensor:
        pre = self.W_h @ self.H + self.W_x @ x + self.b
        pre = torch.clamp(pre, -20.0, 20.0)
        h_new = torch.tanh(pre)
        # Residual interface drive so an external impulse is not crushed by
        # a single leaky step before it can leave the sphere.
        h = (1.0 - self.leak) * self.H + self.leak * h_new + 0.25 * x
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
        self.H = self.dynamics(x)
        self._pending_x = None
        self._activation_count += 1
        # Measurement only: L = ||P_{t-1} - X_t||^2. Not a reward. P_t is
        # formed after apply_plasticity updates W_pred.
        self._last_prediction_mse = None
        if self._prediction_due is not None:
            due = self._prediction_due
            n = min(due.numel(), x.numel())
            self._last_prediction_mse = float(torch.mean((due[:n] - x[:n]) ** 2).item())

        external = any(
            socket.startswith("env.") or socket.startswith("kernel.")
            for _, socket in ctx.allowed_destinations
        )
        if self.H.abs().max().item() < self.emission_threshold and not external:
            return []

        requests: List[EmissionRequest] = []
        payload = self.H.detach().clone()
        if not payload_is_safe(payload):
            return []
        for dest_id, dest_socket in ctx.allowed_destinations:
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
                W_h=self.W_h,
                W_x=self.W_x,
                W_pred=self.W_pred,
                b=self.b,
                H_pre=self._last_H,
                H_post=self.H,
                x_in=self._last_input,
                prediction_due=due_p,
                prediction_state_due=due_h,
                actual=actual,
            )
        # Form P_t after any W_pred update so the stored prediction uses
        # the current predictor, not a one-step-stale copy.
        self._open_prediction = (self.W_pred @ self.H).detach().clone()
        self._open_prediction_state = self.H.detach().clone()
        self._prediction_due = None
        self._prediction_state_due = None

    def reset_state(self) -> None:
        super().reset_state()
        self._open_prediction = None
        self._open_prediction_state = None
        self._prediction_due = None
        self._prediction_state_due = None
        self._pending_x = None
        self._last_prediction_mse = None

    def parameters(self) -> Dict[str, torch.Tensor]:
        return {
            "W_h": self.W_h,
            "W_x": self.W_x,
            "W_pred": self.W_pred,
            "b": self.b,
            "port_gain": self.port_gain,
        }

    def state_tensors(self) -> Dict[str, torch.Tensor]:
        tensors = super().state_tensors()
        if self._last_input is not None:
            tensors["_last_input"] = self._last_input
        if self._open_prediction is not None:
            tensors["_open_prediction"] = self._open_prediction
        if self._open_prediction_state is not None:
            tensors["_open_prediction_state"] = self._open_prediction_state
        return tensors
