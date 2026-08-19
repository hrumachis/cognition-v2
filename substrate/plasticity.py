"""Local multi-signal plasticity. No universal scalar reward.

Each sphere updates from locally available information:

    ΔΘ_i = U_i(H_i, S_in, S_out, S_modulatory, Δt)

Prediction, retention, reconstruction, and Hebbian updates may only
touch a point's self-weight and its geometric neighbors. Plasticity may
modify an edge. It may not invent a non-neighbor edge.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class PlasticityConfig:
    enabled: bool = False
    lr_pred: float = 1.0e-3
    lr_r: float = 0.0
    lr_recon: float = 0.0
    lr_hebb: float = 0.0
    hebb_decay: float = 1.0e-4
    homeostatic_rate: float = 0.0
    homeostatic_target: float = 0.3
    max_delta: float = 1.0e-2
    # Goal-relative env.output actuator. Defaults 0 so P0–P4A are unchanged.
    lr_goal_actuator: float = 0.0
    actuator_exploration: float = 0.0
    actuator_action_dims: int = 0


class LocalPlasticity:
    def __init__(self, config: PlasticityConfig) -> None:
        self.config = config

    def update(
        self,
        *,
        w_h_self: torch.Tensor,
        W_h_local: torch.Tensor,
        w_x: torch.Tensor,
        w_pred_self: torch.Tensor,
        W_pred_local: torch.Tensor,
        neighbors: torch.Tensor,
        b: torch.Tensor,
        H_pre: torch.Tensor,
        H_post: torch.Tensor,
        x_in: torch.Tensor | None,
        prediction_due: torch.Tensor | None,
        prediction_state_due: torch.Tensor | None,
        actual: torch.Tensor | None,
        r: torch.Tensor | None = None,
        hprev_due: torch.Tensor | None = None,
        hhat_due: torch.Tensor | None = None,
    ) -> None:
        del b
        cfg = self.config
        if not cfg.enabled:
            return
        k = int(neighbors.shape[1]) if neighbors.ndim == 2 else 0

        # Retention first, while the predictor is still the one that formed P_{t-1}.
        if (
            cfg.lr_r > 0
            and r is not None
            and hprev_due is not None
            and hhat_due is not None
            and prediction_due is not None
            and actual is not None
            and r.numel() == hprev_due.numel() == hhat_due.numel()
        ):
            err = prediction_due - actual
            if err.numel() == w_pred_self.numel():
                dH = w_pred_self * err
                if k > 0:
                    src = (W_pred_local * err.unsqueeze(1)).reshape(-1)
                    dH.scatter_add_(0, neighbors.reshape(-1), src)
                grad_r = dH * (hprev_due - hhat_due)
                r -= _clip(cfg.lr_r * grad_r, cfg.max_delta)
                r.clamp_(0.0, 1.0)

        if (
            cfg.lr_pred > 0
            and prediction_due is not None
            and prediction_state_due is not None
            and actual is not None
            and err_ok(prediction_due, actual, prediction_state_due)
        ):
            err = prediction_due - actual
            h = prediction_state_due
            w_pred_self -= cfg.lr_pred * _clip(err * h, cfg.max_delta)
            if k > 0:
                nbr = h[neighbors]
                w_pred_local_grad = err.unsqueeze(1) * nbr
                W_pred_local -= cfg.lr_pred * _clip(w_pred_local_grad, cfg.max_delta)

        if cfg.lr_recon > 0 and x_in is not None and x_in.numel() == w_x.numel():
            recon = w_x * H_pre
            rerr = recon - x_in
            w_x -= cfg.lr_recon * _clip(rerr * H_pre, cfg.max_delta)

        if cfg.lr_hebb > 0:
            w_h_self += cfg.lr_hebb * _clip(
                H_post * H_pre - cfg.hebb_decay * w_h_self, cfg.max_delta
            )
            if k > 0:
                hebb_local = H_post.unsqueeze(1) * H_pre[neighbors]
                W_h_local += cfg.lr_hebb * _clip(
                    hebb_local - cfg.hebb_decay * W_h_local, cfg.max_delta
                )

        if cfg.homeostatic_rate > 0:
            activity = H_post.abs().mean()
            scale = 1.0 + cfg.homeostatic_rate * (cfg.homeostatic_target - activity)
            factor = float(scale.clamp(0.99, 1.01))
            w_h_self.mul_(factor)
            W_h_local.mul_(factor)


def err_ok(prediction_due: torch.Tensor, actual: torch.Tensor, state: torch.Tensor) -> bool:
    return prediction_due.numel() == actual.numel() == state.numel()


def _clip(grad: torch.Tensor, max_delta: float) -> torch.Tensor:
    return torch.clamp(grad, -max_delta, max_delta)


def prediction_error(pred: torch.Tensor, actual: torch.Tensor) -> float:
    """External measurement helper. Not a kernel reward."""
    if pred.shape != actual.shape:
        n = min(pred.numel(), actual.numel())
        pred = pred[:n]
        actual = actual[:n]
    return float(F.mse_loss(pred, actual).item())
