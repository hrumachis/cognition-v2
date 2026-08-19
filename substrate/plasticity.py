"""Local multi-signal plasticity. No universal scalar reward.

Each sphere updates from locally available information:

    ΔΘ_i = U_i(H_i, S_in, S_out, S_modulatory, Δt)

Initial mechanisms:
- local next-*activation* prediction (stored P_{t-1} vs this X_t)
- reconstruction of the current input
- correlation / Hebbian-like updates
- homeostatic activity regulation

Plasticity is later intended to become evolvable; this file is the
Phase-1 mechanism, not a sacred update rule.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class PlasticityConfig:
    enabled: bool = False
    lr_pred: float = 1.0e-3
    lr_recon: float = 5.0e-4
    lr_hebb: float = 1.0e-4
    hebb_decay: float = 1.0e-4
    homeostatic_rate: float = 1.0e-4
    homeostatic_target: float = 0.3
    max_delta: float = 1.0e-2


class LocalPlasticity:
    def __init__(self, config: PlasticityConfig) -> None:
        self.config = config

    def update(
        self,
        *,
        W_h: torch.Tensor,
        W_x: torch.Tensor,
        W_pred: torch.Tensor,
        b: torch.Tensor,
        H_pre: torch.Tensor,
        H_post: torch.Tensor,
        x_in: torch.Tensor | None,
        prediction_due: torch.Tensor | None,
        prediction_state_due: torch.Tensor | None,
        actual: torch.Tensor | None,
    ) -> None:
        cfg = self.config
        if not cfg.enabled:
            return

        # Next-activation prediction. Uses the stored P_{t-1} and H_{t-1},
        # scored against this activation's X_t. No invented target.
        if (
            prediction_due is not None
            and prediction_state_due is not None
            and actual is not None
        ):
            err = prediction_due - actual
            if err.numel() == prediction_state_due.numel():
                grad = torch.outer(err, prediction_state_due)
                W_pred -= cfg.lr_pred * _clip(grad, cfg.max_delta)

        # Reconstruct current input from the pre-update state.
        if x_in is not None and x_in.numel() == W_x.shape[1]:
            recon = W_x @ H_pre
            rerr = recon - x_in
            W_x -= cfg.lr_recon * _clip(torch.outer(rerr, H_pre), cfg.max_delta)

        # --- Hebbian / covariance on recurrent weights ---
        hebb = torch.outer(H_post, H_pre)
        W_h += cfg.lr_hebb * _clip(hebb - cfg.hebb_decay * W_h, cfg.max_delta)

        # --- homeostatic gain: keep mean |H| near target ---
        activity = H_post.abs().mean()
        scale = 1.0 + cfg.homeostatic_rate * (cfg.homeostatic_target - activity)
        W_h.mul_(float(scale.clamp(0.99, 1.01)))

        # small bias drift toward zero activity offset
        b.add_(-1.0e-5 * b)


def _clip(grad: torch.Tensor, max_delta: float) -> torch.Tensor:
    return torch.clamp(grad, -max_delta, max_delta)


def prediction_error(pred: torch.Tensor, actual: torch.Tensor) -> float:
    """External measurement helper. Not a kernel reward."""
    if pred.shape != actual.shape:
        n = min(pred.numel(), actual.numel())
        pred = pred[:n]
        actual = actual[:n]
    return float(F.mse_loss(pred, actual).item())
