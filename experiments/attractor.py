"""Host-side Output attractor / periodicity diagnostics.

Does not enter the organism. Used to detect low-period clocks vs
selective next-pattern emission.
"""

from __future__ import annotations

from typing import Sequence

import torch


def attractor_metrics(
    outputs: Sequence[torch.Tensor],
    *,
    n_blocks: int = 4,
    max_lag: int = 16,
    quant: float = 0.05,
) -> dict:
    """Summarize uniqueness, lag similarity, variance, and block selectivity."""
    empty = {
        "output_n": 0.0,
        "n_unique_patterns": 0.0,
        "dominant_period": 0.0,
        "dominant_lag_similarity": 0.0,
        "mean_variance": 0.0,
        "mean_block_selectivity": 0.0,
        "lag1_similarity": 0.0,
        "lag2_similarity": 0.0,
        "lag4_similarity": 0.0,
    }
    if not outputs:
        return empty
    mats = [torch.as_tensor(x).detach().flatten().to(dtype=torch.float32) for x in outputs]
    n = mats[0].numel()
    stacked = torch.stack([v if v.numel() == n else _pad(v, n) for v in mats])
    unique = {_quantize_key(row, quant) for row in stacked}
    var = float(stacked.var(dim=0).mean().item()) if stacked.shape[0] > 1 else 0.0
    selectivity = [_block_selectivity(row, n_blocks) for row in stacked]
    lags = {}
    max_lag_use = min(int(max_lag), stacked.shape[0] - 1)
    best_lag = 0
    best_sim = -1.0
    for lag in range(1, max_lag_use + 1):
        sim = _lag_cosine(stacked, lag)
        lags[lag] = sim
        if sim > best_sim:
            best_sim = sim
            best_lag = lag
    out = dict(empty)
    out.update(
        {
            "output_n": float(stacked.shape[0]),
            "n_unique_patterns": float(len(unique)),
            "dominant_period": float(best_lag),
            "dominant_lag_similarity": float(max(best_sim, 0.0)),
            "mean_variance": var,
            "mean_block_selectivity": (
                float(sum(selectivity) / len(selectivity)) if selectivity else 0.0
            ),
            "lag1_similarity": float(lags.get(1, 0.0)),
            "lag2_similarity": float(lags.get(2, 0.0)),
            "lag4_similarity": float(lags.get(4, 0.0)),
        }
    )
    for lag, sim in lags.items():
        out[f"lag{lag}_similarity"] = float(sim)
    return out


def _pad(vec: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros(n, dtype=torch.float32)
    m = min(n, int(vec.numel()))
    out[:m] = vec[:m]
    return out


def _quantize_key(vec: torch.Tensor, quant: float) -> tuple:
    q = max(float(quant), 1e-6)
    rounded = torch.round(vec / q) * q
    return tuple(float(x) for x in rounded.tolist())


def _block_selectivity(vec: torch.Tensor, n_blocks: int) -> float:
    n = int(vec.numel())
    width = max(1, n // max(1, int(n_blocks)))
    means = []
    for i in range(int(n_blocks)):
        sl = vec[i * width : (i + 1) * width]
        if sl.numel():
            means.append(float(sl.mean().item()))
    if len(means) < 2:
        return 0.0
    return float(max(means) - min(means))


def _lag_cosine(stacked: torch.Tensor, lag: int) -> float:
    a = stacked[lag:]
    b = stacked[:-lag]
    if a.shape[0] == 0:
        return 0.0
    dots = (a * b).sum(dim=1)
    na = a.norm(dim=1).clamp(min=1e-8)
    nb = b.norm(dim=1).clamp(min=1e-8)
    return float((dots / (na * nb)).mean().item())
