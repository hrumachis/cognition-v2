"""Connection semantics: (direction, weights, fan ratio) are distinct.

Topology A (harmonic): r = max(N_A, N_B) / min(N_A, N_B) must be an
integer in {1, ..., 10}. Each physical harmonic line has its own signed
weight w ∈ [-1, 1]. Direction is never encoded in the sign — A→B and
B→A are independent edges.

Phase 0 keeps connector weights frozen at their initial value.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import torch

from kernel.errors import HarmonicViolation, NumericalSafetyError


class TopologyKind(str, Enum):
    HARMONIC = "harmonic"
    SPARSE = "sparse"
    LEARNED = "learned"


MIN_RATIO = 1
MAX_RATIO = 10


def harmonic_ratio(n_a: int, n_b: int) -> int:
    if n_a <= 0 or n_b <= 0:
        raise HarmonicViolation(f"sphere sizes must be positive, got {n_a}, {n_b}")
    lo, hi = (n_a, n_b) if n_a <= n_b else (n_b, n_a)
    if hi % lo != 0:
        raise HarmonicViolation(
            f"{n_a}↔{n_b} is not an integer ratio; Topology A requires "
            f"max/min ∈ {{1, ..., {MAX_RATIO}}}"
        )
    ratio = hi // lo
    if ratio < MIN_RATIO or ratio > MAX_RATIO:
        raise HarmonicViolation(
            f"{n_a}↔{n_b} has ratio {ratio}, outside [{MIN_RATIO}, {MAX_RATIO}]"
        )
    return ratio


def line_count(n_src: int, n_dst: int) -> int:
    return max(n_src, n_dst)


def clip_weight(weight: float) -> float:
    if weight > 1.0:
        return 1.0
    if weight < -1.0:
        return -1.0
    return float(weight)


def line_weights(
    n_src: int,
    n_dst: int,
    init: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    n = line_count(n_src, n_dst)
    return torch.full((n,), clip_weight(init), device=device, dtype=dtype)


def _as_weight_tensor(
    weight: float | torch.Tensor, n_lines: int, ref: torch.Tensor
) -> torch.Tensor:
    if torch.is_tensor(weight):
        w = weight.to(device=ref.device, dtype=ref.dtype).flatten()
        if w.numel() != n_lines:
            raise NumericalSafetyError(
                f"connector has {w.numel()} weights, expected {n_lines} lines"
            )
        return torch.clamp(w, -1.0, 1.0)
    return torch.full((n_lines,), clip_weight(float(weight)), device=ref.device, dtype=ref.dtype)


def harmonic_project(
    src: torch.Tensor,
    n_src: int,
    n_dst: int,
    weight: float | torch.Tensor,
) -> torch.Tensor:
    """Project ``src`` onto n_dst using per-line harmonic weights.

    Equal size: y_i = w_i x_i.
    1→k fan: y_{i k + j} = w_{i k + j} x_i.
    k→1 fan: y_i = (1/k) Σ_j w_{i k + j} x_{i k + j}.
    """
    if src.numel() != n_src:
        raise NumericalSafetyError(
            f"payload has {src.numel()} points, expected n_src={n_src}"
        )
    k = harmonic_ratio(n_src, n_dst)
    w = _as_weight_tensor(weight, line_count(n_src, n_dst), src)
    if n_src == n_dst:
        return src * w
    if n_src < n_dst:
        return src.repeat_interleave(k) * w
    grouped_x = src.view(n_dst, k)
    grouped_w = w.view(n_dst, k)
    return (grouped_w * grouped_x).mean(dim=1)


@dataclass
class Connection:
    id: int
    source_id: int
    dest_id: int
    source_socket: str
    dest_socket: str
    source_n: int
    dest_n: int
    weights: torch.Tensor
    fan_ratio: int
    topology: TopologyKind = TopologyKind.HARMONIC
    frozen: bool = False
    weights_learnable: bool = False

    @property
    def weight(self) -> float:
        """Mean line weight. Inspect/trace convenience, not the physics."""
        return float(self.weights.mean().item())

    def project(self, payload: torch.Tensor) -> torch.Tensor:
        return harmonic_project(payload, self.source_n, self.dest_n, self.weights)
