"""Connection semantics: (direction, weight, fan ratio) are distinct.

Topology A (harmonic): r = max(N_A, N_B) / min(N_A, N_B) must be an
integer in {1, ..., 10}. Signed weight w ∈ [-1, 1] is inhibitory or
excitatory. Direction is never encoded in the sign — A→B and B→A are
independent edges.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import torch

from kernel.errors import HarmonicViolation, NumericalSafetyError


class TopologyKind(str, Enum):
    HARMONIC = "harmonic"
    # Future experimental variables, not used in v2 Phase 0:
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


def clip_weight(weight: float) -> float:
    if weight > 1.0:
        return 1.0
    if weight < -1.0:
        return -1.0
    return float(weight)


def harmonic_project(
    src: torch.Tensor,
    n_src: int,
    n_dst: int,
    weight: float,
) -> torch.Tensor:
    """Project ``src`` (size n_src) onto n_dst using the harmonic fan.

    Smaller → larger: each source point fans to ``k`` destination points.
    Larger → smaller: each destination point averages a fan of ``k`` sources.
    Equal: pointwise scale.
    """
    if src.numel() != n_src:
        raise NumericalSafetyError(
            f"payload has {src.numel()} points, expected n_src={n_src}"
        )
    k = harmonic_ratio(n_src, n_dst)
    w = clip_weight(weight)
    if n_src == n_dst:
        return src * w
    if n_src < n_dst:
        return src.repeat_interleave(k) * w
    grouped = src.view(n_dst, k)
    return grouped.mean(dim=1) * w


@dataclass
class Connection:
    id: int
    source_id: int
    dest_id: int
    source_socket: str
    dest_socket: str
    source_n: int
    dest_n: int
    weight: float
    fan_ratio: int
    topology: TopologyKind = TopologyKind.HARMONIC
    frozen: bool = False

    def project(self, payload: torch.Tensor) -> torch.Tensor:
        return harmonic_project(payload, self.source_n, self.dest_n, self.weight)
