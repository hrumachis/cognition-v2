"""Deterministic unit-sphere point sets and nearest-neighbor topology.

Default geometry is construction physics: it depends on N, K, and
geometry_version, not on learned weights. When learnable_geometry is on,
coordinates may move on the sphere and KNN is recomputed; a point still
does not list itself, and there is no dense N×N graph.
"""

from __future__ import annotations

import math

import torch

GEOMETRY_FIBONACCI_V1 = "fibonacci-v1"
DEFAULT_NEIGHBORS = 8
SUBSTRATE_LOCAL_V1 = "local-sphere-v1"
SUBSTRATE_DENSE_V1 = "dense-sphere-v1"
EXACT_KNN_V1 = "exact_knn_v1"
DEFAULT_KNN_RECOMPUTE_EVERY = 8


def fibonacci_sphere_coords(n: int) -> torch.Tensor:
    """N points on the unit sphere. Shape [N, 3], float64."""
    if n <= 0:
        raise ValueError("n must be positive")
    if n == 1:
        return torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    i = torch.arange(n, dtype=torch.float64)
    golden = (1.0 + math.sqrt(5.0)) / 2.0
    z = 1.0 - 2.0 * (i + 0.5) / n
    radial = torch.sqrt(torch.clamp(1.0 - z * z, min=0.0))
    theta = 2.0 * math.pi * i / golden
    x = radial * torch.cos(theta)
    y = radial * torch.sin(theta)
    coords = torch.stack((x, y, z), dim=1)
    return coords / coords.norm(dim=1, keepdim=True).clamp(min=1e-12)


def nearest_neighbors(
    coords: torch.Tensor,
    k: int,
    algorithm: str = EXACT_KNN_V1,
) -> torch.Tensor:
    """K nearest others for each point. Shape [N, K], int64. K is capped at N-1.

    `exact_knn_v1` builds a temporary N×N cosine matrix. That allocation is
    not a trainable tensor. Callers must not invoke this every activation
    when N is large; NeuralSphere rebuilds topology every
    `knn_recompute_every` geometry steps.
    """
    if algorithm != EXACT_KNN_V1:
        raise ValueError(f"unknown knn algorithm {algorithm!r}")
    n = int(coords.shape[0])
    k = min(int(k), max(0, n - 1))
    if k <= 0:
        return torch.zeros(n, 0, dtype=torch.int64, device=coords.device)
    sim = coords.to(torch.float64) @ coords.to(torch.float64).T
    sim.fill_diagonal_(-1.0e9)
    _, idx = torch.topk(sim, k, dim=1, largest=True)
    del sim
    return idx.to(torch.int64)


def neighbor_identity_turnover(old: torch.Tensor, new: torch.Tensor) -> float:
    """Fraction of previous neighbor identities that are gone. 0 = identical sets.

    T = 1 - |N_t ∩ N_{t-1}|/K when both have the same K. Measurement, not a reward.
    """
    if old.numel() == 0 or new.numel() == 0:
        return 0.0
    if old.shape != new.shape:
        return 1.0
    kept = (old.unsqueeze(2) == new.unsqueeze(1)).any(dim=2).to(torch.float64)
    return float(1.0 - kept.mean().item())


def mean_cosine_displacement(coords: torch.Tensor, origin: torch.Tensor) -> float:
    """1 − mean cosine vs a reference placement. 0 = unmoved on the sphere."""
    if coords.numel() == 0 or origin.numel() == 0 or coords.shape != origin.shape:
        return 0.0
    cos = (coords.to(torch.float64) * origin.to(torch.float64)).sum(dim=1).clamp(-1.0, 1.0)
    return float(1.0 - cos.mean().item())


def geometry_spread_metrics(
    coords: torch.Tensor, neighbors: torch.Tensor
) -> dict[str, float]:
    """Spread vs collapse on the unit sphere. Measurement, not a faculty.

    `concentration` is ||mean coord||: ~0 well-spread, ~1 collapsed to a pole.
    Neighbor cosine/angle describe local packing.
    """
    if coords.numel() == 0:
        return {"concentration": 0.0, "mean_nn_cosine": 0.0, "mean_nn_angle": 0.0}
    pts = coords.to(torch.float64)
    concentration = float(pts.mean(dim=0).norm().item())
    if neighbors.ndim != 2 or int(neighbors.shape[1]) <= 0:
        return {
            "concentration": concentration,
            "mean_nn_cosine": 0.0,
            "mean_nn_angle": 0.0,
        }
    nbr = pts[neighbors]
    cos = (pts.unsqueeze(1) * nbr).sum(dim=2).clamp(-1.0, 1.0)
    mean_cos = float(cos.mean().item())
    return {
        "concentration": concentration,
        "mean_nn_cosine": mean_cos,
        "mean_nn_angle": float(torch.acos(cos).mean().item()),
    }


def unit_normalize(coords: torch.Tensor) -> torch.Tensor:
    """Project points onto the unit sphere. Shape [N, 3]."""
    return coords / coords.norm(dim=1, keepdim=True).clamp(min=1e-12)


def geometry_step(
    coords: torch.Tensor,
    neighbors: torch.Tensor,
    activity: torch.Tensor,
    lr: float,
) -> torch.Tensor:
    """Local Hebbian motion on the sphere. Co-active neighbors attract.

    Point i moves only toward/away from its current K neighbors. There is
    no all-pairs N×N term. Anti-correlated neighbors repel.
    """
    if lr <= 0 or neighbors.ndim != 2 or int(neighbors.shape[1]) <= 0:
        return unit_normalize(coords)
    nbr_coords = coords[neighbors]
    nbr_act = activity[neighbors]
    coact = (activity.unsqueeze(1) * nbr_act).unsqueeze(2)
    delta = ((nbr_coords - coords.unsqueeze(1)) * coact).mean(dim=1)
    return unit_normalize(coords + float(lr) * delta)


def remap_neighbor_weights(
    old_neighbors: torch.Tensor,
    new_neighbors: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Move slot-indexed local weights onto the new neighbor identities.

    A neighbor that remains keeps its weight. A newly appearing neighbor
    starts at 0. Plasticity still cannot invent a non-neighbor edge.
    """
    n = int(new_neighbors.shape[0])
    k_new = int(new_neighbors.shape[1]) if new_neighbors.ndim == 2 else 0
    if k_new <= 0:
        return weights.new_zeros(n, 0)
    if (
        old_neighbors.ndim != 2
        or int(old_neighbors.shape[0]) != n
        or int(old_neighbors.shape[1]) <= 0
        or weights.shape[0] != n
    ):
        return weights.new_zeros(n, k_new)
    match = old_neighbors.unsqueeze(1) == new_neighbors.unsqueeze(2)
    has = match.any(dim=2)
    idx = match.to(dtype=torch.int64).argmax(dim=2)
    k_old = int(weights.shape[1])
    if k_old <= 0:
        return weights.new_zeros(n, k_new)
    safe_idx = idx.clamp(max=k_old - 1)
    gathered = torch.gather(weights, 1, safe_idx)
    return gathered * has.to(dtype=weights.dtype)


def build_geometry(
    n: int,
    k: int,
    geometry: str = GEOMETRY_FIBONACCI_V1,
) -> tuple[torch.Tensor, torch.Tensor]:
    if geometry != GEOMETRY_FIBONACCI_V1:
        raise ValueError(f"unknown sphere geometry {geometry!r}")
    coords = fibonacci_sphere_coords(n)
    neighbors = nearest_neighbors(coords, k)
    return coords, neighbors
