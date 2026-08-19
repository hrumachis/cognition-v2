"""Deterministic unit-sphere point sets and nearest-neighbor topology.

Geometry is construction physics: it depends on N, K, and geometry_version,
not on learned weights. Point i does not list itself as a neighbor.
"""

from __future__ import annotations

import math

import torch

GEOMETRY_FIBONACCI_V1 = "fibonacci-v1"
DEFAULT_NEIGHBORS = 8
SUBSTRATE_LOCAL_V1 = "local-sphere-v1"
SUBSTRATE_DENSE_V1 = "dense-sphere-v1"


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


def nearest_neighbors(coords: torch.Tensor, k: int) -> torch.Tensor:
    """For each point, K nearest others. Shape [N, K], int64. K is capped at N-1."""
    n = int(coords.shape[0])
    k = min(int(k), max(0, n - 1))
    if k <= 0:
        return torch.zeros(n, 0, dtype=torch.int64)
    sim = coords.to(torch.float64) @ coords.to(torch.float64).T
    sim.fill_diagonal_(-1.0e9)
    _, idx = torch.topk(sim, k, dim=1, largest=True)
    return idx.to(torch.int64)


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
