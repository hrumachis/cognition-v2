"""Local-sphere substrate gate. No P1–P4B rerun."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kernel.errors import SubstrateMismatch
from kernel.permissions import Field, Origin
from organism import Organism
from organism.config import tiny_config
from storage.hashing import complete_state_hash
from substrate.sphere import NeuralSphere
from substrate.sphere_geometry import (
    DEFAULT_NEIGHBORS,
    GEOMETRY_FIBONACCI_V1,
    build_geometry,
)


def _sphere(n: int, seed: int = 0, **kw) -> NeuralSphere:
    gen = torch.Generator().manual_seed(seed)
    return NeuralSphere(
        1,
        "s",
        n,
        field=Field.OUTER,
        origin=Origin.BOOTSTRAP,
        device=torch.device("cpu"),
        dtype=torch.float32,
        generator=gen,
        leak=1.0,
        emission_threshold=0.0,
        spectral_radius=0.9,
        sphere_neighbors=DEFAULT_NEIGHBORS,
        sphere_geometry=GEOMETRY_FIBONACCI_V1,
        **kw,
    )


def test_no_dense_parameter_matrices():
    n = 500
    sphere = _sphere(n)
    for name, tensor in sphere.parameters().items():
        assert tuple(tensor.shape) != (n, n), name
        assert tensor.numel() != n * n, name
    assert sphere.W_h_local.shape[1] <= DEFAULT_NEIGHBORS
    assert sphere.w_x.ndim == 1
    assert sphere.w_pred_self.ndim == 1


def test_exact_one_hop_locality():
    sphere = _sphere(32, seed=1)
    sphere.w_h_self = torch.ones_like(sphere.w_h_self)
    if sphere.k_neighbors > 0:
        sphere.W_h_local = torch.ones_like(sphere.W_h_local)
    sphere.w_x.zero_()
    sphere.b.zero_()
    src = 0
    sphere.H = torch.zeros(sphere.n_points)
    sphere.H[src] = 1.0
    new = sphere.dynamics(torch.zeros(sphere.n_points))
    allowed = sphere.one_hop_from(src)
    for i in range(sphere.n_points):
        if i in allowed:
            continue
        assert float(new[i]) == 0.0, i


def test_two_hop_propagation():
    sphere = _sphere(48, seed=2)
    sphere.w_h_self = torch.ones_like(sphere.w_h_self)
    if sphere.k_neighbors > 0:
        sphere.W_h_local = torch.ones_like(sphere.W_h_local)
    sphere.w_x.zero_()
    sphere.b.zero_()
    a, b, c = _two_hop_chain(sphere)
    sphere.H = torch.zeros(sphere.n_points)
    sphere.H[a] = 1.0
    h1 = sphere.dynamics(torch.zeros(sphere.n_points))
    assert float(h1[b].abs()) > 0.0
    assert float(h1[c].abs()) == 0.0
    sphere.H = h1
    h2 = sphere.dynamics(torch.zeros(sphere.n_points))
    assert float(h2[c].abs()) > 0.0


def test_input_is_pointwise():
    sphere = _sphere(32, seed=3)
    sphere.w_h_self.zero_()
    sphere.W_h_local.zero_()
    sphere.w_x.fill_(1.0)
    sphere.b.zero_()
    sphere.H.zero_()
    x = torch.zeros(sphere.n_points)
    src = 5
    x[src] = 1.0
    new = sphere.dynamics(x)
    for i in range(sphere.n_points):
        if i == src:
            assert float(new[i].abs()) > 0.0
        else:
            assert float(new[i]) == 0.0


def test_prediction_is_local():
    sphere = _sphere(32, seed=4)
    sphere.w_pred_self.fill_(0.5)
    if sphere.k_neighbors > 0:
        sphere.W_pred_local.fill_(0.25)
    sphere.H = torch.randn(sphere.n_points)
    base = sphere.form_prediction()
    src = 0
    far = next(i for i in range(sphere.n_points) if i not in sphere.one_hop_from(src))
    sphere.H[far] = sphere.H[far] + 1.0
    after = sphere.form_prediction()
    for i in range(sphere.n_points):
        reads = {i}
        if sphere.k_neighbors > 0:
            reads.update(int(j) for j in sphere.neighbors[i].tolist())
        if far in reads:
            continue
        assert float((after[i] - base[i]).abs()) < 1e-6, i


def test_geometry_is_deterministic():
    a = _sphere(500, seed=1)
    b = _sphere(500, seed=99)
    assert torch.equal(a.coords, b.coords)
    assert torch.equal(a.neighbors, b.neighbors)
    coords, neighbors = build_geometry(500, DEFAULT_NEIGHBORS, GEOMETRY_FIBONACCI_V1)
    assert torch.equal(a.neighbors.cpu(), neighbors)
    assert a.neighbors.shape[1] == DEFAULT_NEIGHBORS
    for i in range(8):
        assert i not in set(a.neighbors[i].tolist())


def test_checkpoint_roundtrip_matches_continuous(tmp_path: Path):
    impulse = torch.tensor([1.0, 0.0, 0.0, 0.0])
    live = Organism(tiny_config(5))
    live.inject(impulse)
    live.run_ticks(4)
    ckpt = tmp_path / "local.pt"
    live.checkpoint(ckpt)
    live.inject(impulse)
    live.run_ticks(4)
    restored = Organism(tiny_config(5))
    restored.restore(ckpt)
    restored.inject(impulse)
    restored.run_ticks(4)
    assert complete_state_hash(live.kernel) == complete_state_hash(restored.kernel)


def test_dense_checkpoint_is_rejected(tmp_path: Path):
    live = Organism(tiny_config(6))
    ckpt = tmp_path / "rev.pt"
    live.checkpoint(ckpt)
    other = Organism(tiny_config(6))
    other.config.substrate_revision = "dense-sphere-v1"
    with pytest.raises(SubstrateMismatch):
        other.restore(ckpt)


def test_checkpoint_rejects_neighbor_count_mismatch(tmp_path: Path):
    live = Organism(tiny_config(6, sphere_neighbors=8))
    ckpt = tmp_path / "k8.pt"
    live.checkpoint(ckpt)
    other = Organism(tiny_config(6, sphere_neighbors=4))
    with pytest.raises(SubstrateMismatch):
        other.restore(ckpt)


def test_hebbian_cannot_exceed_recurrent_gain_bound():
    from substrate.module import ActivationContext, PlasticityContext
    from substrate.plasticity import LocalPlasticity, PlasticityConfig

    sphere = _sphere(32, seed=1)
    sphere.w_h_self.fill_(10.0)
    sphere.W_h_local.fill_(10.0)
    sphere.normalize_local_recurrence()
    _assert_gain_bound(sphere)
    sphere._plasticity = LocalPlasticity(
        PlasticityConfig(
            enabled=True,
            lr_pred=0.0,
            lr_hebb=1.0,
            homeostatic_rate=0.5,
            max_delta=1.0,
        )
    )
    for _ in range(16):
        x = torch.ones(sphere.n_points)
        sphere.accumulate_input(x)
        sphere.activate([], ActivationContext(tick=0, dt=1, allowed_destinations=()))
        sphere.apply_plasticity(
            PlasticityContext(
                tick=0, dt=1, last_input=None, last_output=None, actual_next=None
            )
        )
        _assert_gain_bound(sphere)


def test_neighbors_do_not_include_self():
    sphere = _sphere(64, seed=0)
    for i in range(sphere.n_points):
        assert i not in set(sphere.neighbors[i].tolist())


def _assert_gain_bound(sphere: NeuralSphere) -> None:
    incoming = sphere.w_h_self.abs()
    if sphere.k_neighbors > 0:
        incoming = incoming + sphere.W_h_local.abs().sum(dim=1)
    assert torch.all(incoming <= sphere.spectral_radius + 1e-5)


def _two_hop_chain(sphere: NeuralSphere) -> tuple[int, int, int]:
    hop1 = {i: sphere.one_hop_from(i) for i in range(sphere.n_points)}
    for a in range(sphere.n_points):
        for b in hop1[a]:
            if b == a:
                continue
            for c in hop1[b]:
                if c in hop1[a]:
                    continue
                return a, b, c
    raise AssertionError("no A→B→C chain with C outside one hop of A")
