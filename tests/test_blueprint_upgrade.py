"""Blueprint upgrade: radial timescales and optional learnable geometry.

Flags default off. Local-P0/P1 physics must not change.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kernel.errors import SubstrateMismatch
from kernel.permissions import Field, Origin
from organism import FeatureFlags, Organism
from organism.config import tiny_config
from storage.hashing import complete_state_hash, substrate_config_hash, substrate_fingerprint
from substrate.module import PlasticityContext
from substrate.plasticity import PlasticityConfig
from substrate.sphere import NeuralSphere
from substrate.sphere_geometry import (
    DEFAULT_NEIGHBORS,
    GEOMETRY_FIBONACCI_V1,
    remap_neighbor_weights,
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


def test_upgrade_flags_default_off():
    cfg = tiny_config(0)
    assert cfg.flags.radial_timescales is False
    assert cfg.flags.learnable_geometry is False
    org = Organism(cfg)
    core = org.kernel.registry.require("Core-0")
    outer = org.kernel.registry.require("Input")
    assert core.leak == pytest.approx(cfg.leak)
    assert outer.leak == pytest.approx(cfg.leak)
    assert "coords" not in core.parameters()
    assert "neighbors" not in core.state_tensors()


def test_default_fingerprint_omits_upgrade_keys():
    cfg = tiny_config(0)
    fp = substrate_fingerprint(cfg)
    assert fp == {
        "substrate_revision": "local-sphere-v1",
        "sphere_geometry": "fibonacci-v1",
        "sphere_neighbors": 8,
    }
    on = tiny_config(0, flags=FeatureFlags(radial_timescales=True))
    assert substrate_config_hash(on) != substrate_config_hash(cfg)
    geom = tiny_config(0, flags=FeatureFlags(learnable_geometry=True))
    assert substrate_config_hash(geom) != substrate_config_hash(cfg)


def test_radial_timescales_scale_leak_and_lr_by_field():
    cfg = tiny_config(
        0,
        flags=FeatureFlags(radial_timescales=True, plasticity=True),
        plasticity=PlasticityConfig(enabled=True, lr_pred=0.001),
    )
    assert cfg.plasticity.lr_pred == 0.001
    org = Organism(cfg)
    core = org.kernel.registry.require("Core-0")
    middle = org.kernel.registry.require("Middle-0")
    outer = org.kernel.registry.require("Input")
    assert core.leak < middle.leak < outer.leak
    assert core._plasticity.config.lr_pred < middle._plasticity.config.lr_pred
    assert middle._plasticity.config.lr_pred < outer._plasticity.config.lr_pred
    assert core._plasticity.config.lr_pred == pytest.approx(0.0001)
    assert middle._plasticity.config.lr_pred == pytest.approx(0.001)
    assert outer._plasticity.config.lr_pred == pytest.approx(0.004)


def test_radial_core_retains_state_longer_than_outer():
    cfg = tiny_config(1, flags=FeatureFlags(radial_timescales=True))
    org = Organism(cfg)
    core = org.kernel.registry.require("Core-0")
    outer = org.kernel.registry.require("Input")
    core.w_h_self.zero_()
    core.W_h_local.zero_()
    core.w_x.zero_()
    core.b.zero_()
    outer.w_h_self.zero_()
    outer.W_h_local.zero_()
    outer.w_x.zero_()
    outer.b.zero_()
    core.H = torch.ones(core.n_points)
    outer.H = torch.ones(outer.n_points)
    zeros_c = torch.zeros(core.n_points)
    zeros_o = torch.zeros(outer.n_points)
    for _ in range(8):
        core.H = core.dynamics(zeros_c)
        outer.H = outer.dynamics(zeros_o)
    assert float(core.H.abs().mean()) > float(outer.H.abs().mean())


def test_remap_keeps_surviving_neighbor_weights():
    old = torch.tensor([[1, 2], [0, 3]], dtype=torch.int64)
    new = torch.tensor([[2, 3], [0, 1]], dtype=torch.int64)
    weights = torch.tensor([[10.0, 20.0], [30.0, 40.0]])
    out = remap_neighbor_weights(old, new, weights)
    assert float(out[0, 0]) == 20.0
    assert float(out[0, 1]) == 0.0
    assert float(out[1, 0]) == 30.0
    assert float(out[1, 1]) == 0.0


def test_learnable_geometry_coactive_neighbors_move_closer():
    sphere = _sphere(16, seed=2, learnable_geometry=True, lr_geom=0.5)
    src = 0
    nbr = int(sphere.neighbors[src, 0].item())
    before = float((sphere.coords[src] * sphere.coords[nbr]).sum())
    sphere.H.zero_()
    sphere.H[src] = 1.0
    sphere.H[nbr] = 1.0
    sphere._update_geometry()
    after = float((sphere.coords[src] * sphere.coords[nbr]).sum())
    assert after > before
    norms = sphere.coords.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    for i in range(sphere.n_points):
        assert i not in set(sphere.neighbors[i].tolist())


def test_learnable_geometry_has_no_dense_matrices():
    n = 48
    sphere = _sphere(n, seed=3, learnable_geometry=True, lr_geom=0.1)
    sphere.H = torch.randn(n)
    sphere._update_geometry()
    for name, tensor in sphere.parameters().items():
        assert tuple(tensor.shape) != (n, n), name
        assert tensor.numel() != n * n, name
    assert "coords" in sphere.parameters()
    assert sphere.coords.shape == (n, 3)


def test_learnable_geometry_skips_when_frozen():
    sphere = _sphere(12, seed=4, learnable_geometry=True, lr_geom=0.5)
    sphere.frozen = True
    before = sphere.coords.clone()
    sphere.H = torch.ones(sphere.n_points)
    sphere.apply_plasticity(
        PlasticityContext(tick=0, dt=1, last_input=None, last_output=None, actual_next=None)
    )
    assert torch.equal(sphere.coords, before)


def test_default_geometry_does_not_move():
    sphere = _sphere(12, seed=5)
    before = sphere.coords.clone()
    neighbors = sphere.neighbors.clone()
    sphere.H = torch.ones(sphere.n_points)
    sphere.apply_plasticity(
        PlasticityContext(tick=0, dt=1, last_input=None, last_output=None, actual_next=None)
    )
    assert torch.equal(sphere.coords, before)
    assert torch.equal(sphere.neighbors, neighbors)


def test_upgrade_checkpoint_roundtrip(tmp_path: Path):
    impulse = torch.tensor([1.0, 0.0, 0.0, 0.0])

    def _cfg() -> object:
        return tiny_config(
            7,
            flags=FeatureFlags(
                radial_timescales=True, learnable_geometry=True, plasticity=True
            ),
            plasticity=PlasticityConfig(enabled=True, lr_pred=0.001),
        )

    live = Organism(_cfg())
    live.inject(impulse)
    live.run_ticks(4)
    ckpt = tmp_path / "upgrade.pt"
    live.checkpoint(ckpt)
    live.inject(impulse)
    live.run_ticks(4)
    restored = Organism(_cfg())
    restored.restore(ckpt)
    restored.inject(impulse)
    restored.run_ticks(4)
    assert complete_state_hash(live.kernel) == complete_state_hash(restored.kernel)


def test_upgrade_checkpoint_rejected_by_default_runtime(tmp_path: Path):
    live = Organism(tiny_config(8, flags=FeatureFlags(learnable_geometry=True)))
    ckpt = tmp_path / "geom.pt"
    live.checkpoint(ckpt)
    other = Organism(tiny_config(8))
    with pytest.raises(SubstrateMismatch):
        other.restore(ckpt)
    radial = Organism(tiny_config(8, flags=FeatureFlags(radial_timescales=True)))
    radial.checkpoint(tmp_path / "radial.pt")
    with pytest.raises(SubstrateMismatch):
        Organism(tiny_config(8)).restore(tmp_path / "radial.pt")


def test_upgrade_is_not_a_faculty_package():
    root = Path(__file__).resolve().parents[1]
    for name in ("logic", "memory", "strategy", "world_model", "goal_manager"):
        assert not (root / name).exists()
