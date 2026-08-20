"""Blueprint upgrade: radial timescales and optional learnable geometry.

Flags default off. Local-P0/P1 physics must not change.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kernel.errors import SubstrateMismatch
from kernel.permissions import Field, Origin
from main import config_from_protocol, load_protocol
from organism import FeatureFlags, Organism
from organism.config import tiny_config
from storage.hashing import complete_state_hash, substrate_config_hash, substrate_fingerprint
from substrate.binary_vm import FIELD_MIDDLE, TYPE_SPHERE, Instruction, Opcode
from substrate.module import PlasticityContext
from substrate.plasticity import PlasticityConfig
from substrate.sphere import NeuralSphere
from experiments.upgrade_metrics import (
    SATURATION_ABS,
    field_activity,
    geometry_rebuild_summary,
    half_life,
    impulse_decay_probe,
    saturation_frac,
)
from substrate.sphere_geometry import (
    DEFAULT_NEIGHBORS,
    EXACT_KNN_V1,
    GEOMETRY_FIBONACCI_V1,
    fibonacci_sphere_coords,
    geometry_spread_metrics,
    nearest_neighbors,
    neighbor_identity_turnover,
    remap_neighbor_weights,
    unit_normalize,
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


def test_hebb_decay_is_not_field_scaled():
    cfg = tiny_config(
        0,
        flags=FeatureFlags(radial_timescales=True, plasticity=True),
        plasticity=PlasticityConfig(enabled=True, lr_hebb=0.01, hebb_decay=1.0e-4),
    )
    org = Organism(cfg)
    core = org.kernel.registry.require("Core-0")
    outer = org.kernel.registry.require("Input")
    assert core._plasticity.config.hebb_decay == pytest.approx(1.0e-4)
    assert outer._plasticity.config.hebb_decay == pytest.approx(1.0e-4)
    assert core._plasticity.config.lr_hebb < outer._plasticity.config.lr_hebb


def test_exact_knn_is_periodic(monkeypatch):
    calls = {"n": 0}
    orig = nearest_neighbors_from_sphere()

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr("substrate.sphere.nearest_neighbors", wrapped)
    sphere = _sphere(16, seed=6, learnable_geometry=True, lr_geom=0.1, knn_recompute_every=8)
    sphere.H = torch.ones(sphere.n_points)
    for _ in range(16):
        sphere._update_geometry()
    assert calls["n"] == 2
    assert sphere.knn_algorithm == EXACT_KNN_V1


def nearest_neighbors_from_sphere():
    from substrate.sphere import nearest_neighbors as impl

    return impl


def test_anticorrelated_neighbors_repel():
    sphere = _sphere(16, seed=2, learnable_geometry=True, lr_geom=0.5)
    src = 0
    nbr = int(sphere.neighbors[src, 0].item())
    before = float((sphere.coords[src] * sphere.coords[nbr]).sum())
    sphere.H.zero_()
    sphere.H[src] = 1.0
    sphere.H[nbr] = -1.0
    sphere._update_geometry()
    after = float((sphere.coords[src] * sphere.coords[nbr]).sum())
    assert after < before


def test_geometry_evolution_is_deterministic():
    def roll() -> str:
        org = Organism(
            tiny_config(
                11,
                flags=FeatureFlags(learnable_geometry=True, plasticity=True),
                plasticity=PlasticityConfig(enabled=True, lr_pred=0.001),
            )
        )
        g = torch.Generator().manual_seed(11)
        for _ in range(24):
            org.inject(torch.randn(4, generator=g))
            org.run_ticks(3)
        return complete_state_hash(org.kernel)

    assert roll() == roll()


def test_neighbor_turnover_metric_and_motion():
    old = torch.tensor([[1, 2, 3], [0, 2, 3]], dtype=torch.int64)
    same = old.clone()
    changed = torch.tensor([[1, 2, 4], [0, 2, 3]], dtype=torch.int64)
    assert neighbor_identity_turnover(old, same) == 0.0
    assert neighbor_identity_turnover(old, changed) > 0.0
    sphere = _sphere(16, seed=8, learnable_geometry=True, lr_geom=0.4, knn_recompute_every=1)
    start = sphere.neighbors.clone()
    sphere.H = torch.zeros(sphere.n_points)
    sphere.H[0] = 1.0
    sphere.H[int(sphere.neighbors[0, 0])] = 1.0
    for _ in range(12):
        sphere._update_geometry()
    turn = neighbor_identity_turnover(start, sphere.neighbors)
    assert 0.0 <= turn <= 1.0


def test_protocol_parses_custom_radial_and_knn_constants():
    spec = {
        "seed": 0,
        "features": {"radial_timescales": True, "learnable_geometry": True, "plasticity": True},
        "radial": {"core_lr_scale": 0.05, "outer_leak_scale": 3.0},
        "geometry": {"lr_geom": 2.0e-4, "knn_recompute_every": 4, "knn_algorithm": "exact_knn_v1"},
        "plasticity": {"lr_pred": 0.001},
    }
    cfg = config_from_protocol(spec)
    assert cfg.radial.core_lr_scale == pytest.approx(0.05)
    assert cfg.radial.outer_leak_scale == pytest.approx(3.0)
    assert cfg.geometry.lr_geom == pytest.approx(2.0e-4)
    assert cfg.geometry.knn_recompute_every == 4
    assert cfg.geometry.knn_algorithm == EXACT_KNN_V1


def test_workbench_clone_and_resize_with_upgrade_flags():
    org = Organism(
        tiny_config(
            0,
            flags=FeatureFlags(
                radial_timescales=True,
                learnable_geometry=True,
                workbench_create=True,
                workbench_clone=True,
                workbench_resize=True,
            ),
        )
    )
    created = org.kernel.submit_workbench(
        Instruction(Opcode.CREATE, (TYPE_SPHERE, 8, FIELD_MIDDLE))
    )
    assert created.ok, created.detail
    src = org.kernel.registry.get(int(created.created_id))
    assert src.learnable_geometry is True
    assert src.leak == pytest.approx(org.config.leak_for(Field.MIDDLE))
    cloned = org.kernel.submit_workbench(Instruction(Opcode.CLONE, (src.id,)))
    assert cloned.ok, cloned.detail
    clone = org.kernel.registry.get(int(cloned.created_id))
    assert clone.learnable_geometry is True
    assert torch.equal(clone.coords, src.coords)
    resized = org.kernel.submit_workbench(Instruction(Opcode.RESIZE, (src.id, 16)))
    assert resized.ok, resized.detail
    after = org.kernel.registry.get(src.id)
    assert after.n_points == 16
    assert after.learnable_geometry is True
    assert after.coords.shape == (16, 3)
    assert after.knn_algorithm == EXACT_KNN_V1


def test_default_off_local_p1_twins_and_v2_008_b_match():
    def _roll(seed: int) -> str:
        org = Organism(
            tiny_config(
                seed,
                flags=FeatureFlags(plasticity=True),
                plasticity=PlasticityConfig(enabled=True, lr_pred=0.001),
            )
        )
        g = torch.Generator().manual_seed(seed + 3)
        for _ in range(6):
            org.inject(torch.randn(4, generator=g))
            org.run_ticks(4)
        return complete_state_hash(org.kernel)

    assert _roll(5) == _roll(5)
    p = config_from_protocol(load_protocol(Path("experiments") / "v2-007-P.yaml"))
    b = config_from_protocol(load_protocol(Path("experiments") / "v2-008-B.yaml"))
    r = config_from_protocol(load_protocol(Path("experiments") / "v2-008-R.yaml"))
    g = config_from_protocol(load_protocol(Path("experiments") / "v2-008-G.yaml"))
    assert p.plasticity.lr_pred == b.plasticity.lr_pred == 0.001
    assert p.flags.radial_timescales is False
    assert p.flags.learnable_geometry is False
    assert b.flags.radial_timescales is False
    assert b.flags.learnable_geometry is False
    assert r.flags.radial_timescales is True
    assert r.flags.learnable_geometry is False
    assert g.flags.radial_timescales is False
    assert g.flags.learnable_geometry is True
    assert g.geometry.knn_algorithm == EXACT_KNN_V1
    assert complete_state_hash(Organism(p).kernel) == complete_state_hash(Organism(b).kernel)


def test_saturation_frac_detects_clip_boundary():
    ones = torch.ones(8)
    zeros = torch.zeros(8)
    mixed = torch.tensor([1.0, -1.0, 0.0, 0.5, 0.99, 0.98, -0.99, 0.2])
    assert saturation_frac(ones) == 1.0
    assert saturation_frac(zeros) == 0.0
    assert saturation_frac(mixed, threshold=SATURATION_ABS) == pytest.approx(4 / 8)
    org = Organism(tiny_config(0, flags=FeatureFlags(radial_timescales=True)))
    for module in org.kernel.registry:
        if module.name.startswith("Core-"):
            module.H = torch.ones(module.n_points)
    snap = field_activity(org)
    assert snap["core_saturation_frac"] == pytest.approx(1.0)
    assert 0.0 <= snap["outer_saturation_frac"] <= 1.0


def test_geometry_spread_distinguishes_collapse_from_fibonacci():
    n = 32
    k = 8
    fib = fibonacci_sphere_coords(n).to(torch.float32)
    fib_nb = nearest_neighbors(fib, k)
    spread = geometry_spread_metrics(fib, fib_nb)
    collapsed = unit_normalize(torch.tensor([[0.0, 0.0, 1.0]]).repeat(n, 1) + 1e-3)
    col_nb = nearest_neighbors(collapsed, k)
    tight = geometry_spread_metrics(collapsed, col_nb)
    assert tight["concentration"] > spread["concentration"]
    assert tight["mean_nn_cosine"] > spread["mean_nn_cosine"]


def test_geometry_rebuild_log_records_churn_not_only_start_end():
    sphere = _sphere(16, seed=8, learnable_geometry=True, lr_geom=0.4, knn_recompute_every=1)
    sphere.H = torch.zeros(sphere.n_points)
    sphere.H[0] = 1.0
    sphere.H[int(sphere.neighbors[0, 0])] = 1.0
    for _ in range(8):
        sphere._update_geometry()
    assert sphere._knn_rebuilds == 8
    assert len(sphere._geom_churn) == 8
    assert len(sphere._geom_cumul) == 8
    assert len(sphere._geom_concentration) == 8
    org = Organism(
        tiny_config(
            2,
            flags=FeatureFlags(learnable_geometry=True),
        )
    )
    summary = geometry_rebuild_summary(org)
    assert "churn_mean" in summary
    assert "geom_concentration" in summary
    assert "geom_displacement" in summary
    assert summary["turnover"] == pytest.approx(0.0)


def test_impulse_decay_probe_freezes_learning_and_restores():
    org = Organism(
        tiny_config(
            2,
            flags=FeatureFlags(radial_timescales=True, plasticity=True),
            plasticity=PlasticityConfig(enabled=True, lr_pred=0.001),
        )
    )
    core = org.kernel.registry.require("Core-0")
    outer = org.kernel.registry.require("Input")
    assert core._plasticity.config.enabled is True
    lr_before = float(core.lr_geom)
    probe = impulse_decay_probe(org, steps=6)
    assert core._plasticity.config.enabled is True
    assert float(core.lr_geom) == pytest.approx(lr_before)
    assert len(probe["core_decay_absH"]) == 7
    assert len(probe["outer_decay_absH"]) == 7
    assert probe["core_impulse_sat0"] >= 0.0
    assert half_life([1.0, 0.8, 0.4, 0.1]) == 2.0
    assert core.leak < outer.leak


def test_v2_008_arms_stay_exclusive():
    b = config_from_protocol(load_protocol(Path("experiments") / "v2-008-B.yaml"))
    r = config_from_protocol(load_protocol(Path("experiments") / "v2-008-R.yaml"))
    g = config_from_protocol(load_protocol(Path("experiments") / "v2-008-G.yaml"))
    assert b.flags.radial_timescales is False and b.flags.learnable_geometry is False
    assert r.flags.radial_timescales is True and r.flags.learnable_geometry is False
    assert g.flags.radial_timescales is False and g.flags.learnable_geometry is True
    assert b.plasticity.lr_pred == r.plasticity.lr_pred == g.plasticity.lr_pred == 0.001
