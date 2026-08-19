from __future__ import annotations

from pathlib import Path

import torch

from kernel.permissions import Field, Origin
from kernel.routing import RoutingConfig
from organism import Organism
from organism.config import FeatureFlags, tiny_config
from storage.hashing import complete_state_hash, complete_trace_hash
from substrate.plasticity import PlasticityConfig
from substrate.sphere import NeuralSphere


def _pred_on(**updates) -> PlasticityConfig:
    cfg = PlasticityConfig(
        enabled=True,
        lr_pred=1.0e-3,
        lr_recon=0.0,
        lr_hebb=0.0,
        homeostatic_rate=0.0,
    )
    for key, value in updates.items():
        setattr(cfg, key, value)
    return cfg


def _routed(seed: int, mode: str, threshold: float = 0.0) -> Organism:
    return Organism(
        tiny_config(
            seed,
            flags=FeatureFlags(plasticity=True),
            routing=RoutingConfig(mode=mode, lr_route=1.0e-3, threshold=threshold),
            plasticity=_pred_on(),
        )
    )


def _impulse() -> torch.Tensor:
    return torch.tensor([1.0, 0.0, -0.5, 0.25])


def _drive(org: Organism, ticks: int = 12, impulse: torch.Tensor | None = None) -> None:
    x = impulse if impulse is not None else _impulse()
    org.inject(x)
    org.run_ticks(ticks)


def _middle_ids(org: Organism) -> set[int]:
    return {m.id for m in org.kernel.registry if m.name.startswith("Middle-")}


def _output_middle_signals(org: Organism) -> tuple[int, set[int]]:
    mids = _middle_ids(org)
    dests: set[int] = set()
    count = 0
    for event in org.kernel.traces.of_kind("signal"):
        dest = event.data.get("dest")
        if event.data.get("src") == "Output" and dest in mids:
            count += 1
            dests.add(int(dest))
    return count, dests


def _output_activations(org: Organism) -> int:
    return sum(
        1 for event in org.kernel.traces.of_kind("activation") if event.data.get("module") == "Output"
    )


def _router_sphere(n: int = 4, n_routes: int = 3) -> NeuralSphere:
    gen = torch.Generator().manual_seed(0)
    sphere = NeuralSphere(
        1,
        "Output",
        n,
        field=Field.OUTER,
        origin=Origin.BOOTSTRAP,
        device=torch.device("cpu"),
        dtype=torch.float32,
        generator=gen,
        plasticity=_pred_on(),
        leak=0.5,
        emission_threshold=0.0,
    )
    sphere.ensure_router(n_routes, generator=torch.Generator().manual_seed(1))
    return sphere


def test_fixed_routing_floods_all_middles():
    org = _routed(0, "fixed")
    _drive(org)
    count, dests = _output_middle_signals(org)
    assert dests == _middle_ids(org)
    n_act = _output_activations(org)
    assert n_act > 0
    assert count > 0
    assert count % len(dests) == 0
    assert org.output_module.W_r is None
    assert org.kernel.traces.of_kind("route") == []


def test_high_threshold_state_routing_selects_one_middle_per_decision():
    org = _routed(0, "state", threshold=1.0e9)
    _drive(org)
    routes = org.kernel.traces.of_kind("route")
    assert routes
    assert all(int(event.data["n"]) == 1 for event in routes)
    count, dests = _output_middle_signals(org)
    n_act = _output_activations(org)
    assert 0 < count <= n_act
    assert dests <= _middle_ids(org)
    assert org.output_module.W_r is not None
    assert org.output_module.W_r.shape[1] == 2 * org.output_module.n_points


def test_route_logits_are_w_r_times_hp_not_state_prefix():
    n_routes = 3
    sphere = _router_sphere(n=4, n_routes=n_routes)
    sphere.H = torch.tensor([0.9, -0.4, 0.2, 0.1])
    sphere._open_prediction = torch.tensor([0.3, 0.5, -0.2, 0.8])
    sphere.W_r = torch.arange(n_routes * 8, dtype=torch.float32).reshape(n_routes, 8) * 0.01
    sphere.b_r = torch.tensor([0.1, -0.2, 0.05])
    feat = torch.cat([sphere.H, sphere._open_prediction])
    expected = sphere.W_r @ feat + sphere.b_r
    z = sphere.route_logits(n_routes, use_prediction=True)
    assert torch.allclose(z, expected)
    assert not torch.allclose(z, sphere.H[:n_routes])
    z_state = sphere.route_logits(n_routes, use_prediction=False)
    expected_state = sphere.W_r @ torch.cat([sphere.H, torch.zeros(4)]) + sphere.b_r
    assert torch.allclose(z_state, expected_state)
    assert not torch.allclose(z, z_state)


def test_prediction_arm_scores_change_when_p_changes_at_fixed_h():
    sphere = _router_sphere()
    sphere.H = torch.tensor([0.4, -0.1, 0.7, -0.3])
    sphere._open_prediction = torch.tensor([0.2, 0.8, -0.5, 0.1])
    z0 = sphere.route_logits(3, use_prediction=True).detach().clone()
    z_state_0 = sphere.route_logits(3, use_prediction=False).detach().clone()
    sphere._open_prediction = sphere._open_prediction + 0.5
    z1 = sphere.route_logits(3, use_prediction=True)
    z_state_1 = sphere.route_logits(3, use_prediction=False)
    assert not torch.allclose(z0, z1)
    assert torch.allclose(z_state_0, z_state_1)


def test_only_output_routes():
    org = _routed(3, "prediction")
    _drive(org, ticks=10)
    for module in org.kernel.registry:
        if module.name == "Output":
            assert module.is_router
            assert module.W_r is not None
        else:
            assert not module.is_router
            assert module.W_r is None
    out_id = org.output_module.id
    middle = org.kernel.registry.require("Middle-0")
    emitted = {
        event.data.get("dest")
        for event in org.kernel.traces.of_kind("signal")
        if event.data.get("src") == "Middle-0"
    }
    assert out_id in emitted
    topo = {conn.dest_id for conn in org.kernel.connections if conn.source_id == middle.id}
    assert topo.issubset(emitted) or len(emitted) >= 2


def test_learned_routing_still_emits_env_output():
    org = _routed(4, "prediction")
    _drive(org)
    assert org.kernel.traces.of_kind("output")
    assert org.kernel.drain_outputs()


def test_learned_routing_flag_follows_mode():
    f = _routed(0, "fixed")
    s = _routed(0, "sparse")
    r = _routed(0, "state")
    p = _routed(0, "prediction")
    assert f.config.flags.learned_routing is False
    assert s.config.flags.learned_routing is False
    assert s.config.routing.gated is True
    assert r.config.flags.learned_routing is True
    assert p.config.flags.learned_routing is True
    assert p.config.routing.uses_prediction is True
    assert r.config.routing.uses_prediction is False
    assert s.config.routing.learned is False


def test_matched_arms_share_initial_sphere_weights():
    f = _routed(7, "fixed")
    r = _routed(7, "state")
    p = _routed(7, "prediction")
    for name in ("Input", "Output", "Middle-0", "Middle-2", "Core-0"):
        assert torch.equal(
            f.kernel.registry.require(name).w_h_self, r.kernel.registry.require(name).w_h_self
        )
        assert torch.equal(
            f.kernel.registry.require(name).w_h_self, p.kernel.registry.require(name).w_h_self
        )
        assert torch.equal(
            f.kernel.registry.require(name).w_pred_self,
            r.kernel.registry.require(name).w_pred_self,
        )
    assert f.output_module.W_r is None
    assert r.output_module.W_r is None
    assert p.output_module.W_r is None
    assert f.config.plasticity.lr_pred == 0.001
    assert r.config.plasticity.lr_pred == 0.001
    assert p.config.plasticity.lr_pred == 0.001


def test_prediction_and_state_routing_diverge_once_p_is_nonzero():
    r = _routed(11, "state")
    p = _routed(11, "prediction")
    x = _impulse()
    for _ in range(6):
        r.inject(x)
        p.inject(x)
        r.run_ticks(3)
        p.run_ticks(3)
    assert r.output_module.W_r is not None
    assert p.output_module.W_r is not None
    assert r.output_module._open_prediction is not None
    assert float(p.output_module._open_prediction.abs().sum()) > 0
    assert not torch.equal(r.output_module.W_r, p.output_module.W_r)
    assert complete_state_hash(r.kernel) != complete_state_hash(p.kernel)


def test_learned_routing_twins_match():
    def roll(seed: int):
        org = _routed(seed, "prediction")
        g = torch.Generator().manual_seed(seed + 3)
        for _ in range(5):
            org.inject(torch.randn(4, generator=g))
            org.run_ticks(4)
        return complete_state_hash(org.kernel), complete_trace_hash(org.kernel.traces)

    assert roll(11) == roll(11)


def test_checkpoint_restores_routing_head(tmp_path: Path):
    live = _routed(13, "prediction")
    _drive(live, ticks=8)
    assert live.output_module.W_r is not None
    assert live.output_module._route_feat is not None
    ckpt = tmp_path / "route.pt"
    live.checkpoint(ckpt)

    restored = _routed(13, "prediction")
    restored.restore(ckpt)
    assert torch.equal(live.output_module.W_r, restored.output_module.W_r)
    assert torch.equal(live.output_module.b_r, restored.output_module.b_r)
    assert abs(live.output_module._route_ema_l - restored.output_module._route_ema_l) < 1e-6
    assert torch.equal(live.output_module._route_feat, restored.output_module._route_feat)
    assert complete_state_hash(live.kernel) == complete_state_hash(restored.kernel)

    more = torch.tensor([0.0, 1.0, 0.0, 0.0])
    live.inject(more)
    restored.inject(more)
    live.run_ticks(5)
    restored.run_ticks(5)
    assert complete_state_hash(live.kernel) == complete_state_hash(restored.kernel)
    assert torch.equal(live.output_module.W_r, restored.output_module.W_r)


def test_routing_update_does_not_change_w_pred():
    org = _routed(2, "prediction")
    out = org.output_module
    _drive(org, ticks=6)
    before = out.w_pred_self.detach().clone()
    mse = out._last_prediction_mse
    assert mse is not None
    out.apply_routing_update(float(mse), org.config.routing.lr_route)
    assert torch.equal(out.w_pred_self, before)


def test_learned_routing_is_not_a_kernel_reward():
    org = _routed(1, "prediction")
    assert not hasattr(org.kernel, "reward")
    assert not hasattr(org.kernel, "utility")
    _drive(org, ticks=4)
    assert not hasattr(org.kernel, "reward")


def test_v2_003_keeps_phase1_prediction_rates():
    from main import _plasticity_from_protocol, _routing_from_protocol, load_protocol

    expected = {"F": "fixed", "S": "sparse", "R": "state", "P": "prediction"}
    for name, mode in expected.items():
        spec = load_protocol(Path("experiments") / f"v2-003-{name}.yaml")
        plast = _plasticity_from_protocol(spec, True)
        assert plast.lr_pred == 0.001
        assert plast.lr_recon == 0.0
        assert plast.lr_hebb == 0.0
        assert plast.homeostatic_rate == 0.0
        routing = _routing_from_protocol(spec)
        assert routing.mode == mode
        assert spec["phase"] == 2


def test_select_routes_falls_back_to_argmax():
    sphere = _router_sphere()
    scores = torch.tensor([-0.4, -0.1, -0.9])
    chosen = sphere.select_routes(3, scores, threshold=0.0)
    assert chosen == [1]


def test_sparse_matches_state_route_widths_and_creates_no_w_r():
    r = _routed(5, "state")
    _drive(r, ticks=12)
    widths = r.kernel.traces.route_widths()
    assert widths
    s = _routed(5, "sparse")
    s.kernel.set_sparse_widths(widths)
    _drive(s, ticks=12)
    assert s.output_module.W_r is None
    assert r.output_module.W_r is not None
    sw = s.kernel.traces.route_widths()
    n = min(len(widths), len(sw))
    assert n > 0
    assert sw[:n] == widths[:n]


def test_sparse_width_one_does_not_flood():
    org = _routed(0, "sparse")
    org.kernel.set_sparse_widths([1] * 64)
    _drive(org)
    routes = org.kernel.traces.of_kind("route")
    assert routes
    assert all(int(event.data["n"]) == 1 for event in routes)
    count, dests = _output_middle_signals(org)
    n_act = _output_activations(org)
    assert 0 < count <= n_act
    assert dests <= _middle_ids(org)


def test_sparse_twins_match():
    widths = [1, 2, 1, 1, 2, 1]

    def roll(seed: int):
        org = _routed(seed, "sparse")
        org.kernel.set_sparse_widths(widths)
        g = torch.Generator().manual_seed(seed + 3)
        for _ in range(4):
            org.inject(torch.randn(4, generator=g))
            org.run_ticks(4)
        return complete_state_hash(org.kernel), complete_trace_hash(org.kernel.traces)

    assert roll(11) == roll(11)


def test_sparse_checkpoint_restores_width_cursor(tmp_path: Path):
    widths = [1, 2, 1, 2, 1, 2, 1, 2]
    live = _routed(9, "sparse")
    live.kernel.set_sparse_widths(widths)
    _drive(live, ticks=6)
    ckpt = tmp_path / "sparse.pt"
    live.checkpoint(ckpt)

    restored = _routed(9, "sparse")
    restored.restore(ckpt)
    assert list(restored.kernel._sparse_widths) == list(live.kernel._sparse_widths)
    assert restored.kernel._sparse_index == live.kernel._sparse_index
    assert restored.kernel._sparse_choice_seq == live.kernel._sparse_choice_seq
    assert complete_state_hash(live.kernel) == complete_state_hash(restored.kernel)

    more = torch.tensor([0.0, 1.0, 0.0, 0.0])
    live.inject(more)
    restored.inject(more)
    live.run_ticks(5)
    restored.run_ticks(5)
    assert complete_state_hash(live.kernel) == complete_state_hash(restored.kernel)


def test_sparse_dests_are_not_the_learned_policy():
    r = _routed(8, "state")
    _drive(r, ticks=14)
    widths = r.kernel.traces.route_widths()
    s = _routed(8, "sparse")
    s.kernel.set_sparse_widths(widths)
    _drive(s, ticks=14)
    r_dests = [tuple(event.data.get("dests") or []) for event in r.kernel.traces.of_kind("route")]
    s_dests = [tuple(event.data.get("dests") or []) for event in s.kernel.traces.of_kind("route")]
    n = min(len(r_dests), len(s_dests))
    assert n > 0
    assert r_dests[:n] != s_dests[:n]
