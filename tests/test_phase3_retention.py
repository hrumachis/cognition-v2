from __future__ import annotations

from pathlib import Path

import torch

from kernel.permissions import Field, Origin
from organism import Organism
from organism.config import FeatureFlags, tiny_config
from storage.hashing import complete_state_hash, complete_trace_hash
from substrate.plasticity import PlasticityConfig
from substrate.sphere import NeuralSphere


def _pred_cfg(**updates) -> PlasticityConfig:
    cfg = PlasticityConfig(
        enabled=True,
        lr_pred=1.0e-3,
        lr_r=0.0,
        lr_recon=0.0,
        lr_hebb=0.0,
        homeostatic_rate=0.0,
        max_delta=1.0e-2,
    )
    for key, value in updates.items():
        setattr(cfg, key, value)
    return cfg


def _organism(seed: int, lr_r: float = 0.0) -> Organism:
    return Organism(
        tiny_config(
            seed,
            flags=FeatureFlags(plasticity=True),
            plasticity=_pred_cfg(lr_r=lr_r),
        )
    )


def _impulse() -> torch.Tensor:
    return torch.tensor([1.0, 0.0, -0.5, 0.25])


def test_uniform_r_recovers_scalar_leak_mix():
    gen = torch.Generator().manual_seed(0)
    sphere = NeuralSphere(
        1,
        "s",
        8,
        field=Field.OUTER,
        origin=Origin.BOOTSTRAP,
        device=torch.device("cpu"),
        dtype=torch.float32,
        generator=gen,
        leak=0.4,
    )
    assert torch.allclose(sphere.r, torch.full((8,), 0.6))
    x = torch.zeros(8)
    sphere.H = torch.linspace(-0.5, 0.5, 8)
    h_r = sphere.dynamics(x)
    h_new = sphere._last_hhat
    expected = 0.6 * torch.linspace(-0.5, 0.5, 8) + 0.4 * h_new + 0.25 * x
    expected = torch.clamp(expected, -1.0, 1.0)
    assert torch.allclose(h_r, expected)


def test_fixed_retention_does_not_move_r():
    org = _organism(3, lr_r=0.0)
    before = {m.name: m.r.detach().clone() for m in org.kernel.registry}
    org.inject(_impulse())
    org.run_ticks(12)
    for module in org.kernel.registry:
        assert torch.equal(module.r, before[module.name])
        assert torch.allclose(module.r, torch.full_like(module.r, 1.0 - module.leak))


def test_learnable_retention_moves_and_stays_in_unit_interval():
    org = _organism(3, lr_r=0.01)
    before = org.kernel.registry.require("Middle-0").r.detach().clone()
    for _ in range(8):
        org.inject(_impulse())
        org.run_ticks(3)
    after = org.kernel.registry.require("Middle-0").r
    assert not torch.equal(after, before)
    assert torch.all(after >= 0.0)
    assert torch.all(after <= 1.0)


def test_first_activation_does_not_update_r():
    org = _organism(1, lr_r=0.01)
    sphere = org.kernel.registry.require("Input")
    before = sphere.r.detach().clone()
    org.inject(_impulse())
    org.run_ticks(1)
    # One kernel tick may not even activate every sphere; if Input activated
    # once there is no due (hprev, hhat) pair yet.
    if sphere._activation_count <= 1:
        assert torch.equal(sphere.r, before)


def test_matched_arms_share_initial_r_and_weights():
    f = _organism(7, lr_r=0.0)
    l = _organism(7, lr_r=0.01)
    for name in ("Input", "Output", "Middle-0", "Core-0"):
        assert torch.equal(f.kernel.registry.require(name).r, l.kernel.registry.require(name).r)
        assert torch.equal(
            f.kernel.registry.require(name).w_h_self, l.kernel.registry.require(name).w_h_self
        )
        assert torch.equal(
            f.kernel.registry.require(name).w_pred_self,
            l.kernel.registry.require(name).w_pred_self,
        )


def test_learnable_retention_twins_match():
    def roll(seed: int):
        org = _organism(seed, lr_r=0.01)
        g = torch.Generator().manual_seed(seed + 3)
        for _ in range(4):
            org.inject(torch.randn(4, generator=g))
            org.run_ticks(4)
        return complete_state_hash(org.kernel), complete_trace_hash(org.kernel.traces)

    assert roll(11) == roll(11)


def test_checkpoint_restores_r(tmp_path: Path):
    live = _organism(9, lr_r=0.01)
    live.inject(_impulse())
    live.run_ticks(8)
    ckpt = tmp_path / "r.pt"
    live.checkpoint(ckpt)
    restored = _organism(9, lr_r=0.01)
    restored.restore(ckpt)
    for module in live.kernel.registry:
        other = restored.kernel.registry.require(module.name)
        assert torch.equal(module.r, other.r), module.name
    assert complete_state_hash(live.kernel) == complete_state_hash(restored.kernel)
    more = torch.tensor([0.0, 1.0, 0.0, 0.0])
    live.inject(more)
    restored.inject(more)
    live.run_ticks(5)
    restored.run_ticks(5)
    assert complete_state_hash(live.kernel) == complete_state_hash(restored.kernel)


def test_retention_update_does_not_change_w_pred_rule_when_lr_r_zero():
    from substrate.module import ActivationContext, PlasticityContext
    from substrate.plasticity import _clip

    cfg = _pred_cfg(lr_r=0.0, lr_pred=1.0e-2, max_delta=1.0)
    gen = torch.Generator().manual_seed(0)
    sphere = NeuralSphere(
        1,
        "s",
        4,
        field=Field.OUTER,
        origin=Origin.BOOTSTRAP,
        device=torch.device("cpu"),
        dtype=torch.float32,
        generator=gen,
        plasticity=cfg,
        leak=0.5,
        emission_threshold=0.0,
    )
    g = torch.Generator().manual_seed(99)
    sphere.w_pred_self = torch.randn(4, generator=g) * 0.3
    if sphere.k_neighbors > 0:
        sphere.W_pred_local = torch.randn(4, sphere.k_neighbors, generator=g) * 0.3
    x0 = torch.tensor([1.0, 0.0, -0.5, 0.25])
    x1 = torch.tensor([0.0, 1.0, 0.5, -0.25])

    def drive(x: torch.Tensor) -> None:
        sphere.accumulate_input(x)
        sphere.activate([], ActivationContext(tick=0, dt=1, allowed_destinations=()))
        sphere.apply_plasticity(
            PlasticityContext(tick=0, dt=1, last_input=None, last_output=None, actual_next=None)
        )

    w0_s = sphere.w_pred_self.detach().clone()
    w0_l = sphere.W_pred_local.detach().clone()
    drive(x0)
    h0 = sphere.H.detach().clone()
    p0 = sphere._open_prediction.detach().clone()
    drive(x1)
    err = p0 - x1
    expected_s = w0_s - cfg.lr_pred * _clip(err * h0, cfg.max_delta)
    expected_l = w0_l
    if sphere.k_neighbors > 0:
        expected_l = w0_l - cfg.lr_pred * _clip(
            err.unsqueeze(1) * h0[sphere.neighbors], cfg.max_delta
        )
    assert torch.allclose(sphere.w_pred_self, expected_s, atol=1e-6)
    assert torch.allclose(sphere.W_pred_local, expected_l, atol=1e-6)


def test_no_memory_module_type():
    org = _organism(0, lr_r=0.01)
    names = {m.name.lower() for m in org.kernel.registry}
    assert "memory" not in names
    assert not any("memory" in n for n in names)
    assert not any(getattr(m, "kind", "") == "Memory" for m in org.kernel.registry)


def test_multi_timescale_is_delayed_copy_of_iid_source():
    from environments.multi_timescale import CHANNEL_NAMES, MultiTimescaleEnv, channel_slices

    env = MultiTimescaleEnv(seed=0, input_size=8, length=48)
    env.reset()
    slices = channel_slices(8)
    obs = {t: env._obs_at(t) for t in range(32)}
    a, b, c, d = slices
    for t in range(16, 32):
        assert torch.equal(obs[t][b], obs[t - 1][a])
        assert torch.equal(obs[t][c], obs[t - 4][a])
        assert torch.equal(obs[t][d], obs[t - 16][a])
    for t in range(31):
        assert torch.equal(obs[t + 1][b], obs[t][a])
    assert not torch.equal(obs[16][a], obs[17][a])
    assert CHANNEL_NAMES == ("A", "B", "C", "D")


def test_current_observation_cannot_predict_long_delay_but_delayed_cue_can():
    """X_t is enough for B_{t+1}=A_t, not for D_{t+1}=u_{t-15}."""
    from environments.multi_timescale import MultiTimescaleEnv, channel_slices

    env = MultiTimescaleEnv(seed=0, input_size=8, length=240)
    env.reset()
    obs = torch.stack([env._obs_at(t) for t in range(240)])
    a, b, _, d = channel_slices(8)
    ts = list(range(16, 238))
    x = obs[ts]
    y_b = obs[[t + 1 for t in ts]][:, b]
    y_d = obs[[t + 1 for t in ts]][:, d]
    y_a = obs[[t + 1 for t in ts]][:, a]
    copy_b = x[:, a]
    cue_d = obs[[t - 15 for t in ts]][:, a]
    assert float(torch.mean((copy_b - y_b) ** 2)) < 1e-6
    assert float(torch.mean((cue_d - y_d) ** 2)) < 1e-6

    n_train = 100

    def holdout_mse(y: torch.Tensor) -> float:
        ones = torch.ones(x.shape[0], 1)
        xb = torch.cat([x, ones], dim=1)
        sol = torch.linalg.lstsq(xb[:n_train], y[:n_train]).solution
        pred = xb[n_train:] @ sol
        return float(torch.mean((pred - y[n_train:]) ** 2))

    def chance_mse(y: torch.Tensor) -> float:
        mu = y[n_train:].mean(dim=0, keepdim=True)
        return float(torch.mean((y[n_train:] - mu) ** 2))

    mse_d = holdout_mse(y_d)
    chance_d = chance_mse(y_d)
    mse_b = holdout_mse(y_b)
    mse_a = holdout_mse(y_a)
    chance_a = chance_mse(y_a)
    assert mse_d > 0.7 * chance_d
    assert mse_b < 0.05 * chance_mse(y_b)
    assert mse_a > 0.7 * chance_a


def test_retention_gradient_uses_w_pred_before_predictor_update():
    from substrate.module import ActivationContext, PlasticityContext
    from substrate.plasticity import _clip

    cfg = _pred_cfg(lr_r=0.01, lr_pred=1.0e-2, max_delta=1.0)
    gen = torch.Generator().manual_seed(0)
    sphere = NeuralSphere(
        1,
        "s",
        4,
        field=Field.OUTER,
        origin=Origin.BOOTSTRAP,
        device=torch.device("cpu"),
        dtype=torch.float32,
        generator=gen,
        plasticity=cfg,
        leak=0.5,
        emission_threshold=0.0,
    )
    g = torch.Generator().manual_seed(99)
    sphere.w_pred_self = torch.randn(4, generator=g) * 0.3
    if sphere.k_neighbors > 0:
        sphere.W_pred_local = torch.randn(4, sphere.k_neighbors, generator=g) * 0.3
    x0 = torch.tensor([1.0, 0.0, -0.5, 0.25])
    x1 = torch.tensor([0.0, 1.0, 0.5, -0.25])

    def drive(x: torch.Tensor) -> None:
        sphere.accumulate_input(x)
        sphere.activate([], ActivationContext(tick=0, dt=1, allowed_destinations=()))
        sphere.apply_plasticity(
            PlasticityContext(tick=0, dt=1, last_input=None, last_output=None, actual_next=None)
        )

    drive(x0)
    w0_s = sphere.w_pred_self.detach().clone()
    w0_l = sphere.W_pred_local.detach().clone()
    r0 = sphere.r.detach().clone()
    hprev = sphere._open_hprev.detach().clone()
    hhat = sphere._open_hhat.detach().clone()
    p0 = sphere._open_prediction.detach().clone()
    h0 = sphere.H.detach().clone()
    drive(x1)
    err = p0 - x1
    dH = w0_s * err
    if sphere.k_neighbors > 0:
        dH = dH.clone()
        dH.scatter_add_(0, sphere.neighbors.reshape(-1), (w0_l * err.unsqueeze(1)).reshape(-1))
    grad_r = dH * (hprev - hhat)
    expected_r = torch.clamp(r0 - _clip(cfg.lr_r * grad_r, cfg.max_delta), 0.0, 1.0)
    expected_s = w0_s - cfg.lr_pred * _clip(err * h0, cfg.max_delta)
    expected_l = w0_l
    if sphere.k_neighbors > 0:
        expected_l = w0_l - cfg.lr_pred * _clip(
            err.unsqueeze(1) * h0[sphere.neighbors], cfg.max_delta
        )
    assert torch.allclose(sphere.r, expected_r, atol=1e-5)
    assert torch.allclose(sphere.w_pred_self, expected_s, atol=1e-5)
    assert torch.allclose(sphere.W_pred_local, expected_l, atol=1e-5)


def test_multi_timescale_receive_matches_cached_next_obs():
    from environments.multi_timescale import MultiTimescaleEnv

    env = MultiTimescaleEnv(seed=2, input_size=8, length=8)
    first = env.reset()
    nxt = env._obs_at(1)
    env.receive(first)
    observed = env.observe()
    assert observed is not None
    assert torch.equal(observed, nxt)


def test_v2_004_keeps_phase1_prediction_rates():
    from main import _plasticity_from_protocol, _routing_from_protocol, load_protocol

    for name, lr_r in (("F", 0.0), ("L", 0.01)):
        spec = load_protocol(Path("experiments") / f"v2-004-{name}.yaml")
        plast = _plasticity_from_protocol(spec, True)
        assert plast.lr_pred == 0.001
        assert plast.lr_r == lr_r
        assert plast.lr_recon == 0.0
        assert plast.lr_hebb == 0.0
        assert spec["phase"] == 3
        assert spec["environment"]["type"] == "multi_timescale"
        assert _routing_from_protocol(spec).mode == "fixed"
