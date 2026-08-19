from __future__ import annotations

import torch

from kernel.permissions import Field, Origin
from organism import Organism
from organism.config import FeatureFlags, tiny_config
from storage.hashing import complete_state_hash
from substrate.module import ActivationContext, PlasticityContext
from substrate.plasticity import PlasticityConfig, _clip
from substrate.sphere import NeuralSphere


def _pred_cfg(**updates) -> PlasticityConfig:
    cfg = PlasticityConfig(
        enabled=True,
        lr_pred=1.0e-2,
        lr_recon=0.0,
        lr_hebb=0.0,
        homeostatic_rate=0.0,
        max_delta=1.0,
    )
    for key, value in updates.items():
        setattr(cfg, key, value)
    return cfg


def _sphere(seed: int = 0, cfg: PlasticityConfig | None = None) -> NeuralSphere:
    gen = torch.Generator().manual_seed(seed)
    sphere = NeuralSphere(
        1,
        "s",
        4,
        field=Field.OUTER,
        origin=Origin.BOOTSTRAP,
        device=torch.device("cpu"),
        dtype=torch.float32,
        generator=gen,
        plasticity=cfg or _pred_cfg(),
        leak=0.5,
        emission_threshold=0.0,
    )
    g = torch.Generator().manual_seed(seed + 99)
    sphere.W_pred = torch.randn(4, 4, generator=g) * 0.3
    return sphere


def _drive(sphere: NeuralSphere, x: torch.Tensor) -> None:
    sphere.accumulate_input(x)
    sphere.activate([], ActivationContext(tick=0, dt=1, allowed_destinations=()))
    sphere.apply_plasticity(
        PlasticityContext(tick=0, dt=1, last_input=None, last_output=None, actual_next=None)
    )


def _expected_wpred(
    w_pred: torch.Tensor,
    p_due: torch.Tensor,
    h_due: torch.Tensor,
    actual: torch.Tensor,
    cfg: PlasticityConfig,
) -> torch.Tensor:
    err = p_due - actual
    grad = _clip(torch.outer(err, h_due), cfg.max_delta)
    return w_pred - cfg.lr_pred * grad


def test_first_activation_does_not_update_w_pred():
    sphere = _sphere()
    before = sphere.W_pred.detach().clone()
    _drive(sphere, torch.tensor([1.0, 0.0, -0.5, 0.25]))
    assert torch.equal(sphere.W_pred, before)
    assert sphere._open_prediction is not None
    assert sphere._open_prediction_state is not None
    assert torch.equal(sphere._open_prediction, before @ sphere.H)


def test_second_activation_scores_stored_p0_against_x1():
    cfg = _pred_cfg()
    sphere = _sphere(cfg=cfg)
    x0 = torch.tensor([1.0, 0.0, -0.5, 0.25])
    x1 = torch.tensor([0.0, 1.0, 0.5, -0.25])
    w0 = sphere.W_pred.detach().clone()
    _drive(sphere, x0)
    h0 = sphere.H.detach().clone()
    p0 = sphere._open_prediction.detach().clone()
    assert torch.equal(p0, w0 @ h0)
    w_after_0 = sphere.W_pred.detach().clone()
    assert torch.equal(w_after_0, w0)

    _drive(sphere, x1)
    expected = _expected_wpred(w0, p0, h0, x1, cfg)
    assert torch.allclose(sphere.W_pred, expected, atol=1e-6)
    # P_1 is formed *after* the W_pred update.
    assert torch.allclose(sphere._open_prediction, sphere.W_pred @ sphere.H, atol=1e-6)
    assert not torch.allclose(sphere._open_prediction, w0 @ sphere.H, atol=1e-6)

    wrong_x0 = _expected_wpred(w0, p0, h0, x0, cfg)
    wrong_h1 = _expected_wpred(w0, p0, sphere.H, x1, cfg)
    p1 = w0 @ sphere.H
    wrong_p1 = _expected_wpred(w0, p1, h0, x1, cfg)
    assert not torch.allclose(sphere.W_pred, wrong_x0, atol=1e-6)
    assert not torch.allclose(sphere.W_pred, wrong_h1, atol=1e-6)
    assert not torch.allclose(sphere.W_pred, wrong_p1, atol=1e-6)


def test_scored_error_is_p0_minus_x1_not_a_reward():
    sphere = _sphere()
    x0 = torch.tensor([1.0, 0.0, -0.5, 0.25])
    x1 = torch.tensor([0.0, 1.0, 0.5, -0.25])
    _drive(sphere, x0)
    p0 = sphere._open_prediction.detach().clone()
    _drive(sphere, x1)
    expected = float(torch.mean((p0 - x1) ** 2).item())
    assert sphere._last_prediction_mse is not None
    assert abs(sphere._last_prediction_mse - expected) < 1e-6


def test_open_prediction_checkpoint_matches_continuous_second_activation():
    cfg = _pred_cfg()
    x0 = torch.tensor([0.8, -0.2, 0.1, 0.4])
    x1 = torch.tensor([-0.3, 0.9, 0.0, 0.2])
    live = _sphere(seed=3, cfg=cfg)
    _drive(live, x0)
    packed = {}
    packed.update({k: v.detach().clone() for k, v in live.parameters().items()})
    packed.update({k: v.detach().clone() for k, v in live.state_tensors().items()})

    restored = _sphere(seed=3, cfg=_pred_cfg())
    restored.load_tensors(packed)
    assert restored._open_prediction is not None
    assert torch.equal(restored._open_prediction, live._open_prediction)
    assert torch.equal(restored._open_prediction_state, live._open_prediction_state)

    _drive(live, x1)
    _drive(restored, x1)
    assert torch.equal(live.W_pred, restored.W_pred)
    assert torch.equal(live.H, restored.H)


def test_weights_unchanged_when_plasticity_off(organism, impulse):
    sphere = organism.kernel.registry.require("Middle-0")
    before = sphere.W_h.detach().clone()
    organism.inject(impulse)
    organism.run_ticks(8)
    assert torch.equal(sphere.W_h, before)


def test_weights_change_when_plasticity_on():
    flags = FeatureFlags(plasticity=True)
    cfg = tiny_config(
        8,
        flags=flags,
        plasticity=PlasticityConfig(enabled=True, lr_hebb=1e-3, lr_pred=1e-3),
    )
    org = Organism(cfg)
    sphere = org.kernel.registry.require("Middle-0")
    before = sphere.W_h.detach().clone()
    for i in range(12):
        org.inject(torch.tensor([1.0 if i % 4 == 0 else 0.0, 0.5, 0.0, -0.25]))
        org.run_ticks(3)
    assert not torch.equal(sphere.W_h, before)
    assert torch.isfinite(sphere.W_h).all()


def test_kernel_still_has_no_reward_under_plasticity():
    flags = FeatureFlags(plasticity=True)
    org = Organism(tiny_config(1, flags=flags, plasticity=PlasticityConfig(enabled=True)))
    assert not hasattr(org.kernel, "reward")
    assert not hasattr(org.kernel, "utility")
    assert not hasattr(org.kernel, "goal")
    org.inject(torch.ones(4))
    org.run_ticks(4)
    assert not hasattr(org.kernel, "reward")


def _plastic_rollout(seed: int):
    flags = FeatureFlags(plasticity=True)
    org = Organism(
        tiny_config(seed, flags=flags, plasticity=PlasticityConfig(enabled=True, lr_pred=1e-3))
    )
    g = torch.Generator().manual_seed(seed + 7)
    for _ in range(6):
        org.inject(torch.randn(4, generator=g))
        org.run_ticks(3)
    return complete_state_hash(org.kernel)


def test_plasticity_twins_match():
    assert _plastic_rollout(11) == _plastic_rollout(11)


def test_w_pred_transplant_into_fresh_organism_does_not_carry_train_state():
    from experiments.phase1_transfer import extract_w_pred, implant_w_pred

    flags = FeatureFlags(plasticity=True)
    trained = Organism(
        tiny_config(7, flags=flags, plasticity=PlasticityConfig(enabled=True, lr_pred=1e-2))
    )
    trained.inject(torch.tensor([1.0, 0.0, 0.0, 0.0]))
    trained.run_ticks(6)
    assert trained.kernel.clock > 0
    weights = extract_w_pred(trained)
    assert weights

    fresh = Organism(tiny_config(7, flags=flags, plasticity=PlasticityConfig(enabled=False, lr_pred=0.0)))
    implant_w_pred(fresh, weights)
    assert fresh.kernel.clock == 0
    assert fresh.kernel.scheduler.empty()
    assert fresh.kernel.resources.signal_count == 0
    for module in fresh.kernel.registry:
        if module.id in weights:
            assert torch.equal(module.W_pred, weights[module.id])
            assert getattr(module, "_open_prediction", None) is None
            assert float(module.H.abs().sum()) == 0.0


def test_prediction_metrics_are_broken_out_by_module():
    from storage.traces import TraceLog

    log = TraceLog()
    log.record(1, "prediction_error", module="Input", field="outer", mse=0.2)
    log.record(2, "prediction_error", module="Input", field="outer", mse=0.4)
    log.record(3, "prediction_error", module="Core-0", field="core", mse=1.0)
    rows = {row["module"]: row for row in log.prediction_metrics_by_module()}
    assert rows["Input"]["n_predictions"] == 2
    assert rows["Input"]["field"] == "outer"
    assert abs(rows["Input"]["mean_mse"] - 0.3) < 1e-9
    assert rows["Core-0"]["mean_mse"] == 1.0


def test_protocol_yaml_sets_prediction_only_rates():
    from main import _plasticity_from_protocol

    spec = {
        "features": {"plasticity": True},
        "plasticity": {"lr_pred": 0.001, "lr_recon": 0, "lr_hebb": 0, "homeostatic_rate": 0},
    }
    cfg = _plasticity_from_protocol(spec, True)
    assert cfg.enabled is True
    assert cfg.lr_pred == 0.001
    assert cfg.lr_recon == 0.0
    assert cfg.lr_hebb == 0.0
    assert cfg.homeostatic_rate == 0.0
    assert cfg.lr_r == 0.0


def test_frozen_and_plastic_organisms_diverge():
    frozen = Organism(tiny_config(2))
    plastic = Organism(
        tiny_config(
            2,
            flags=FeatureFlags(plasticity=True),
            plasticity=PlasticityConfig(enabled=True, lr_pred=1e-2, lr_hebb=1e-3),
        )
    )
    x = torch.tensor([1.0, 0.25, -0.5, 0.0])
    for _ in range(8):
        frozen.inject(x)
        plastic.inject(x)
        frozen.run_ticks(3)
        plastic.run_ticks(3)
    assert complete_state_hash(frozen.kernel) != complete_state_hash(plastic.kernel)
