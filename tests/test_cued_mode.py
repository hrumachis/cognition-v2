"""Cued two-mode env: retain the last cue, not a modulo clock."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from environments.cued_mode import CuedModeEnv
from experiments.inspect_run import INSPECT_KEYS, inspect_run, run_inspect
from main import build_parser, config_from_protocol, load_protocol


def _env(seed: int = 0, length: int = 200) -> CuedModeEnv:
    return CuedModeEnv(
        seed=seed, input_size=10, length=length, hold_min=13, hold_max=31, period=4
    )


def test_schedule_is_seed_deterministic_and_not_period_32():
    a = _env(3)
    b = _env(3)
    c = _env(4)
    assert a._modes[:80] == b._modes[:80]
    assert a._cue_times == b._cue_times
    assert a._modes[:80] != c._modes[:80]
    assert any(a._mode_at(t) != a._mode_at(t + 32) for t in range(40))


def test_probe_label_is_stretch_and_ambiguous_aware():
    env = _env(0, length=80)
    env.reset()
    lab = env.probe_label()
    assert lab["t"] == 0
    assert lab["cued"] is True
    assert lab["stretch_id"] == 0
    assert lab["ambiguous"] is False
    assert lab["input"] is not None
    found_amb = False
    for _ in range(40):
        obs = env.observe()
        if obs is None:
            break
        lab = env.probe_label()
        if env._cued_at(lab["t"]):
            assert lab["cued"] is True
            assert lab["ambiguous"] is False
        if lab["ambiguous"]:
            found_amb = True
            assert lab["symbol"] in (0, 2)
            assert lab["cued"] is False
    assert found_amb
    assert env._stretch_id_at(0) == 0
    later = max(env._cue_times)
    if later > 0:
        assert env._stretch_id_at(later) > 0


def test_cue_only_when_mode_switches():
    env = _env(0)
    assert env._cued_at(0)
    for t in range(1, 80):
        if env._cued_at(t):
            assert env._mode_at(t) != env._mode_at(t - 1)
        else:
            assert env._mode_at(t) == env._mode_at(t - 1)
    obs0 = env.reset()
    assert float(obs0[-2]) + float(obs0[-1]) == 1.0
    obs1 = env.observe()
    assert float(obs1[-2]) == 0.0
    assert float(obs1[-1]) == 0.0


def test_uncued_zero_next_depends_on_retained_mode():
    env = _env(0, length=250)
    found: dict[str, int] = {}
    for t in range(1, 200):
        if env._symbol_at(t) != 0:
            continue
        if env._cued_at(t):
            continue
        mode = env._mode_at(t)
        if mode not in found:
            found[mode] = t
        if len(found) == 2:
            break
    assert set(found) == {"A", "B"}
    next_a = env._symbol_at(found["A"] + 1)
    next_b = env._symbol_at(found["B"] + 1)
    assert next_a == 1
    assert next_b == 3


def test_receive_scores_next_symbol_not_cue():
    env = _env(0, length=8)
    env.reset()
    target = env._symbol_vec(env._symbol_at(1))
    events = env.receive(target)
    assert events
    assert events[0].data["mse"] == 0.0
    assert events[0].data["next_symbol"] == env._symbol_at(1)
    assert "since_cue" in events[0].data
    assert "ambiguous" in events[0].data


def test_memory_metrics_include_uncued_ambiguous_and_lags():
    env = _env(1, length=40)
    env.reset()
    for _ in range(12):
        nxt = env._symbol_at(env.t)
        env.receive(env._symbol_vec(nxt))
        env.observe()
    m = env.metrics()
    assert "uncued_ambiguous_n" in m
    assert "uncued_ambiguous_acc" in m
    assert "uncued_ambiguous_mse" in m
    assert m["n_eval"] == 12.0
    assert m["one_action_per_step"] == 1.0
    for lag in (1, 4, 8, 12):
        assert f"memory_lag_{lag}_mse" in m
        assert f"memory_lag_{lag}_acc" in m


def test_v2_009_is_prediction_only_and_r_arm_is_retention():
    p = config_from_protocol(load_protocol(Path("experiments") / "v2-009-cued-mode.yaml"))
    r = config_from_protocol(load_protocol(Path("experiments") / "v2-009-cued-mode-R.yaml"))
    assert p.plasticity.lr_pred == 0.001
    assert p.plasticity.lr_r == 0.0
    assert p.plasticity.lr_hebb == 0.0
    assert p.routing.mode == "fixed"
    assert p.flags.radial_timescales is False
    assert p.flags.learnable_geometry is False
    assert r.plasticity.lr_pred == 0.001
    assert r.plasticity.lr_r == 0.01
    assert r.plasticity.lr_hebb == 0.0
    assert r.routing.mode == "fixed"
    assert r.flags.radial_timescales is False
    assert r.flags.learnable_geometry is False


def test_inspect_run_reads_report_keys(tmp_path: Path):
    payload = {
        "name": "v2-009-cued-mode",
        "ticks": 300,
        "metrics": {
            "uncued_ambiguous_acc": 0.25,
            "uncued_ambiguous_mse": 0.8,
            "memory_lag_1_acc": 0.5,
            "dominant_period": 2,
            "n_unique_patterns": 4,
            "mode_decode_input_acc": 0.5,
            "mode_decode_best_acc": 0.81,
        },
        "retention": {"has_initial": True, "all": {"frac_changed": 0.0}},
        "mode_decode": {"n": 10, "best_module": "Core-1", "best_acc": 0.81},
    }
    (tmp_path / "report.json").write_text(json.dumps(payload), encoding="utf-8")
    out = inspect_run(tmp_path)
    assert out["uncued_ambiguous_acc"] == 0.25
    assert out["dominant_period"] == 2
    assert out["ticks"] == 300
    assert out["memory_lag_4_acc"] is None
    assert "uncued_ambiguous_acc" in INSPECT_KEYS
    assert "all_r_frac_changed" in INSPECT_KEYS
    assert "core_saturation_frac" in INSPECT_KEYS
    assert "mode_decode_input_acc" in INSPECT_KEYS
    assert "mode_decode_best_acc" in INSPECT_KEYS
    assert out["all_r_frac_changed"] is None
    assert out["n_eval"] is None
    assert out["retention"]["has_initial"] is True
    assert out["mode_decode_input_acc"] == 0.5
    assert out["mode_decode"]["best_module"] == "Core-1"
    args = build_parser().parse_args(["inspect-run", str(tmp_path)])
    assert args.cmd == "inspect-run"
    assert run_inspect(tmp_path) == 0
    missing = tmp_path / "empty"
    missing.mkdir()
    with pytest.raises(FileNotFoundError):
        inspect_run(missing)
    assert run_inspect(missing) == 1


def test_cued_mode_dump_load_roundtrip():
    env = _env(1, length=40)
    env.reset()
    for _ in range(6):
        env.observe()
    blob = env.dump_state()
    other = _env(1, length=40)
    other.load_state(blob)
    assert other.t == env.t
    assert other._last_symbol == env._last_symbol
    assert other._last_mode == env._last_mode
    assert other._modes == env._modes
    assert torch.equal(other._last_obs, env._last_obs)
