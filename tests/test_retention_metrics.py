"""Host-only r change diagnostics. Do not enter the organism."""

from __future__ import annotations

from pathlib import Path

import torch

from environments.cued_mode import CuedModeEnv
from environments.signal_prediction import SignalPredictionEnv
from experiments.report import write_run
from experiments.retention_metrics import (
    R_CHANGE_EPS,
    r_change_metrics,
    r_change_report,
    snapshot_r,
)
from experiments.upgrade_metrics import field_activity
from main import simulate
from organism import Organism
from organism.config import tiny_config
from storage.hashing import complete_state_hash


def test_snapshot_and_metrics_do_not_change_state_hash():
    org = Organism(tiny_config(4))
    before = complete_state_hash(org.kernel)
    snap = snapshot_r(org)
    r_change_metrics(org, snap)
    r_change_report(org, snap)
    field_activity(org)
    assert complete_state_hash(org.kernel) == before
    assert snap
    for tensor in snap.values():
        assert tensor.device.type == "cpu"


def test_frozen_r_has_zero_delta():
    org = Organism(tiny_config(4))
    snap = snapshot_r(org)
    metrics = r_change_metrics(org, snap)
    assert metrics["r_has_initial"] == 1.0
    assert metrics["all_r_frac_changed"] == 0.0
    assert metrics["all_r_delta_mean"] == 0.0
    assert metrics["all_r_delta_abs_mean"] == 0.0
    assert metrics["all_r_initial_mean"] == metrics["all_r_final_mean"]
    assert metrics["core_r_frac_changed"] == 0.0
    assert "Middle-0" in r_change_report(org, snap)["modules"]


def test_r_change_metrics_detects_motion_and_bounds():
    org = Organism(tiny_config(4))
    snap = snapshot_r(org)
    middle = org.kernel.registry.require("Middle-0")
    with torch.no_grad():
        middle.r[0] = 0.15
        middle.r[1] = 1.0
        middle.r[2] = 0.0
    metrics = r_change_metrics(org, snap, eps=R_CHANGE_EPS)
    assert metrics["middle_r_frac_changed"] > 0.0
    assert metrics["all_r_frac_changed"] > 0.0
    assert metrics["middle_r_delta_abs_mean"] > 0.0
    assert metrics["middle_r_frac_bound0"] > 0.0
    assert metrics["middle_r_frac_bound1"] > 0.0
    tiny = org.kernel.registry.require("Middle-0")
    with torch.no_grad():
        tiny.r.copy_(snap[int(tiny.id)].to(device=tiny.r.device, dtype=tiny.r.dtype))
        tiny.r[0] = float(snap[int(tiny.id)][0]) + (R_CHANGE_EPS / 10.0)
    quiet = r_change_metrics(org, snap)
    # Other points restored; one sub-threshold nudge should not count.
    assert quiet["middle_r_frac_changed"] == 0.0


def test_write_run_records_saturation_and_r(tmp_path: Path):
    org = Organism(tiny_config(2))
    snap = snapshot_r(org)
    env = SignalPredictionEnv(seed=2, input_size=4, period=4, length=16)
    rows = simulate(org, env, ticks=3, inner=2)
    proto = tmp_path / "p.yaml"
    proto.write_text("name: t\nticks: 3\n", encoding="utf-8")
    report = write_run(
        out_dir=tmp_path / "run",
        protocol_path=proto,
        spec={"name": "t", "ticks": 3, "ticks_yaml": 3},
        organism=org,
        env=env,
        start_hash="x",
        metrics_rows=rows,
        run_source_hash="s",
        run_protocol_hash="p",
        write_checkpoint=False,
        r_initial=snap,
    )
    metrics = report["metrics"]
    assert "core_saturation_frac" in metrics
    assert "middle_saturation_frac" in metrics
    assert "outer_saturation_frac" in metrics
    assert 0.0 <= metrics["core_saturation_frac"] <= 1.0
    assert metrics["all_r_frac_changed"] == 0.0
    assert "retention" in report
    assert report["retention"]["has_initial"] is True
    assert "core" in report["retention"]["fields"]


def test_cued_mode_scores_one_output_per_outer_step():
    assert CuedModeEnv.one_action_per_step is True
    org = Organism(tiny_config(1))
    env = CuedModeEnv(seed=1, input_size=4, length=16, hold_min=13, hold_max=31)
    simulate(org, env, ticks=4, inner=6)
    assert len(env._eval_rows) == 4
    m = env.metrics()
    assert m["n_eval"] == 4.0
    assert m["one_action_per_step"] == 1.0
    n_out = int(org.kernel.traces.compute_metrics().get("n_outputs") or 0)
    assert n_out >= 4

    org2 = Organism(tiny_config(1))
    env2 = CuedModeEnv(seed=1, input_size=4, length=16, hold_min=13, hold_max=31)
    env2.one_action_per_step = False
    simulate(org2, env2, ticks=4, inner=6)
    if n_out > 4:
        assert len(env2._eval_rows) > 4
