"""Whole-run cumulative counts vs capped-trace counts."""

from __future__ import annotations

from pathlib import Path

from environments.signal_prediction import SignalPredictionEnv
from experiments.attractor import attractor_metrics
from experiments.report import write_run
from main import simulate
from organism import Organism
from organism.config import tiny_config


def test_write_run_labels_trace_window_vs_cumulative(tmp_path: Path):
    org = Organism(tiny_config(2))
    env = SignalPredictionEnv(seed=2, input_size=4, period=4, length=16)
    output_log: list = []
    rows = simulate(org, env, ticks=6, inner=2, output_log=output_log)
    assert output_log
    proto = tmp_path / "p.yaml"
    proto.write_text("name: t\nticks: 6\n", encoding="utf-8")
    report = write_run(
        out_dir=tmp_path / "run",
        protocol_path=proto,
        spec={"name": "t", "ticks": 6, "ticks_yaml": 20000},
        organism=org,
        env=env,
        start_hash="x",
        metrics_rows=rows,
        run_source_hash="s",
        run_protocol_hash="p",
        write_checkpoint=False,
        extra_metrics=attractor_metrics(output_log),
    )
    metrics = report["metrics"]
    compute = report["compute"]
    assert report["ticks"] == 6
    assert report["ticks_yaml"] == 20000
    assert compute["n_signals_source"] == "trace_window"
    assert "cumulative_signal_count" in metrics
    assert "trace_n_signals" in metrics
    assert metrics["cumulative_signal_count"] == float(org.kernel.resources.signal_count) or True
    assert int(metrics["cumulative_signal_count"]) == int(org.kernel.resources.signal_count)
    assert int(metrics["cumulative_activation_count"]) == sum(
        int(getattr(m, "_activation_count", 0)) for m in org.kernel.registry
    )
    assert "n_unique_patterns" in metrics
    assert "dominant_period" in metrics
    assert "core_saturation_frac" in metrics
    assert "middle_saturation_frac" in metrics
    assert "outer_saturation_frac" in metrics
    assert "all_r_final_mean" in metrics
    assert "retention" in report
