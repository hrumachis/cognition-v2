"""Output attractor diagnostics. Host-only; not a faculty."""

from __future__ import annotations

import torch

from experiments.attractor import attractor_metrics
from experiments.report import stamp_ticks


def test_period_two_outputs_have_dominant_lag_two():
    a = torch.tensor([1.0, 0.0, 0.0, 0.0])
    b = torch.tensor([0.0, 1.0, 0.0, 0.0])
    series = [a, b, a, b, a, b, a, b]
    metrics = attractor_metrics(series, n_blocks=4, max_lag=8)
    assert metrics["n_unique_patterns"] == 2.0
    assert metrics["dominant_period"] == 2.0
    assert metrics["lag2_similarity"] > metrics["lag1_similarity"]
    assert metrics["mean_block_selectivity"] > 0.5


def test_constant_output_is_one_pattern_and_unselective():
    ones = [torch.ones(8) for _ in range(10)]
    metrics = attractor_metrics(ones, n_blocks=4)
    assert metrics["n_unique_patterns"] == 1.0
    assert metrics["mean_block_selectivity"] < 0.05
    assert metrics["lag1_similarity"] > 0.99


def test_stamp_ticks_records_yaml_and_actual():
    spec = {"ticks": 20000, "name": "x"}
    used = stamp_ticks(spec, 5000)
    assert used == 5000
    assert spec["ticks"] == 5000
    assert spec["ticks_yaml"] == 20000
    spec2 = {"ticks": 1000}
    assert stamp_ticks(spec2, None) == 1000
    assert spec2["ticks_yaml"] == 1000
