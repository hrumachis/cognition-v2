"""Local-P1 protocol and windowed MSE helpers."""

from __future__ import annotations

from pathlib import Path

from experiments.local_p1_confirm import WINDOWS, window_means
from main import config_from_protocol, load_protocol


def test_v2_007_keeps_lr_pred_and_local_substrate():
    p = config_from_protocol(load_protocol(Path("experiments") / "v2-007-P.yaml"))
    f = config_from_protocol(load_protocol(Path("experiments") / "v2-007-F.yaml"))
    assert p.plasticity.lr_pred == 0.001
    assert f.plasticity.lr_pred == 0.0
    assert p.plasticity.lr_r == 0.0
    assert p.plasticity.lr_hebb == 0.0
    assert p.routing.mode == "fixed"
    assert p.flags.workbench_active is False
    assert p.flags.radial_timescales is False
    assert p.flags.learnable_geometry is False
    assert p.substrate_revision == "local-sphere-v1"
    assert p.sphere_neighbors == 8


def test_window_means_uses_interval_then_cumulative():
    steps = [1.0] * 100 + [0.5] * 400
    out = window_means(steps, windows=(100, 500))
    assert out["mse_100"] == 1.0
    assert abs(out["mse_500"] - 0.5) < 1e-12
    assert abs(out["mse_cum_500"] - (100 * 1.0 + 400 * 0.5) / 500) < 1e-12
    assert WINDOWS[-1] == 20000
