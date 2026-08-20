"""Live monitor is host instrumentation. It must not change organism hashes."""

from __future__ import annotations

import re
from io import StringIO

import torch

from environments.signal_prediction import SignalPredictionEnv
from experiments.live_monitor import LiveMonitor, parse_seed_list, signal_prediction_view
from main import build_parser, simulate
from organism import Organism
from organism.config import tiny_config
from storage.hashing import complete_state_hash, complete_trace_hash


def test_parse_seed_list_and_compare_upgrade_cli():
    assert parse_seed_list("1,2,3") == [1, 2, 3]
    args = build_parser().parse_args(
        ["compare-upgrade", "--seeds", "1,2,3", "--ticks", "5000", "--live", "--every", "10", "--verbose"]
    )
    assert args.cmd == "compare-upgrade"
    assert args.seeds == "1,2,3"
    assert args.ticks == 5000
    assert args.live is True
    assert args.every == 10
    assert args.verbose is True
    run_args = build_parser().parse_args(
        ["run", "experiments/v2-008-R.yaml", "--live", "--ticks", "1000"]
    )
    assert run_args.live is True
    assert run_args.every == 50
    assert run_args.ticks == 1000


def test_signal_prediction_view_reads_blocks():
    env = SignalPredictionEnv(seed=0, input_size=8, period=4, length=8)
    obs = env.reset()
    assert int(obs[:2].sum()) == 2.0
    fake = torch.tensor([0.1, 0.1, 0.8, 0.8, 0.0, 0.0, 0.0, 0.0])
    view = signal_prediction_view(env, fake)
    assert view is not None
    assert view["input_symbol"] == 0
    assert view["target_symbol"] == 1
    assert view["predicted_symbol"] == 1
    assert view["selective"] is True
    assert view["strongest_blocks"] == [1]
    assert view["active_region"] == (0, 2)
    flat = signal_prediction_view(env, torch.ones(8))
    assert flat is not None
    assert flat["selective"] is False
    assert flat["strongest_blocks"] == [0, 1, 2, 3]


def _roll(*, live: bool) -> tuple[str, str, int, str]:
    org = Organism(tiny_config(3))
    env = SignalPredictionEnv(seed=3, input_size=4, period=4, length=12)
    buf = StringIO()
    monitor = LiveMonitor(enabled=live, every=1, stream=buf, seed=3, arm="B")
    simulate(org, env, ticks=6, inner=2, live=monitor if live else None)
    return (
        complete_state_hash(org.kernel),
        complete_trace_hash(org.kernel.traces),
        len(org.kernel.traces.events),
        buf.getvalue(),
    )


def test_live_monitor_does_not_change_state_or_trace_hash():
    quiet_state, quiet_trace, quiet_n, quiet_text = _roll(live=False)
    live_state, live_trace, live_n, live_text = _roll(live=True)
    assert quiet_text == ""
    assert live_state == quiet_state
    assert live_trace == quiet_trace
    assert live_n == quiet_n
    assert "Cognition v2" in live_text
    assert "WHAT JUST HAPPENED" in live_text
    assert "CORE" in live_text
    assert "GEOMETRY" in live_text
    assert "prediction learning" in live_text
    assert "Output is not a class label" in live_text or "not selective" in live_text


def test_live_activity_survives_trace_buffer_overflow():
    org = Organism(tiny_config(5))
    org.kernel.traces.capacity = 20
    env = SignalPredictionEnv(seed=5, input_size=4, period=4, length=40)
    buf = StringIO()
    monitor = LiveMonitor(enabled=True, every=1, stream=buf, seed=5, arm="B")
    simulate(org, env, ticks=12, inner=3, live=monitor)
    assert len(org.kernel.traces.events) <= 20
    text = buf.getvalue()
    deltas = [int(m.group(1)) for m in re.finditer(r"activations\s+: \+(\d+)", text)]
    signal_deltas = [int(m.group(1)) for m in re.finditer(r"signals\s+: \+(\d+)", text)]
    assert len(deltas) >= 2
    assert any(v > 0 for v in deltas[-3:])
    assert any(v > 0 for v in signal_deltas[-3:])


def test_live_monitor_does_not_append_traces():
    org = Organism(tiny_config(4))
    env = SignalPredictionEnv(seed=4, input_size=4, period=4, length=8)
    simulate(org, env, ticks=3, inner=1, live=None)
    n = len(org.kernel.traces.events)
    monitor = LiveMonitor(enabled=True, every=1, stream=StringIO(), seed=4)
    monitor.maybe_emit(org, env, step=0, ticks=3, output=torch.zeros(4), events=())
    assert len(org.kernel.traces.events) == n
