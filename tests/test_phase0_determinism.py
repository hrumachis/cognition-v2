from __future__ import annotations

import torch

from organism import Organism, OrganismConfig
from organism.config import tiny_config
from storage.hashing import complete_state_hash, complete_trace_hash


def _rollout(seed: int, telemetry_period: int = 10_000):
    org = Organism(tiny_config(seed, telemetry_period=telemetry_period))
    g = torch.Generator().manual_seed(seed + 99)
    for _ in range(5):
        org.inject(torch.randn(4, generator=g))
        org.run_ticks(4)
    return complete_state_hash(org.kernel), complete_trace_hash(org.kernel.traces), org.kernel.clock


def test_identical_seeds_replay_identical_hashes():
    state_a, trace_a, clock_a = _rollout(11)
    state_b, trace_b, clock_b = _rollout(11)
    assert clock_a == clock_b
    assert state_a == state_b
    assert trace_a == trace_b


def test_different_seeds_diverge():
    state_a, trace_a, _ = _rollout(11)
    state_b, trace_b, _ = _rollout(12)
    assert state_a != state_b
    assert trace_a != trace_b


def test_telemetry_period_does_not_break_determinism():
    """Wall-clock CPU must not enter Meta-0; twins with live telemetry still match."""
    state_a, trace_a, _ = _rollout(3, telemetry_period=2)
    state_b, trace_b, _ = _rollout(3, telemetry_period=2)
    assert state_a == state_b
    assert trace_a == trace_b


def _v2_001_rollout():
    cfg = OrganismConfig(seed=42)
    org = Organism(cfg)
    env_period = 4
    length = 32
    inner = 6
    from environments.signal_prediction import SignalPredictionEnv

    env = SignalPredictionEnv(seed=42, input_size=cfg.input_size, period=env_period, length=length)
    obs = env.reset()
    org.inject(obs)
    for _ in range(length):
        org.step(inner_ticks=inner)
        nxt = env.observe()
        if nxt is None:
            break
        org.inject(nxt)
    return complete_state_hash(org.kernel), complete_trace_hash(org.kernel.traces)


def test_v2_001_full_size_twins_match():
    state_a, trace_a = _v2_001_rollout()
    state_b, trace_b = _v2_001_rollout()
    assert state_a == state_b
    assert trace_a == trace_b
