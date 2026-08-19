from __future__ import annotations

import torch

from environments.signal_prediction import SignalPredictionEnv


def test_reset_then_observe_does_not_repeat_pattern_zero():
    env = SignalPredictionEnv(seed=0, input_size=8, period=4, length=8)
    first = env.reset()
    second = env.observe()
    third = env.observe()
    assert not torch.equal(first, second)
    assert not torch.equal(second, third)
    assert torch.equal(first, env._pattern(0, 4))
    assert torch.equal(second, env._pattern(1, 4))
    assert torch.equal(third, env._pattern(2, 4))


def test_rotate_preserves_transition_structure():
    env = SignalPredictionEnv(seed=0, input_size=8, period=4, length=8, rotate=2)
    assert env._cycle == [2, 3, 0, 1]


def test_sequence_seed_draws_a_different_cycle_from_the_same_family():
    identity = SignalPredictionEnv(seed=0, input_size=8, period=4, length=8)
    other = SignalPredictionEnv(seed=0, input_size=8, period=4, length=8, sequence_seed=99)
    assert identity._cycle == [0, 1, 2, 3]
    assert other._cycle != identity._cycle
    assert sorted(other._cycle) == [0, 1, 2, 3]
    first_i = identity.reset()
    first_o = other.reset()
    assert torch.equal(first_i, identity._pattern(identity._cycle[0], 4))
    assert torch.equal(first_o, other._pattern(other._cycle[0], 4))


def test_receive_scores_the_next_pattern():
    env = SignalPredictionEnv(seed=0, input_size=8, period=4, length=8)
    env.reset()
    events = env.receive(env._pattern(1, 4))
    assert events
    assert events[0].data["mse"] == 0.0
    assert events[0].data["target_index"] == 1
