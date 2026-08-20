"""Cued two-mode env: current symbol is not enough to know the next."""

from __future__ import annotations

import torch

from environments.cued_mode import CuedModeEnv


def test_same_symbol_zero_has_mode_dependent_next():
    env = CuedModeEnv(seed=0, input_size=10, length=40, hold=16, period=4)
    env.reset()
    # t=4: still mode A, symbol 0, no cue (4 % 16 != 0)
    for _ in range(4):
        env.observe()
    assert env._last_symbol == 0
    assert env._last_mode == "A"
    assert env._last_cued is False
    assert env._symbol_at(env.t) == 1  # next is 1 in A
    # t=20: mode B, symbol 0, no cue
    env = CuedModeEnv(seed=0, input_size=10, length=40, hold=16, period=4)
    env.reset()
    for _ in range(20):
        env.observe()
    assert env._last_symbol == 0
    assert env._last_mode == "B"
    assert env._last_cued is False
    assert env._symbol_at(env.t) == 3  # next is 3 in B


def test_cue_only_on_hold_boundary():
    env = CuedModeEnv(seed=0, input_size=10, length=40, hold=16, period=4)
    obs0 = env.reset()
    assert float(obs0[-2]) == 1.0
    assert float(obs0[-1]) == 0.0
    obs1 = env.observe()
    assert float(obs1[-2]) == 0.0
    assert float(obs1[-1]) == 0.0
    env = CuedModeEnv(seed=0, input_size=10, length=40, hold=16, period=4)
    env.reset()
    for _ in range(15):
        env.observe()
    obs16 = env.observe()  # t=16, mode B, cue B
    assert env._last_mode == "B"
    assert env._last_cued is True
    assert float(obs16[-1]) == 1.0
    assert float(obs16[-2]) == 0.0


def test_receive_scores_next_symbol_not_cue():
    env = CuedModeEnv(seed=0, input_size=10, length=8, hold=16, period=4)
    env.reset()  # saw 0, next is 1
    target = env._symbol_vec(1)
    events = env.receive(target)
    assert events
    assert events[0].data["mse"] == 0.0
    assert events[0].data["next_symbol"] == 1


def test_cued_mode_dump_load_roundtrip():
    env = CuedModeEnv(seed=1, input_size=10, length=40, hold=16, period=4)
    env.reset()
    for _ in range(6):
        env.observe()
    blob = env.dump_state()
    other = CuedModeEnv(seed=1, input_size=10, length=40, hold=16, period=4)
    other.load_state(blob)
    assert other.t == env.t
    assert other._last_symbol == env._last_symbol
    assert other._last_mode == env._last_mode
    assert torch.equal(other._last_obs, env._last_obs)
