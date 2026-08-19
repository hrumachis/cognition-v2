from __future__ import annotations

import torch

from organism import Organism
from organism.config import tiny_config


def _rollout(seed: int):
    org = Organism(tiny_config(seed))
    g = torch.Generator().manual_seed(seed + 99)
    for _ in range(5):
        org.inject(torch.randn(4, generator=g))
        org.run_ticks(4)
    states = {m.name: m.H.detach().clone() for m in org.kernel.registry}
    return org.kernel.traces.fingerprint(), states, org.kernel.clock


def test_identical_seeds_replay_identical_traces():
    fp_a, st_a, clock_a = _rollout(11)
    fp_b, st_b, clock_b = _rollout(11)
    assert clock_a == clock_b
    assert fp_a == fp_b
    assert st_a.keys() == st_b.keys()
    for name in st_a:
        assert torch.equal(st_a[name], st_b[name]), name


def test_different_seeds_diverge():
    fp_a, _, _ = _rollout(11)
    fp_b, _, _ = _rollout(12)
    assert fp_a != fp_b
