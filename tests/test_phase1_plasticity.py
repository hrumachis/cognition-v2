from __future__ import annotations

import torch

from organism import Organism
from organism.config import FeatureFlags, tiny_config
from substrate.plasticity import PlasticityConfig


def test_weights_unchanged_when_plasticity_off(organism, impulse):
    sphere = organism.kernel.registry.require("Middle-0")
    before = sphere.W_h.detach().clone()
    organism.inject(impulse)
    organism.run_ticks(8)
    assert torch.equal(sphere.W_h, before)


def test_weights_change_when_plasticity_on():
    flags = FeatureFlags(plasticity=True)
    cfg = tiny_config(
        8,
        flags=flags,
        plasticity=PlasticityConfig(enabled=True, lr_hebb=1e-3, lr_pred=1e-3),
    )
    org = Organism(cfg)
    sphere = org.kernel.registry.require("Middle-0")
    before = sphere.W_h.detach().clone()
    for i in range(12):
        org.inject(torch.tensor([1.0 if i % 4 == 0 else 0.0, 0.5, 0.0, -0.25]))
        org.run_ticks(3)
    assert not torch.equal(sphere.W_h, before)
    assert torch.isfinite(sphere.W_h).all()


def test_kernel_still_has_no_reward_under_plasticity():
    flags = FeatureFlags(plasticity=True)
    org = Organism(tiny_config(1, flags=flags, plasticity=PlasticityConfig(enabled=True)))
    assert not hasattr(org.kernel, "reward")
    assert not hasattr(org.kernel, "utility")
    assert not hasattr(org.kernel, "goal")
    org.inject(torch.ones(4))
    org.run_ticks(4)
    assert not hasattr(org.kernel, "reward")
