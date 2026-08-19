from __future__ import annotations

import torch

from organism import Organism
from organism.config import tiny_config


def test_recurrent_state_stays_finite_under_noise():
    org = Organism(tiny_config(3))
    g = torch.Generator().manual_seed(3)
    for _ in range(200):
        vec = torch.randn(4, generator=g)
        org.inject(vec)
        org.run_ticks(2)
    for module in org.kernel.registry:
        assert torch.isfinite(module.H).all()
        assert module.H.abs().max().item() <= 1.0 + 1e-5


def test_sphere_leak_decays_toward_zero_on_zero_input():
    from kernel.permissions import Field, Origin
    from substrate.sphere import NeuralSphere

    gen = torch.Generator().manual_seed(0)
    sphere = NeuralSphere(
        1,
        "s",
        8,
        field=Field.OUTER,
        origin=Origin.BOOTSTRAP,
        device=torch.device("cpu"),
        dtype=torch.float32,
        generator=gen,
        leak=0.5,
    )
    sphere.H = torch.ones(8)
    for _ in range(30):
        sphere.H = sphere.dynamics(torch.zeros(8))
    assert torch.isfinite(sphere.H).all()
    assert sphere.H.abs().mean().item() < 0.5


def test_sphere_has_no_faculty_name():
    org = Organism(tiny_config(0))
    names = {m.name.lower() for m in org.kernel.registry}
    for forbidden in ("logic", "emotion", "creativity", "memory", "self", "strategy"):
        assert forbidden not in names
        assert not any(forbidden in n for n in names)
