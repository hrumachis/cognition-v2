from __future__ import annotations

from pathlib import Path

import torch

from organism import Organism
from organism.config import tiny_config


def test_checkpoint_roundtrip_restores_state_and_continues(tmp_path: Path):
    cfg = tiny_config(21)
    a = Organism(cfg)
    impulse = torch.tensor([0.5, -0.25, 0.0, 1.0])
    a.inject(impulse)
    a.run_ticks(6)
    ckpt = tmp_path / "org.pt"
    a.checkpoint(ckpt)
    h_after_6 = {m.name: m.H.detach().clone() for m in a.kernel.registry}

    b = Organism(tiny_config(21))
    b.restore(ckpt)
    for name, tensor in h_after_6.items():
        restored = b.kernel.registry.require(name)
        assert torch.equal(restored.H, tensor), name
    assert b.kernel.clock == a.kernel.clock
    assert len(b.kernel.connections) == len(a.kernel.connections)

    # Continue both; they must stay aligned.
    more = torch.tensor([0.0, 1.0, 0.0, 0.0])
    a.inject(more)
    b.inject(more)
    a.run_ticks(5)
    b.run_ticks(5)
    for module in a.kernel.registry:
        other = b.kernel.registry.require(module.name)
        assert torch.equal(module.H, other.H), module.name


def test_continuous_twin_matches_checkpointed_twin(tmp_path: Path):
    impulse = torch.tensor([1.0, 0.0, 0.0, 0.0])
    live = Organism(tiny_config(5))
    live.inject(impulse)
    live.run_ticks(4)
    ckpt = tmp_path / "mid.pt"
    live.checkpoint(ckpt)
    live.inject(impulse)
    live.run_ticks(4)

    restored = Organism(tiny_config(5))
    restored.restore(ckpt)
    restored.inject(impulse)
    restored.run_ticks(4)
    for module in live.kernel.registry:
        other = restored.kernel.registry.require(module.name)
        assert torch.equal(module.H, other.H), module.name
