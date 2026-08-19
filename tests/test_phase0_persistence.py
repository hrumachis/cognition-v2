from __future__ import annotations

from pathlib import Path

import torch

from organism import Organism
from organism.config import tiny_config
from storage.hashing import complete_state_hash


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


def test_checkpoint_with_live_telemetry_matches_continuous(tmp_path: Path):
    """Checkpoint across an active telemetry period must restore latency ticks."""
    cfg = tiny_config(9, telemetry_period=2)
    live = Organism(cfg)
    impulse = torch.tensor([1.0, 0.0, 0.0, 0.0])
    live.inject(impulse)
    live.run_ticks(6)
    assert live.kernel.resources.last_input_tick >= 0
    assert live.kernel.traces.of_kind("activation")
    ckpt = tmp_path / "mid.pt"
    live.checkpoint(ckpt)

    restored = Organism(tiny_config(9, telemetry_period=2))
    restored.restore(ckpt)
    assert restored.kernel.resources.last_input_tick == live.kernel.resources.last_input_tick
    assert restored.kernel.resources.last_output_tick == live.kernel.resources.last_output_tick
    assert restored.kernel.resources.signal_count == live.kernel.resources.signal_count
    assert restored.kernel.snapshot_telemetry().as_dict() == live.kernel.snapshot_telemetry().as_dict()
    assert complete_state_hash(live.kernel) == complete_state_hash(restored.kernel)

    more = torch.tensor([0.0, 1.0, 0.0, 0.0])
    live.inject(more)
    restored.inject(more)
    live.run_ticks(8)
    restored.run_ticks(8)
    assert complete_state_hash(live.kernel) == complete_state_hash(restored.kernel)
    for module in live.kernel.registry:
        other = restored.kernel.registry.require(module.name)
        assert torch.equal(module.H, other.H), module.name
    assert live.kernel.snapshot_telemetry().as_dict() == restored.kernel.snapshot_telemetry().as_dict()


def _outputs_equal(left: list[torch.Tensor], right: list[torch.Tensor]) -> bool:
    if len(left) != len(right):
        return False
    return all(torch.equal(a, b) for a, b in zip(left, right))


def test_undrained_outputs_survive_checkpoint(tmp_path: Path):
    a = Organism(tiny_config(13))
    a.inject(torch.tensor([1.0, 0.0, 0.0, 0.0]))
    a.run_ticks(10)
    assert a.kernel._last_outputs, "output sphere should have emitted"
    owed = [tensor.detach().clone() for tensor in a.kernel._last_outputs]
    ckpt = tmp_path / "owed.pt"
    a.checkpoint(ckpt)

    b = Organism(tiny_config(13))
    b.restore(ckpt)
    assert complete_state_hash(a.kernel) == complete_state_hash(b.kernel)
    assert _outputs_equal(a.kernel.drain_outputs(), b.kernel.drain_outputs())
    assert _outputs_equal(a.kernel.drain_outputs(), [])
    assert len(owed) >= 1
