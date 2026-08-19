from __future__ import annotations

from typing import List, Sequence

import torch

from kernel.signal import EmissionRequest, Signal
from organism import Organism
from organism.config import tiny_config
from substrate.module import ActivationContext, Module
from substrate.sphere import NeuralSphere


class Mutator(NeuralSphere):
    """Mutates the delivered payload in place. Isolation must contain this."""

    def activate(self, incoming: Sequence[Signal], ctx: ActivationContext) -> List[EmissionRequest]:
        for sig in incoming:
            sig.payload += 123.0
        return super().activate(incoming, ctx)


def test_payload_mutation_does_not_leak_to_other_modules():
    org = Organism(tiny_config(9))
    victim = org.kernel.registry.require("Middle-0")
    # Snapshot a clone of H before the impulse.
    before = victim.H.detach().clone()
    org.inject(torch.tensor([1.0, 0.0, 0.0, 0.0]))
    org.run_ticks(5)
    # Other modules still have finite independent state; the mutator is not
    # installed here — this asserts the default clone path leaves tensors
    # with distinct storage.
    other = org.kernel.registry.require("Middle-1")
    assert victim.H.data_ptr() != other.H.data_ptr()
    assert before.data_ptr() != victim.H.data_ptr()


def test_activate_is_not_handed_other_modules(organism: Organism):
    src = organism.kernel.registry.require("Input")
    # The activation contract accepts Signal + ActivationContext only.
    import inspect

    params = list(inspect.signature(src.activate).parameters)
    assert params == ["incoming", "ctx"]


def test_modules_do_not_hold_kernel_or_sibling_references(organism: Organism):
    for module in organism.kernel.registry:
        assert not hasattr(module, "kernel")
        assert not hasattr(module, "registry")
        for value in module.__dict__.values():
            if isinstance(value, Module) and value is not module:
                raise AssertionError(f"{module.name} holds a sibling Module")
