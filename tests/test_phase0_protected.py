from __future__ import annotations

import pytest

from kernel.errors import ProtectedViolation
from organism import Organism
from organism.config import tiny_config
from substrate.binary_vm import Instruction, Opcode


def test_cores_are_protected(organism: Organism):
    for name in ("Core-0", "Core-1", "Core-2"):
        core = organism.kernel.registry.require(name)
        assert core.protected
        assert core.origin.value == "protected_seed"


def test_cannot_retire_a_core(organism: Organism):
    core = organism.kernel.registry.require("Core-0")
    with pytest.raises(ProtectedViolation):
        organism.kernel.retire(core.id)
    assert core.id in organism.kernel.registry


def test_cannot_resize_a_core(organism: Organism):
    core = organism.kernel.registry.require("Core-1")
    with pytest.raises(ProtectedViolation):
        organism.kernel.resize_module(core, 8)
    assert core.n_points == 4


def test_cannot_add_a_new_edge_onto_a_core(organism: Organism):
    core = organism.kernel.registry.require("Core-0")
    middle = organism.kernel.registry.require("Middle-0")
    # Middle-0 may already be gateway-connected to a core; pick Output instead.
    output = organism.kernel.registry.require("Output")
    with pytest.raises(ProtectedViolation):
        organism.kernel.connect(output, core, weight=0.1, initial=False)


def test_cannot_disconnect_a_frozen_gateway(organism: Organism):
    frozen = [c for c in organism.kernel.connections if c.frozen]
    assert frozen, "seed must install frozen gateways"
    edge = frozen[0]
    with pytest.raises(ProtectedViolation):
        organism.kernel.disconnect(edge.source_id, edge.dest_id)


def test_workbench_retire_core_is_denied_even_with_flags_on():
    from organism.config import FeatureFlags

    flags = FeatureFlags(workbench_retire=True)
    org = Organism(tiny_config(0, flags=flags))
    core = org.kernel.registry.require("Core-2")
    result = org.kernel.submit_workbench(Instruction(Opcode.RETIRE, (core.id,)))
    assert result.ok is False
    assert core.id in org.kernel.registry
