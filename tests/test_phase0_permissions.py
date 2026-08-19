from __future__ import annotations

from organism import Organism
from organism.config import FeatureFlags, tiny_config
from substrate.binary_vm import (
    FIELD_MIDDLE,
    TYPE_SPHERE,
    Instruction,
    Opcode,
    encode_weight,
)


def test_create_disabled_in_phase_0(organism: Organism):
    result = organism.kernel.submit_workbench(
        Instruction(Opcode.CREATE, (TYPE_SPHERE, 8, FIELD_MIDDLE))
    )
    assert result.ok is False
    assert "disabled" in result.detail.lower() or "feature" in result.detail.lower()


def test_create_in_core_field_is_always_illegal():
    flags = FeatureFlags(workbench_create=True)
    org = Organism(tiny_config(0, flags=flags))
    result = org.kernel.submit_workbench(Instruction(Opcode.CREATE, (TYPE_SPHERE, 8, 0)))
    assert result.ok is False
    assert "core" in result.detail.lower() or "protected" in result.detail.lower()


def test_create_middle_succeeds_when_flag_on():
    flags = FeatureFlags(workbench_create=True)
    org = Organism(tiny_config(0, flags=flags))
    before = len(org.kernel.registry)
    result = org.kernel.submit_workbench(
        Instruction(Opcode.CREATE, (TYPE_SPHERE, 8, FIELD_MIDDLE))
    )
    assert result.ok, result.detail
    assert result.created_id is not None
    assert len(org.kernel.registry) == before + 1
    created = org.kernel.registry.get(result.created_id)
    assert created.protected is False
    assert created.origin.value == "self_created"


def test_self_created_cannot_connect_to_core():
    flags = FeatureFlags(workbench_create=True, workbench_connect=True)
    org = Organism(tiny_config(0, flags=flags))
    created = org.kernel.submit_workbench(
        Instruction(Opcode.CREATE, (TYPE_SPHERE, 4, FIELD_MIDDLE))
    )
    core = org.kernel.registry.require("Core-0")
    result = org.kernel.submit_workbench(
        Instruction(Opcode.CONNECT, (created.created_id, core.id, encode_weight(0.2)))
    )
    assert result.ok is False


def test_self_created_can_connect_to_another_self_created():
    flags = FeatureFlags(workbench_create=True, workbench_connect=True)
    org = Organism(tiny_config(0, flags=flags))
    a = org.kernel.submit_workbench(Instruction(Opcode.CREATE, (TYPE_SPHERE, 8, FIELD_MIDDLE)))
    b = org.kernel.submit_workbench(Instruction(Opcode.CREATE, (TYPE_SPHERE, 8, FIELD_MIDDLE)))
    result = org.kernel.submit_workbench(
        Instruction(Opcode.CONNECT, (a.created_id, b.created_id, encode_weight(0.3)))
    )
    assert result.ok, result.detail


def test_inspect_always_available(organism: Organism):
    core = organism.kernel.registry.require("Core-0")
    result = organism.kernel.submit_workbench(Instruction(Opcode.INSPECT, (core.id,)))
    assert result.ok
    assert result.data["protected"] is True


def test_middle_field_respects_max():
    flags = FeatureFlags(workbench_create=True)
    org = Organism(tiny_config(0, flags=flags, max_middle=4))
    # seed already has 4 middles
    result = org.kernel.submit_workbench(
        Instruction(Opcode.CREATE, (TYPE_SPHERE, 8, FIELD_MIDDLE))
    )
    assert result.ok is False
    assert "limit" in result.detail.lower() or "middle" in result.detail.lower()
