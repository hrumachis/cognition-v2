from __future__ import annotations

import pytest
import torch

from kernel.errors import PermissionDenied
from kernel.sockets import (
    ENV_INPUT,
    ENV_OUTPUT,
    ENV_STATE,
    KERNEL_TELEMETRY,
    KERNEL_WORKBENCH_RESULT,
    Access,
)
from organism import Organism
from organism.config import tiny_config


def test_input_is_subscribe_only(organism: Organism):
    inp = organism.input_module
    assert organism.kernel.sockets.can_receive_external(inp.id, ENV_INPUT)
    assert not organism.kernel.sockets.can_emit_external(inp.id, ENV_INPUT)
    assert not organism.kernel.sockets.can_emit_external(inp.id, ENV_OUTPUT)


def test_output_is_emit_only(organism: Organism):
    out = organism.output_module
    assert organism.kernel.sockets.can_emit_external(out.id, ENV_OUTPUT)
    assert not organism.kernel.sockets.can_receive_external(out.id, ENV_OUTPUT)
    assert not organism.kernel.sockets.can_receive_external(out.id, ENV_INPUT)
    assert organism.kernel.sockets.can_receive_external(out.id, KERNEL_WORKBENCH_RESULT)
    assert organism.kernel.sockets.can_receive_external(out.id, ENV_STATE)
    assert not organism.kernel.sockets.can_emit_external(out.id, KERNEL_WORKBENCH_RESULT)
    assert not organism.kernel.sockets.can_emit_external(out.id, ENV_STATE)


def test_cannot_grant_emit_on_workbench_result(organism: Organism):
    out = organism.output_module
    with pytest.raises(PermissionDenied):
        organism.kernel.sockets.grant(out.id, KERNEL_WORKBENCH_RESULT, Access.EMIT)


def test_telemetry_is_subscribe_only(organism: Organism):
    meta = organism.kernel.registry.require("Meta-0")
    assert organism.kernel.sockets.can_receive_external(meta.id, KERNEL_TELEMETRY)
    assert not organism.kernel.sockets.can_emit_external(meta.id, KERNEL_TELEMETRY)


def test_cannot_grant_emit_on_a_read_socket(organism: Organism):
    inp = organism.input_module
    with pytest.raises(PermissionDenied):
        organism.kernel.sockets.grant(inp.id, ENV_INPUT, Access.EMIT)


def test_inject_external_requires_subscription(organism: Organism):
    core = organism.kernel.registry.require("Core-0")
    with pytest.raises(PermissionDenied):
        organism.kernel.inject_external(ENV_INPUT, torch.ones(4), destination=core.id)
