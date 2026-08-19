"""Internal and external sockets.

Internal sockets carry module↔module signals.
External sockets are kernel-controlled capabilities (input, output, telemetry,
resources, timing, workbench). A module may *propose* an emission to an
external socket; the kernel decides whether that capability exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Set, Tuple


class SocketKind(str, Enum):
    INTERNAL = "internal"
    EXTERNAL_INPUT = "external_input"
    EXTERNAL_OUTPUT = "external_output"
    TELEMETRY = "telemetry"
    RESOURCE = "resource"
    TIMING = "timing"
    WORKBENCH = "workbench"


class SocketDirection(str, Enum):
    IN = "in"
    OUT = "out"
    INOUT = "inout"


# Kernel-owned external socket names.
ENV_INPUT = "env.input"
ENV_OUTPUT = "env.output"
ENV_STATE = "env.state"
KERNEL_TELEMETRY = "kernel.telemetry"
KERNEL_RESOURCES = "kernel.resources"
KERNEL_TIMING = "kernel.timing"
KERNEL_WORKBENCH = "kernel.workbench"

EXTERNAL_SOCKETS = frozenset(
    {
        ENV_INPUT,
        ENV_OUTPUT,
        ENV_STATE,
        KERNEL_TELEMETRY,
        KERNEL_RESOURCES,
        KERNEL_TIMING,
        KERNEL_WORKBENCH,
    }
)


@dataclass(frozen=True)
class Socket:
    name: str
    kind: SocketKind
    direction: SocketDirection
    dim: int
    owner_module: Optional[int]


@dataclass
class SocketSpace:
    """Registry of sockets and the capabilities each module holds."""

    sockets: Dict[Tuple[int, str], Socket] = field(default_factory=dict)
    # module_id -> set of external socket names it may use
    capabilities: Dict[int, Set[str]] = field(default_factory=dict)
    # external name -> modules allowed to receive kernel-originated signals
    subscribers: Dict[str, Set[int]] = field(default_factory=dict)

    def register(self, socket: Socket) -> None:
        if socket.owner_module is None:
            raise ValueError("module sockets must have an owner")
        self.sockets[(socket.owner_module, socket.name)] = socket

    def grant(self, module_id: int, external_name: str) -> None:
        if external_name not in EXTERNAL_SOCKETS:
            raise ValueError(f"unknown external socket {external_name!r}")
        self.capabilities.setdefault(module_id, set()).add(external_name)
        self.subscribers.setdefault(external_name, set()).add(module_id)

    def revoke(self, module_id: int, external_name: str) -> None:
        caps = self.capabilities.get(module_id)
        if caps:
            caps.discard(external_name)
        subs = self.subscribers.get(external_name)
        if subs:
            subs.discard(module_id)

    def drop_module(self, module_id: int) -> None:
        self.capabilities.pop(module_id, None)
        for name, subs in self.subscribers.items():
            subs.discard(module_id)
        stale = [key for key in self.sockets if key[0] == module_id]
        for key in stale:
            del self.sockets[key]

    def can_emit_external(self, module_id: int, external_name: str) -> bool:
        return external_name in self.capabilities.get(module_id, set())

    def can_receive_external(self, module_id: int, external_name: str) -> bool:
        return module_id in self.subscribers.get(external_name, set())

    def has_socket(self, module_id: int, name: str) -> bool:
        return (module_id, name) in self.sockets
