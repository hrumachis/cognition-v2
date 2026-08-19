"""Internal and external sockets.

Internal sockets carry module↔module signals.
External sockets are kernel-controlled capabilities. Subscribe (read) and
emit (write) are independent permissions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, FrozenSet, Optional, Set, Tuple

from kernel.errors import PermissionDenied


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


class Access(str, Enum):
    SUBSCRIBE = "subscribe"
    EMIT = "emit"


# Kernel-owned external socket names.
ENV_INPUT = "env.input"
ENV_OUTPUT = "env.output"
ENV_STATE = "env.state"
KERNEL_TELEMETRY = "kernel.telemetry"
KERNEL_RESOURCES = "kernel.resources"
KERNEL_TIMING = "kernel.timing"
KERNEL_WORKBENCH = "kernel.workbench"
KERNEL_WORKBENCH_RESULT = "kernel.workbench.result"

EXTERNAL_SOCKETS = frozenset(
    {
        ENV_INPUT,
        ENV_OUTPUT,
        ENV_STATE,
        KERNEL_TELEMETRY,
        KERNEL_RESOURCES,
        KERNEL_TIMING,
        KERNEL_WORKBENCH,
        KERNEL_WORKBENCH_RESULT,
    }
)

# Physics of each external socket: which accesses exist at all.
SOCKET_ACCESS: Dict[str, FrozenSet[Access]] = {
    ENV_INPUT: frozenset({Access.SUBSCRIBE}),
    ENV_OUTPUT: frozenset({Access.EMIT}),
    ENV_STATE: frozenset({Access.SUBSCRIBE}),
    KERNEL_TELEMETRY: frozenset({Access.SUBSCRIBE}),
    KERNEL_RESOURCES: frozenset({Access.SUBSCRIBE}),
    KERNEL_TIMING: frozenset({Access.SUBSCRIBE}),
    KERNEL_WORKBENCH: frozenset({Access.EMIT}),
    KERNEL_WORKBENCH_RESULT: frozenset({Access.SUBSCRIBE}),
}


@dataclass(frozen=True)
class Socket:
    name: str
    kind: SocketKind
    direction: SocketDirection
    dim: int
    owner_module: Optional[int]


@dataclass
class SocketSpace:
    """Registry of sockets and directional external capabilities."""

    sockets: Dict[Tuple[int, str], Socket] = field(default_factory=dict)
    emit_caps: Dict[int, Set[str]] = field(default_factory=dict)
    subscribers: Dict[str, Set[int]] = field(default_factory=dict)

    def register(self, socket: Socket) -> None:
        if socket.owner_module is None:
            raise ValueError("module sockets must have an owner")
        self.sockets[(socket.owner_module, socket.name)] = socket

    def grant(
        self,
        module_id: int,
        external_name: str,
        access: Optional[Access] = None,
    ) -> None:
        if external_name not in EXTERNAL_SOCKETS:
            raise ValueError(f"unknown external socket {external_name!r}")
        legal = SOCKET_ACCESS[external_name]
        wanted = legal if access is None else frozenset({access})
        illegal = wanted - legal
        if illegal:
            raise PermissionDenied(
                f"{external_name} does not permit {sorted(a.value for a in illegal)}"
            )
        if Access.EMIT in wanted:
            self.emit_caps.setdefault(module_id, set()).add(external_name)
        if Access.SUBSCRIBE in wanted:
            self.subscribers.setdefault(external_name, set()).add(module_id)

    def revoke(self, module_id: int, external_name: str) -> None:
        caps = self.emit_caps.get(module_id)
        if caps:
            caps.discard(external_name)
        subs = self.subscribers.get(external_name)
        if subs:
            subs.discard(module_id)

    def drop_module(self, module_id: int) -> None:
        self.emit_caps.pop(module_id, None)
        for subs in self.subscribers.values():
            subs.discard(module_id)
        stale = [key for key in self.sockets if key[0] == module_id]
        for key in stale:
            del self.sockets[key]

    def can_emit_external(self, module_id: int, external_name: str) -> bool:
        return external_name in self.emit_caps.get(module_id, set())

    def can_receive_external(self, module_id: int, external_name: str) -> bool:
        return module_id in self.subscribers.get(external_name, set())

    def has_socket(self, module_id: int, name: str) -> bool:
        return (module_id, name) in self.sockets

    def granted_names(self, module_id: int) -> Set[str]:
        names = set(self.emit_caps.get(module_id, set()))
        for socket_name, subs in self.subscribers.items():
            if module_id in subs:
                names.add(socket_name)
        return names
