"""Permission physics. The organism cannot modify this module.

Protected cores: no delete, no resize, no direct new connection, no
topology replacement. Internal weights remain learnable.

Workbench: immutable (enforced by never exposing its implementation as a
module the organism can address).

Self-created modules: CRUD allowed, except they cannot attach directly
to protected cores.

Outer/middle bootstrap modules: controlled mutation allowed.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Optional

from kernel.errors import FeatureDisabled, PermissionDenied, ProtectedViolation
from kernel.sockets import Access, EXTERNAL_SOCKETS, KERNEL_WORKBENCH, SOCKET_ACCESS

if TYPE_CHECKING:
    from substrate.module import Module


class Field(str, Enum):
    CORE = "core"
    MIDDLE = "middle"
    OUTER = "outer"
    PROGRAM = "program"


class Origin(str, Enum):
    PROTECTED_SEED = "protected_seed"
    BOOTSTRAP = "bootstrap"
    SELF_CREATED = "self_created"


class WorkbenchOp(str, Enum):
    CREATE = "CREATE"
    CONNECT = "CONNECT"
    DISCONNECT = "DISCONNECT"
    CLONE = "CLONE"
    RESIZE = "RESIZE"
    COMPOSE = "COMPOSE"
    RETIRE = "RETIRE"
    FREEZE = "FREEZE"
    UNFREEZE = "UNFREEZE"
    INSPECT = "INSPECT"


# Feature-flag names that gate each structural op. INSPECT is always on.
OP_FEATURE = {
    WorkbenchOp.CREATE: "workbench_create",
    WorkbenchOp.CONNECT: "workbench_connect",
    WorkbenchOp.DISCONNECT: "workbench_connect",
    WorkbenchOp.CLONE: "workbench_clone",
    WorkbenchOp.RESIZE: "workbench_resize",
    WorkbenchOp.COMPOSE: "workbench_compose",
    WorkbenchOp.RETIRE: "workbench_retire",
    WorkbenchOp.FREEZE: "workbench_connect",
    WorkbenchOp.UNFREEZE: "workbench_connect",
    WorkbenchOp.INSPECT: None,
}


class PermissionGuard:
    def check_feature(self, op: WorkbenchOp, flags: object) -> None:
        key = OP_FEATURE[op]
        if key is None:
            return
        if not bool(getattr(flags, key, False)):
            raise FeatureDisabled(
                f"{op.value} is implemented but disabled for this experimental phase"
            )

    def check_create(self, field: Field, origin: Origin) -> None:
        if field is Field.CORE:
            raise ProtectedViolation("cannot create a module in the protected core field")
        if origin is Origin.PROTECTED_SEED:
            raise ProtectedViolation("cannot mint protected-seed origin at runtime")

    def check_retire(self, module: Module) -> None:
        if module.protected or module.origin is Origin.PROTECTED_SEED:
            raise ProtectedViolation(f"cannot retire protected module {module.name}")
        if module.anchor:
            raise PermissionDenied(f"cannot retire bootstrap anchor {module.name}")

    def check_resize(self, module: Module) -> None:
        if module.protected or module.origin is Origin.PROTECTED_SEED:
            raise ProtectedViolation(f"cannot resize protected module {module.name}")

    def check_connect(
        self,
        source: Module,
        dest: Module,
        *,
        initial: bool = False,
    ) -> None:
        if initial:
            return
        if source.protected or dest.protected:
            raise ProtectedViolation(
                "self-created and later connections cannot attach directly to protected cores"
            )
        if source.origin is Origin.PROTECTED_SEED or dest.origin is Origin.PROTECTED_SEED:
            raise ProtectedViolation(
                "cannot add a new connection incident to a protected-seed module"
            )

    def check_disconnect(self, source: Module, dest: Module, frozen: bool) -> None:
        if frozen:
            raise ProtectedViolation(
                f"cannot disconnect frozen gateway {source.name}->{dest.name}"
            )
        if source.protected or dest.protected:
            raise ProtectedViolation("cannot remove a connection incident to a protected core")

    def check_clone(self, source: Module) -> None:
        # Cloning a core is allowed as a *new* non-protected copy; the clone
        # does not inherit protection. Nothing to reject here.
        del source

    def check_compose(self, members: list[Module]) -> None:
        if any(m.protected or m.origin is Origin.PROTECTED_SEED for m in members):
            raise ProtectedViolation("cannot compose protected-seed modules into a new wrapper")

    def check_external_emit(self, module: Module, dest_name: str) -> None:
        if dest_name not in EXTERNAL_SOCKETS:
            return
        if Access.EMIT not in SOCKET_ACCESS.get(dest_name, frozenset()):
            raise PermissionDenied(f"{dest_name} is subscribe-only")
        if dest_name not in module.capabilities:
            raise PermissionDenied(
                f"{module.name} is not permitted to emit to {dest_name}"
            )

    def check_workbench_requester(self, module: Optional[Module]) -> None:
        if module is None:
            # Kernel-side test harness and experiment runner may invoke the
            # workbench directly; that is not an organism capability.
            return
        if KERNEL_WORKBENCH not in module.capabilities:
            raise PermissionDenied(f"{module.name} cannot submit Workbench programs")
