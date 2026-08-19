"""Immutable Module Workbench.

The organism submits programs. It cannot modify this implementation.
Every structural change is permission-checked, feature-flagged, and traced.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from kernel.errors import FeatureDisabled, PermissionDenied, ProtectedViolation
from kernel.permissions import Field, Origin, WorkbenchOp
from substrate.binary_vm import (
    FIELD_CORE,
    FIELD_MIDDLE,
    STRUCTURAL_OPS,
    TYPE_PROGRAM,
    TYPE_SPHERE,
    Instruction,
    Opcode,
    MAX_BLOB_BYTES,
    MAX_INSTRUCTIONS,
    decode_program,
    decode_weight,
    encode_program,
)
from substrate.connections import clip_weight, harmonic_ratio

if TYPE_CHECKING:
    from kernel.kernel import Kernel
    from substrate.module import Module


@dataclass
class WorkbenchResult:
    op: str
    ok: bool
    detail: str
    created_id: Optional[int] = None
    data: Dict[str, Any] = field(default_factory=dict)


class Workbench:
    def __init__(self, kernel: Kernel) -> None:
        self._kernel = kernel

    def execute_blob(self, blob: bytes, requester_id: Optional[int] = None) -> List[WorkbenchResult]:
        k = self._kernel

        def _reject(detail: str) -> List[WorkbenchResult]:
            k.traces.record(
                k.clock,
                "workbench",
                op="DECODE",
                ok=False,
                requester=requester_id,
                detail=detail,
            )
            return [WorkbenchResult("DECODE", False, detail)]

        if len(blob) > MAX_BLOB_BYTES:
            return _reject(f"blob length {len(blob)} exceeds MAX_BLOB_BYTES {MAX_BLOB_BYTES}")
        try:
            instructions = decode_program(blob, strict=False)
        except Exception as exc:  # noqa: BLE001
            return _reject(f"malformed program: {exc}")
        if not instructions:
            return _reject("empty or malformed program")
        if len(instructions) > MAX_INSTRUCTIONS:
            return _reject(f"instruction limit exceeded ({MAX_INSTRUCTIONS})")
        return [self.execute(inst, requester_id=requester_id) for inst in instructions]

    def execute(self, inst: Instruction, requester_id: Optional[int] = None) -> WorkbenchResult:
        k = self._kernel
        requester = k.registry.get(requester_id) if requester_id else None
        k.permissions.check_workbench_requester(requester)
        if inst.opcode not in STRUCTURAL_OPS:
            return WorkbenchResult(inst.opcode.name, False, "not a structural opcode")
        op = WorkbenchOp[inst.opcode.name]
        try:
            k.permissions.check_feature(op, k.flags)
            result = self._dispatch(op, inst.args, requester)
            k.resources.mark_structural()
            k.traces.record(
                k.clock,
                "workbench",
                op=op.value,
                ok=True,
                requester=requester_id,
                detail=result.detail,
                created_id=result.created_id,
            )
            return result
        except (PermissionDenied, ProtectedViolation, FeatureDisabled) as exc:
            k.traces.record(
                k.clock,
                "workbench",
                op=op.value,
                ok=False,
                requester=requester_id,
                detail=str(exc),
            )
            return WorkbenchResult(op.value, False, str(exc))
        except Exception as exc:  # noqa: BLE001 — workbench never crashes the kernel
            k.traces.record(
                k.clock,
                "workbench",
                op=op.value,
                ok=False,
                requester=requester_id,
                detail=str(exc),
            )
            return WorkbenchResult(op.value, False, str(exc))

    def _dispatch(
        self, op: WorkbenchOp, args: tuple[int, ...], requester: Optional[Module]
    ) -> WorkbenchResult:
        del requester
        handlers = {
            WorkbenchOp.CREATE: self._create,
            WorkbenchOp.CONNECT: self._connect,
            WorkbenchOp.DISCONNECT: self._disconnect,
            WorkbenchOp.CLONE: self._clone,
            WorkbenchOp.RESIZE: self._resize,
            WorkbenchOp.COMPOSE: self._compose,
            WorkbenchOp.RETIRE: self._retire,
            WorkbenchOp.FREEZE: self._freeze,
            WorkbenchOp.UNFREEZE: self._unfreeze,
            WorkbenchOp.INSPECT: self._inspect,
        }
        return handlers[op](args)

    def _create(self, args: tuple[int, ...]) -> WorkbenchResult:
        type_code, n_points, field_code = int(args[0]), int(args[1]), int(args[2])
        if field_code == FIELD_CORE:
            field = Field.CORE
        elif field_code == FIELD_MIDDLE:
            field = Field.MIDDLE
        else:
            field = Field.OUTER
        if type_code == TYPE_PROGRAM:
            field = Field.PROGRAM
        self._kernel.permissions.check_create(field, Origin.SELF_CREATED)
        if field is Field.MIDDLE:
            n_middle = len(self._kernel.registry.by_field(Field.MIDDLE))
            if n_middle >= self._kernel.config.max_middle:
                raise PermissionDenied(
                    f"middle field is at its resource limit ({self._kernel.config.max_middle})"
                )
        self._kernel._check_n_points(n_points)
        module = self._kernel.spawn_module(
            kind="program" if type_code == TYPE_PROGRAM else "sphere",
            n_points=n_points,
            field=field,
            origin=Origin.SELF_CREATED,
            protected=False,
            name=None,
        )
        return WorkbenchResult("CREATE", True, f"created {module.name}", created_id=module.id)

    def _connect(self, args: tuple[int, ...]) -> WorkbenchResult:
        src_id, dst_id, weight_q = int(args[0]), int(args[1]), int(args[2])
        src = self._kernel.registry.get(src_id)
        dst = self._kernel.registry.get(dst_id)
        self._kernel.permissions.check_connect(src, dst, initial=False)
        weight = decode_weight(weight_q) if abs(weight_q) > 1 else clip_weight(float(weight_q))
        conn = self._kernel.connect(src, dst, weight=weight, frozen=False, initial=False)
        return WorkbenchResult(
            "CONNECT",
            True,
            f"{src.name}->{dst.name} w={conn.weight:.3f} r={conn.fan_ratio}",
            data={"connection_id": conn.id},
        )

    def _disconnect(self, args: tuple[int, ...]) -> WorkbenchResult:
        src_id, dst_id = int(args[0]), int(args[1])
        src = self._kernel.registry.get(src_id)
        dst = self._kernel.registry.get(dst_id)
        removed = self._kernel.disconnect(src.id, dst.id)
        return WorkbenchResult(
            "DISCONNECT", True, f"removed {removed} edge(s) {src.name}->{dst.name}"
        )

    def _clone(self, args: tuple[int, ...]) -> WorkbenchResult:
        src = self._kernel.registry.get(int(args[0]))
        self._kernel.permissions.check_clone(src)
        clone = self._kernel.clone_module(src)
        return WorkbenchResult("CLONE", True, f"cloned {src.name} -> {clone.name}", created_id=clone.id)

    def _resize(self, args: tuple[int, ...]) -> WorkbenchResult:
        module = self._kernel.registry.get(int(args[0]))
        new_n = int(args[1])
        self._kernel._check_n_points(new_n)
        self._kernel.permissions.check_resize(module)
        self._kernel.resize_module(module, new_n)
        return WorkbenchResult("RESIZE", True, f"{module.name} now n={new_n}")

    def _compose(self, args: tuple[int, ...]) -> WorkbenchResult:
        members = [self._kernel.registry.get(int(a)) for a in args]
        if len(members) < 2:
            raise PermissionDenied("COMPOSE requires at least two members")
        self._kernel.permissions.check_compose(members)
        n_points = members[0].n_points
        # Pipeline: incoming activation copies into memory, then EMIT to the
        # first member. Remaining members are chained when Topology A allows.
        program = encode_program(
            [
                Instruction(Opcode.EMIT, (0, 0, n_points)),
                Instruction(Opcode.HALT, ()),
            ]
        )
        wrapper = self._kernel.spawn_module(
            kind="program",
            n_points=n_points,
            field=Field.PROGRAM,
            origin=Origin.SELF_CREATED,
            name=f"Compose-{'-'.join(m.name for m in members)}",
            program=program,
        )
        self._kernel.connect(wrapper, members[0], weight=0.5, frozen=False, initial=False)
        for a, b in zip(members, members[1:]):
            try:
                harmonic_ratio(a.n_points, b.n_points)
            except Exception:
                continue
            try:
                self._kernel.connect(a, b, weight=0.5, frozen=False, initial=False)
            except (PermissionDenied, ProtectedViolation):
                continue
        return WorkbenchResult(
            "COMPOSE",
            True,
            f"composed {[m.name for m in members]}",
            created_id=wrapper.id,
        )

    def _retire(self, args: tuple[int, ...]) -> WorkbenchResult:
        module = self._kernel.registry.get(int(args[0]))
        self._kernel.permissions.check_retire(module)
        name = module.name
        self._kernel.retire(module.id)
        return WorkbenchResult("RETIRE", True, f"retired {name}")

    def _freeze(self, args: tuple[int, ...]) -> WorkbenchResult:
        module = self._kernel.registry.get(int(args[0]))
        if module.protected:
            raise ProtectedViolation("protected modules already have immutable topology")
        module.frozen = True
        return WorkbenchResult("FREEZE", True, f"froze {module.name}")

    def _unfreeze(self, args: tuple[int, ...]) -> WorkbenchResult:
        module = self._kernel.registry.get(int(args[0]))
        module.frozen = False
        return WorkbenchResult("UNFREEZE", True, f"unfroze {module.name}")

    def _inspect(self, args: tuple[int, ...]) -> WorkbenchResult:
        module = self._kernel.registry.get(int(args[0]))
        data = {
            "id": module.id,
            "name": module.name,
            "kind": module.kind,
            "n_points": module.n_points,
            "field": module.field.value,
            "origin": module.origin.value,
            "protected": module.protected,
            "frozen": module.frozen,
            "activity": module.activity(),
            "parameters": module.parameter_count(),
        }
        return WorkbenchResult("INSPECT", True, f"inspected {module.name}", data=data)
