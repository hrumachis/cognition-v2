"""Kernel persistence / checkpoints.

Saves and restores modules, connections, queue, clock, and weights.
Two identical seeds plus identical inputs must reproduce identical traces
after a save/load round-trip.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict

import torch

from kernel.permissions import Field, Origin
from kernel.signal import Signal
from storage.snapshots import read_snapshot, write_snapshot
from storage.state import ConnectionState, ModuleState, OrganismState, SignalState
from substrate.connections import Connection, TopologyKind

if TYPE_CHECKING:
    from kernel.kernel import Kernel


def dump_kernel(kernel: Kernel, path: Path) -> None:
    modules = []
    tensors: Dict[str, Any] = {}
    for module in kernel.registry:
        program_hex = None
        if hasattr(module, "program"):
            program_hex = bytes(module.program).hex()
        modules.append(
            ModuleState(
                id=module.id,
                name=module.name,
                kind=module.kind,
                n_points=module.n_points,
                field=module.field.value,
                origin=module.origin.value,
                protected=module.protected,
                anchor=module.anchor,
                frozen=module.frozen,
                capabilities=sorted(module.capabilities),
                sockets=sorted(module.sockets),
                program_hex=program_hex,
            )
        )
        packed = {}
        packed.update(module.parameters())
        packed.update(module.state_tensors())
        tensors[str(module.id)] = {k: v.detach().cpu() for k, v in packed.items()}

    connections = [
        ConnectionState(
            id=c.id,
            source_id=c.source_id,
            dest_id=c.dest_id,
            source_socket=c.source_socket,
            dest_socket=c.dest_socket,
            source_n=c.source_n,
            dest_n=c.dest_n,
            weight=c.weight,
            fan_ratio=c.fan_ratio,
            topology=c.topology.value,
            frozen=c.frozen,
        )
        for c in kernel.connections
    ]
    queue = []
    for sig in kernel.scheduler.snapshot_queue():
        queue.append(
            SignalState(
                id=sig.id,
                source_module=sig.source_module,
                source_socket=sig.source_socket,
                destination_module=sig.destination_module,
                destination_socket=sig.destination_socket,
                payload=sig.payload.detach().cpu().tolist(),
                timestamp=sig.timestamp,
                causal_parent=sig.causal_parent,
            )
        )
    state = OrganismState(
        version=1,
        clock=kernel.clock,
        signal_seq=kernel._signal_seq,
        next_module_id=kernel.registry._next_id,
        next_connection_id=kernel._next_connection_id,
        seed=kernel.config.seed,
        flags=kernel.flags.__dict__.copy(),
        modules=modules,
        connections=connections,
        queue=queue,
        resource_signal_count=kernel.resources.signal_count,
        resource_cpu=kernel.resources.cpu_seconds,
        resource_structural=kernel.resources.structural_ops,
    )
    write_snapshot(path, state, tensors)


def load_into_kernel(kernel: Kernel, path: Path) -> None:
    """Restore a checkpoint into an already-constructed kernel of the same seed.

    The organism builder is expected to have recreated the protected seed
    first; this function then overlays weights, extra modules, connections
    and the queue.
    """
    meta, tensors = read_snapshot(path)
    kernel.scheduler.restore(int(meta["clock"]), [])
    kernel._signal_seq = int(meta["signal_seq"])
    kernel.registry._next_id = int(meta["next_module_id"])
    kernel._next_connection_id = int(meta["next_connection_id"])
    kernel.resources.signal_count = int(meta.get("resource_signal_count", 0))
    kernel.resources.cpu_seconds = float(meta.get("resource_cpu", 0.0))
    kernel.resources.structural_ops = int(meta.get("resource_structural", 0))
    for key, value in (meta.get("flags") or {}).items():
        if hasattr(kernel.flags, key):
            setattr(kernel.flags, key, value)

    existing = {m.id for m in kernel.registry}
    for mstate in meta["modules"]:
        mid = int(mstate["id"])
        if mid not in existing:
            kernel.spawn_module(
                kind="program" if mstate["kind"] == "ProgramModule" else "sphere",
                n_points=int(mstate["n_points"]),
                field=Field(mstate["field"]),
                origin=Origin(mstate["origin"]),
                protected=bool(mstate["protected"]),
                anchor=bool(mstate["anchor"]),
                name=mstate["name"],
                module_id=mid,
                program=bytes.fromhex(mstate["program_hex"]) if mstate.get("program_hex") else b"",
            )
        module = kernel.registry.get(mid)
        module.frozen = bool(mstate["frozen"])
        module.capabilities = set(mstate.get("capabilities") or [])
        for cap in module.capabilities:
            kernel.sockets.grant(module.id, cap)
        packed = tensors.get(str(mid), {})
        module.load_tensors({k: v.to(device=kernel.device, dtype=kernel.dtype) for k, v in packed.items()})

    kernel.connections.clear()
    kernel._edges.clear()
    for cstate in meta["connections"]:
        conn = Connection(
            id=int(cstate["id"]),
            source_id=int(cstate["source_id"]),
            dest_id=int(cstate["dest_id"]),
            source_socket=cstate["source_socket"],
            dest_socket=cstate["dest_socket"],
            source_n=int(cstate["source_n"]),
            dest_n=int(cstate["dest_n"]),
            weight=float(cstate["weight"]),
            fan_ratio=int(cstate["fan_ratio"]),
            topology=TopologyKind(cstate["topology"]),
            frozen=bool(cstate["frozen"]),
        )
        kernel.connections.append(conn)
    kernel._rebuild_indices()

    restored = []
    for sstate in meta["queue"]:
        payload = torch.tensor(sstate["payload"], device=kernel.device, dtype=kernel.dtype)
        restored.append(
            Signal(
                id=int(sstate["id"]),
                source_module=int(sstate["source_module"]),
                source_socket=sstate["source_socket"],
                destination_module=int(sstate["destination_module"]),
                destination_socket=sstate["destination_socket"],
                payload=payload,
                timestamp=int(sstate["timestamp"]),
                causal_parent=sstate["causal_parent"],
            )
        )
    kernel.scheduler.restore(int(meta["clock"]), restored)
