"""Kernel persistence / checkpoints.

Saves and restores modules, connections, queue, clock, and weights.
Two identical seeds plus identical inputs must reproduce identical traces
after a save/load round-trip.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict

import torch

from kernel.errors import SubstrateMismatch
from kernel.permissions import Field, Origin
from kernel.signal import Signal
from kernel.sockets import Access
from storage.hashing import substrate_config_hash, substrate_fingerprint
from substrate.sphere_geometry import SUBSTRATE_DENSE_V1
from storage.snapshots import read_snapshot, write_snapshot
from storage.state import ConnectionState, ModuleState, OrganismState, SignalState
from substrate.connections import Connection, TopologyKind

if TYPE_CHECKING:
    from kernel.kernel import Kernel


def _check_substrate(kernel: Kernel, meta: Dict[str, Any]) -> None:
    runtime = substrate_fingerprint(kernel.config)
    saved_hash = meta.get("substrate_config_hash")
    if saved_hash:
        runtime_hash = substrate_config_hash(kernel.config)
        if saved_hash != runtime_hash:
            raise SubstrateMismatch(
                f"checkpoint substrate_config_hash = {saved_hash}\n"
                f"runtime substrate_config_hash    = {runtime_hash}\n"
                f"checkpoint substrate = {meta.get('substrate_revision')}\n"
                f"runtime substrate    = {runtime}\n"
                "incompatible checkpoint"
            )
        return
    saved_rev = str(meta.get("substrate_revision") or SUBSTRATE_DENSE_V1)
    saved_geom = meta.get("sphere_geometry")
    saved_k = meta.get("sphere_neighbors")
    if saved_geom is None or saved_k is None:
        if saved_rev == SUBSTRATE_DENSE_V1:
            raise SubstrateMismatch(
                f"checkpoint substrate = {saved_rev}\n"
                f"runtime substrate    = {runtime['substrate_revision']}\n"
                "incompatible checkpoint"
            )
        saved_geom = "fibonacci-v1"
        saved_k = 8
    saved = {
        "substrate_revision": saved_rev,
        "sphere_geometry": str(saved_geom),
        "sphere_neighbors": int(saved_k),
    }
    if saved != runtime:
        raise SubstrateMismatch(
            f"checkpoint substrate = {saved}\n"
            f"runtime substrate    = {runtime}\n"
            "incompatible checkpoint"
        )


def dump_kernel(kernel: Kernel, path: Path) -> None:
    modules = []
    tensors: Dict[str, Any] = {}
    for module in kernel.registry:
        program_hex = None
        if hasattr(module, "program"):
            program_hex = bytes(module.program).hex()
        emit = sorted(kernel.sockets.emit_caps.get(module.id, set()))
        subscribe = sorted(
            name
            for name, subs in kernel.sockets.subscribers.items()
            if module.id in subs
        )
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
                emit_sockets=emit,
                subscribe_sockets=subscribe,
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
            weights=c.weights.detach().cpu().tolist(),
            fan_ratio=c.fan_ratio,
            topology=c.topology.value,
            frozen=c.frozen,
            weights_learnable=c.weights_learnable,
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
                causal_activation_id=sig.causal_activation_id,
            )
        )
    state = OrganismState(
        version=3,
        clock=kernel.clock,
        signal_seq=kernel._signal_seq,
        activation_seq=kernel._activation_seq,
        next_module_id=kernel.registry._next_id,
        next_connection_id=kernel._next_connection_id,
        seed=kernel.config.seed,
        flags=kernel.flags.__dict__.copy(),
        modules=modules,
        connections=connections,
        queue=queue,
        resource_signal_count=kernel.resources.signal_count,
        resource_dropped=kernel.resources.dropped_signals,
        resource_structural=kernel.resources.structural_ops,
        resource_last_input_tick=kernel.resources.last_input_tick,
        resource_last_output_tick=kernel.resources.last_output_tick,
        pending_outputs=[
            tensor.detach().cpu().tolist() for tensor in kernel._last_outputs
        ],
        sparse_widths=list(getattr(kernel, "_sparse_widths", []) or []),
        sparse_index=int(getattr(kernel, "_sparse_index", 0)),
        sparse_choice_seq=int(getattr(kernel, "_sparse_choice_seq", 0)),
        substrate_revision=str(getattr(kernel.config, "substrate_revision", "local-sphere-v1")),
        sphere_geometry=str(getattr(kernel.config, "sphere_geometry", "fibonacci-v1")),
        sphere_neighbors=int(getattr(kernel.config, "sphere_neighbors", 8)),
        substrate_config_hash=substrate_config_hash(kernel.config),
    )
    write_snapshot(path, state, tensors)


def load_into_kernel(kernel: Kernel, path: Path) -> None:
    """Restore a checkpoint into an already-constructed kernel of the same seed."""
    meta, tensors = read_snapshot(path)
    _check_substrate(kernel, meta)
    kernel.scheduler.restore(int(meta["clock"]), [])
    kernel._signal_seq = int(meta["signal_seq"])
    kernel._activation_seq = int(meta.get("activation_seq", 1))
    kernel.registry._next_id = int(meta["next_module_id"])
    kernel._next_connection_id = int(meta["next_connection_id"])
    kernel.resources.signal_count = int(meta.get("resource_signal_count", 0))
    kernel.resources.dropped_signals = int(meta.get("resource_dropped", 0))
    kernel.resources.structural_ops = int(meta.get("resource_structural", 0))
    kernel.resources.last_input_tick = int(meta.get("resource_last_input_tick", -1))
    kernel.resources.last_output_tick = int(meta.get("resource_last_output_tick", -1))
    kernel._sparse_widths = [int(x) for x in (meta.get("sparse_widths") or [])]
    kernel._sparse_index = int(meta.get("sparse_index") or 0)
    kernel._sparse_choice_seq = int(meta.get("sparse_choice_seq") or 0)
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
        kernel.sockets.emit_caps.pop(module.id, None)
        for subs in kernel.sockets.subscribers.values():
            subs.discard(module.id)
        emit = list(mstate.get("emit_sockets") or [])
        subscribe = list(mstate.get("subscribe_sockets") or mstate.get("capabilities") or [])
        module.capabilities = set(emit) | set(subscribe)
        from kernel.sockets import SOCKET_ACCESS

        for name in emit:
            if Access.EMIT in SOCKET_ACCESS.get(name, frozenset()):
                kernel.sockets.grant(module.id, name, Access.EMIT)
        for name in subscribe:
            if Access.SUBSCRIBE in SOCKET_ACCESS.get(name, frozenset()):
                kernel.sockets.grant(module.id, name, Access.SUBSCRIBE)
        packed = tensors.get(str(mid), {})
        module.load_tensors({k: v.to(device=kernel.device, dtype=kernel.dtype) for k, v in packed.items()})

    kernel.connections.clear()
    kernel._edges.clear()
    for cstate in meta["connections"]:
        if "weights" in cstate:
            weights = torch.tensor(cstate["weights"], device=kernel.device, dtype=kernel.dtype)
        else:
            from substrate.connections import line_weights

            weights = line_weights(
                int(cstate["source_n"]),
                int(cstate["dest_n"]),
                float(cstate.get("weight", 0.0)),
                device=kernel.device,
                dtype=kernel.dtype,
            )
        conn = Connection(
            id=int(cstate["id"]),
            source_id=int(cstate["source_id"]),
            dest_id=int(cstate["dest_id"]),
            source_socket=cstate["source_socket"],
            dest_socket=cstate["dest_socket"],
            source_n=int(cstate["source_n"]),
            dest_n=int(cstate["dest_n"]),
            weights=weights,
            fan_ratio=int(cstate["fan_ratio"]),
            topology=TopologyKind(cstate["topology"]),
            frozen=bool(cstate["frozen"]),
            weights_learnable=bool(cstate.get("weights_learnable", False)),
        )
        kernel.connections.append(conn)
    kernel._rebuild_indices()

    restored = []
    for sstate in meta["queue"]:
        payload = torch.tensor(sstate["payload"], device=kernel.device, dtype=kernel.dtype)
        causal = sstate.get("causal_activation_id", sstate.get("causal_parent"))
        restored.append(
            Signal(
                id=int(sstate["id"]),
                source_module=int(sstate["source_module"]),
                source_socket=sstate["source_socket"],
                destination_module=int(sstate["destination_module"]),
                destination_socket=sstate["destination_socket"],
                payload=payload,
                timestamp=int(sstate["timestamp"]),
                causal_activation_id=causal,
            )
        )
    kernel.scheduler.restore(int(meta["clock"]), restored)
    kernel._last_outputs = [
        torch.tensor(row, device=kernel.device, dtype=kernel.dtype)
        for row in (meta.get("pending_outputs") or [])
    ]
