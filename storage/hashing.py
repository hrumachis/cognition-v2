"""Canonical cryptographic hashes of organism state and traces.

H(S1) = H(S2) implies the same future evolution under the same future
inputs, for all deterministic kernel state. Wall-clock diagnostics are
excluded.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import torch


def tensor_digest(tensor: torch.Tensor) -> bytes:
    cpu = tensor.detach().contiguous().to("cpu")
    if cpu.dtype == torch.float64:
        raw = cpu.numpy().tobytes()
    else:
        raw = cpu.to(torch.float32).numpy().tobytes()
    return hashlib.sha256(raw).digest()


def tensor_hex(tensor: torch.Tensor) -> str:
    return tensor_digest(tensor).hex()


def _update(hasher: Any, *parts: bytes) -> None:
    for part in parts:
        hasher.update(part)


def _canonical_bytes(data: dict) -> bytes:
    return json.dumps(data, sort_keys=True, default=str, separators=(",", ":")).encode()


def complete_state_hash(kernel: Any) -> str:
    hasher = hashlib.sha256()
    cfg = kernel.config
    _update(
        hasher,
        b"cfg",
        _canonical_bytes(
            {
                "seed": cfg.seed,
                "device": cfg.device,
                "dtype": cfg.dtype,
                "core_sizes": list(cfg.core_sizes),
                "middle_sizes": list(cfg.middle_sizes),
                "input_size": cfg.input_size,
                "output_size": cfg.output_size,
                "meta_size": cfg.meta_size,
                "max_middle": cfg.max_middle,
                "max_modules": cfg.max_modules,
                "max_module_points": cfg.max_module_points,
                "max_queue": cfg.max_queue,
                "max_emissions_per_activation": cfg.max_emissions_per_activation,
                "emission_threshold": cfg.emission_threshold,
                "drop_payload_eps": cfg.drop_payload_eps,
                "leak": cfg.leak,
                "spectral_radius": cfg.spectral_radius,
                "telemetry_period": cfg.telemetry_period,
                "sphere_neighbors": getattr(cfg, "sphere_neighbors", 8),
                "sphere_geometry": getattr(cfg, "sphere_geometry", "fibonacci-v1"),
                "substrate_revision": getattr(cfg, "substrate_revision", "local-sphere-v1"),
                "flags": _hashable_flags(cfg.flags),
                "plasticity": dict(sorted(cfg.plasticity.__dict__.items())),
                "routing": dict(sorted(cfg.routing.__dict__.items())),
                **_hashable_upgrade_cfg(cfg),
            }
        ),
    )
    meter = kernel.resources
    _update(
        hasher,
        b"res",
        _canonical_bytes(
            {
                "signal_count": meter.signal_count,
                "dropped_signals": meter.dropped_signals,
                "structural_ops": meter.structural_ops,
                "last_input_tick": meter.last_input_tick,
                "last_output_tick": meter.last_output_tick,
            }
        ),
    )
    _update(
        hasher,
        (
            f"clock={kernel.clock}|sig={kernel._signal_seq}|act={kernel._activation_seq}"
            f"|nid={kernel.registry._next_id}|cid={kernel._next_connection_id}"
            f"|qmax={kernel.scheduler.max_queue}"
            f"|sw={list(getattr(kernel, '_sparse_widths', []) or [])}"
            f"|si={int(getattr(kernel, '_sparse_index', 0))}"
            f"|sc={int(getattr(kernel, '_sparse_choice_seq', 0))}"
        ).encode(),
    )
    for name in sorted(kernel.sockets.subscribers):
        subs = sorted(kernel.sockets.subscribers[name])
        _update(hasher, f"sub:{name}:{subs}".encode())
    for mid in sorted(kernel.sockets.emit_caps):
        names = sorted(kernel.sockets.emit_caps[mid])
        _update(hasher, f"emit:{mid}:{names}".encode())
    for module in sorted(kernel.registry, key=lambda m: m.id):
        _update(
            hasher,
            (
                f"m:{module.id}:{module.name}:{module.kind}:{module.n_points}:"
                f"{module.field.value}:{module.origin.value}:"
                f"p={int(module.protected)}:a={int(module.anchor)}:f={int(module.frozen)}"
            ).encode(),
        )
        for name, tensor in sorted(module.parameters().items()):
            _update(hasher, name.encode(), tensor_digest(tensor))
        for name, tensor in sorted(module.state_tensors().items()):
            _update(hasher, name.encode(), tensor_digest(tensor))
    for conn in sorted(kernel.connections, key=lambda c: c.id):
        _update(
            hasher,
            (
                f"c:{conn.id}:{conn.source_id}->{conn.dest_id}:"
                f"{conn.source_socket}->{conn.dest_socket}:"
                f"{conn.fan_ratio}:{conn.topology.value}:"
                f"fr={int(conn.frozen)}:learn={int(conn.weights_learnable)}"
            ).encode(),
            tensor_digest(conn.weights),
        )
    for index, payload in enumerate(getattr(kernel, "_last_outputs", []) or []):
        _update(hasher, f"xout:{index}".encode(), tensor_digest(payload))
    for sig in kernel.scheduler.snapshot_queue():
        causal = sig.causal_activation_id if sig.causal_activation_id is not None else -1
        _update(
            hasher,
            (
                f"q:{sig.id}:{sig.source_module}:{sig.source_socket}->"
                f"{sig.destination_module}:{sig.destination_socket}:"
                f"{sig.timestamp}:{causal}"
            ).encode(),
            tensor_digest(sig.payload),
        )
    return hasher.hexdigest()


def complete_trace_hash(traces: Any) -> str:
    hasher = hashlib.sha256()
    for event in traces.events:
        _update(hasher, f"{event.tick}:{event.kind}:".encode())
        _update(hasher, _canonical_bytes(event.data))
    return hasher.hexdigest()


def source_hash(root: Path | None = None) -> str:
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    hasher = hashlib.sha256()
    roots = [
        root / "kernel",
        root / "substrate",
        root / "organism",
        root / "environments",
        root / "storage",
        root / "main.py",
    ]
    files: list[Path] = []
    for item in roots:
        if item.is_file():
            files.append(item)
        elif item.is_dir():
            files.extend(sorted(item.rglob("*.py")))
    for path in files:
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(root).as_posix()
        _update(hasher, rel.encode(), b"\0", path.read_bytes(), b"\0")
    return hasher.hexdigest()


def _hashable_flags(flags: Any) -> dict:
    """Drop inactive upgrade flags so default-off hashes match Local-P0."""
    items = dict(flags.__dict__)
    if not items.get("radial_timescales"):
        items.pop("radial_timescales", None)
    if not items.get("learnable_geometry"):
        items.pop("learnable_geometry", None)
    return dict(sorted(items.items()))


def _hashable_upgrade_cfg(cfg: Any) -> dict:
    """Include radial/geometry constants only when the corresponding flag is on."""
    extra: dict = {}
    flags = getattr(cfg, "flags", None)
    if bool(getattr(flags, "radial_timescales", False)):
        radial = getattr(cfg, "radial", None)
        if radial is not None:
            extra["radial"] = dict(sorted(radial.__dict__.items()))
    if bool(getattr(flags, "learnable_geometry", False)):
        geometry = getattr(cfg, "geometry", None)
        if geometry is not None:
            extra["geometry"] = dict(sorted(geometry.__dict__.items()))
    return extra


def substrate_fingerprint(config: Any) -> dict:
    """Construction fields that define local-sphere physics.

    Optional upgrade flags are included only when enabled so default-off
    checkpoints from Local-P0/P1 keep the same hash.
    """
    fp = {
        "substrate_revision": str(
            getattr(config, "substrate_revision", "local-sphere-v1")
        ),
        "sphere_geometry": str(getattr(config, "sphere_geometry", "fibonacci-v1")),
        "sphere_neighbors": int(getattr(config, "sphere_neighbors", 8)),
    }
    flags = getattr(config, "flags", None)
    radial_on = bool(getattr(flags, "radial_timescales", False))
    geom_on = bool(getattr(flags, "learnable_geometry", False))
    if radial_on:
        fp["radial_timescales"] = True
        radial = getattr(config, "radial", None)
        if radial is not None:
            fp["radial"] = dict(sorted(radial.__dict__.items()))
    if geom_on:
        fp["learnable_geometry"] = True
        geometry = getattr(config, "geometry", None)
        if geometry is not None:
            fp["lr_geom"] = float(geometry.lr_geom)
            fp["knn_recompute_every"] = int(getattr(geometry, "knn_recompute_every", 8))
            fp["knn_algorithm"] = str(getattr(geometry, "knn_algorithm", "exact_knn_v1"))
    return fp


def substrate_config_hash(config: Any) -> str:
    blob = json.dumps(substrate_fingerprint(config), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def protocol_hash(spec: dict) -> str:
    blob = json.dumps(spec, sort_keys=True, default=str, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def digest_many(items: Iterable[str]) -> str:
    hasher = hashlib.sha256()
    for item in items:
        _update(hasher, item.encode(), b"\0")
    return hasher.hexdigest()
