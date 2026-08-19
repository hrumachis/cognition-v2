"""Canonical cryptographic hashes of organism state and traces.

A payload sum is not a fingerprint: [1, 0, -1] and [0, 0, 0] share a sum.
These hashes cover signal metadata, full payload bytes, activation state,
structural events and connection weights.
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


def complete_state_hash(kernel: Any) -> str:
    hasher = hashlib.sha256()
    _update(hasher, f"clock={kernel.clock}".encode(), f"sig={kernel._signal_seq}".encode())
    _update(hasher, f"act={getattr(kernel, '_activation_seq', 0)}".encode())
    for module in sorted(kernel.registry, key=lambda m: m.id):
        _update(hasher, f"m:{module.id}:{module.name}:{module.n_points}".encode())
        for name, tensor in sorted(module.parameters().items()):
            _update(hasher, name.encode(), tensor_digest(tensor))
        for name, tensor in sorted(module.state_tensors().items()):
            _update(hasher, name.encode(), tensor_digest(tensor))
    for conn in sorted(kernel.connections, key=lambda c: c.id):
        _update(
            hasher,
            f"c:{conn.id}:{conn.source_id}->{conn.dest_id}:{conn.fan_ratio}:{int(conn.frozen)}".encode(),
            tensor_digest(conn.weights),
        )
    for sig in kernel.scheduler.snapshot_queue():
        causal = sig.causal_activation_id if sig.causal_activation_id is not None else -1
        _update(
            hasher,
            f"q:{sig.id}:{sig.source_module}->{sig.destination_module}:{sig.timestamp}:{causal}".encode(),
            tensor_digest(sig.payload),
        )
    return hasher.hexdigest()


def complete_trace_hash(traces: Any) -> str:
    hasher = hashlib.sha256()
    for event in traces.events:
        _update(hasher, f"{event.tick}:{event.kind}:".encode())
        _update(hasher, _canonical_bytes(event.data))
    return hasher.hexdigest()


def _canonical_bytes(data: dict) -> bytes:
    return json.dumps(data, sort_keys=True, default=str, separators=(",", ":")).encode()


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


def protocol_hash(spec: dict) -> str:
    blob = json.dumps(spec, sort_keys=True, default=str, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def digest_many(items: Iterable[str]) -> str:
    hasher = hashlib.sha256()
    for item in items:
        _update(hasher, item.encode(), b"\0")
    return hasher.hexdigest()
