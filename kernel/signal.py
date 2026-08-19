"""Signals are the only inter-module interaction object.

The emitting module owns payload, destination, whether/when to emit.
The kernel owns id, source, timestamp, and causal parent. Those fields
are stamped at emission time and cannot be supplied by a module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


KERNEL_MODULE_ID = 0


@dataclass(frozen=True)
class EmissionRequest:
    """What a module may ask the kernel to send.

    ``source_module``, ``id``, ``timestamp``, and ``causal_parent`` are
    intentionally absent: the kernel stamps those.
    """

    source_socket: str
    destination_module: int
    destination_socket: str
    payload: torch.Tensor
    delay: int = 1
    causal_parent: Optional[int] = None


@dataclass(frozen=True)
class Signal:
    id: int
    source_module: int
    source_socket: str
    destination_module: int
    destination_socket: str
    payload: torch.Tensor
    timestamp: int
    causal_parent: Optional[int]

    @property
    def dt(self) -> Optional[int]:
        """Age relative to the parent signal, if any. Kernel-owned time."""
        return None


def clone_payload(payload: torch.Tensor) -> torch.Tensor:
    """Detach-and-clone so the receiver cannot mutate the sender's storage."""
    return payload.detach().clone()


def payload_is_safe(payload: torch.Tensor, max_abs: float = 1.0e4) -> bool:
    if payload.ndim != 1:
        return False
    if payload.numel() == 0:
        return False
    if not torch.isfinite(payload).all():
        return False
    if payload.abs().max().item() > max_abs:
        return False
    return True
