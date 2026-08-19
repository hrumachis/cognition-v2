"""Signals are the only inter-module interaction object.

The emitting module owns payload, destination, whether/when to emit.
The kernel owns id, source, timestamp, and causal_activation_id.
Those fields are stamped at emission time and cannot be supplied by a module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch


KERNEL_MODULE_ID = 0


@dataclass(frozen=True)
class EmissionRequest:
    """What a module may ask the kernel to send.

    Provenance fields are intentionally absent. The kernel stamps
    ``source_module``, ``id``, ``timestamp``, and ``causal_activation_id``.
    """

    source_socket: str
    destination_module: int
    destination_socket: str
    payload: torch.Tensor
    delay: int = 1


@dataclass(frozen=True)
class Activation:
    """Kernel-owned record of one module activation.

    An activation may be caused by many incoming signals. Emissions produced
    during it all carry this ``activation_id`` as their causal stamp.
    """

    activation_id: int
    tick: int
    module_id: int
    incoming_signal_ids: Tuple[int, ...]


@dataclass(frozen=True)
class Signal:
    id: int
    source_module: int
    source_socket: str
    destination_module: int
    destination_socket: str
    payload: torch.Tensor
    timestamp: int
    causal_activation_id: Optional[int]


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
