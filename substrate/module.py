"""Generic module: computation and memory are the same object.

A module is M_i = (N_i, H_i, Θ_i, P_i, F_i, U_i). If H or Θ preserves
information that changes future computation, the module functions as
memory. There is no ShortTermMemory type.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Set

import torch

from kernel.permissions import Field, Origin
from kernel.signal import EmissionRequest, Signal


@dataclass
class ActivationContext:
    tick: int
    dt: int
    allowed_destinations: tuple[tuple[int, str], ...]
    activation_id: int = 0
    incoming_signal_ids: tuple[int, ...] = ()
    resource_vector: torch.Tensor | None = None
    timing_vector: torch.Tensor | None = None


@dataclass
class PlasticityContext:
    tick: int
    dt: int
    last_input: torch.Tensor | None
    last_output: torch.Tensor | None
    actual_next: torch.Tensor | None


class Module(ABC):
    def __init__(
        self,
        module_id: int,
        name: str,
        n_points: int,
        *,
        field: Field,
        origin: Origin,
        protected: bool = False,
        anchor: bool = False,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.id = module_id
        self.name = name
        self.n_points = n_points
        self.field = field
        self.origin = origin
        self.protected = protected
        self.anchor = anchor
        self.device = device
        self.dtype = dtype
        self.frozen = False
        self.capabilities: Set[str] = set()
        self.sockets: Set[str] = {"interface"}
        # Transient state H_i. Subclasses may replace with richer state.
        self.H = torch.zeros(n_points, device=device, dtype=dtype)
        self._last_H = torch.zeros(n_points, device=device, dtype=dtype)
        self._last_input: torch.Tensor | None = None
        self._last_prediction: torch.Tensor | None = None
        self._activation_count = 0

    @property
    def kind(self) -> str:
        return type(self).__name__

    def grant(self, *external_names: str) -> None:
        self.capabilities.update(external_names)

    def reset_state(self) -> None:
        self.H = torch.zeros_like(self.H)
        self._last_H = torch.zeros_like(self._last_H)
        self._last_input = None
        self._last_prediction = None

    @abstractmethod
    def activate(
        self, incoming: Sequence[Signal], ctx: ActivationContext
    ) -> List[EmissionRequest]:
        """Process incoming signals. Emit 0..n requests. Never forge provenance."""

    def apply_plasticity(self, ctx: PlasticityContext) -> None:
        """Local update U_i. Default: none. Never receives a global reward."""
        return None

    def parameters(self) -> Dict[str, torch.Tensor]:
        return {}

    def state_tensors(self) -> Dict[str, torch.Tensor]:
        return {"H": self.H, "_last_H": self._last_H}

    def load_tensors(self, tensors: Dict[str, torch.Tensor]) -> None:
        for name, value in tensors.items():
            current = getattr(self, name, None)
            if current is None or torch.is_tensor(current):
                setattr(self, name, value.to(device=self.device, dtype=self.dtype))

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters().values())

    def memory_bytes(self) -> int:
        total = 0
        for tensor in list(self.parameters().values()) + list(self.state_tensors().values()):
            total += tensor.nelement() * tensor.element_size()
        return total

    def activity(self) -> float:
        return float(self.H.abs().mean().item())
