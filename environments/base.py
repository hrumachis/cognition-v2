"""Environment interface.

Environments produce signal channels (facts/events), not a global reward
scalar. Consequence and error signals are optional facts the organism
may observe through external sockets.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch


@dataclass
class EnvEvent:
    """A fact about the interaction. Not a utility increment."""

    kind: str
    payload: Optional[torch.Tensor] = None
    data: Dict[str, Any] = field(default_factory=dict)


class Environment(ABC):
    name: str = "base"

    def __init__(self, seed: int = 0, input_size: int = 100) -> None:
        self.seed = seed
        self.input_size = input_size
        self.t = 0
        self._done = False
        self.events: list[EnvEvent] = []

    @abstractmethod
    def reset(self) -> torch.Tensor:
        ...

    @abstractmethod
    def observe(self) -> Optional[torch.Tensor]:
        """Next input vector, or None if this tick is silent."""

    def receive(self, output: torch.Tensor) -> list[EnvEvent]:
        """Accept an organism output. Return factual events, not rewards."""
        del output
        return []

    def done(self) -> bool:
        return self._done

    def metrics(self) -> Dict[str, float]:
        return {"t": float(self.t)}

    def dump_state(self) -> Dict[str, Any]:
        """Host-side resume blob. Not an organism signal."""
        return {
            "name": self.name,
            "seed": int(self.seed),
            "input_size": int(self.input_size),
            "t": int(self.t),
            "done": bool(self._done),
        }

    def load_state(self, data: Dict[str, Any]) -> None:
        if str(data.get("name") or self.name) != self.name:
            raise ValueError(
                f"environment resume name {data.get('name')!r} != {self.name!r}"
            )
        self.t = int(data.get("t", 0))
        self._done = bool(data.get("done", False))

    def _zeros(self) -> torch.Tensor:
        return torch.zeros(self.input_size)

    def _pattern(self, index: int, n_classes: int) -> torch.Tensor:
        vec = torch.zeros(self.input_size)
        width = max(1, self.input_size // n_classes)
        start = (index % n_classes) * width
        vec[start : start + width] = 1.0
        return vec
