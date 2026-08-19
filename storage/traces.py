"""Cognitive traces. Observable facts, not an automatic self-model input.

Traces are exposed through the telemetry socket. The organism decides
whether to listen. Nothing here is a SelfModel.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass(frozen=True)
class TraceEvent:
    tick: int
    kind: str
    data: Dict[str, Any]


class TraceLog:
    def __init__(self, capacity: int = 100_000) -> None:
        self.capacity = capacity
        self.events: List[TraceEvent] = []
        self.structural_since: int = 0

    def record(self, tick: int, kind: str, **data: Any) -> None:
        self.events.append(TraceEvent(tick=tick, kind=kind, data=data))
        if kind in {"workbench", "create", "retire", "connect", "disconnect"}:
            self.structural_since += 1
        if len(self.events) > self.capacity:
            overflow = len(self.events) - self.capacity
            del self.events[:overflow]

    def of_kind(self, kind: str) -> List[TraceEvent]:
        return [e for e in self.events if e.kind == kind]

    def fingerprint(self) -> tuple:
        """Deterministic, comparable summary of the event stream."""
        out = []
        for event in self.events:
            payload = event.data.get("payload_sum")
            dest = event.data.get("dest")
            src = event.data.get("src")
            out.append((event.tick, event.kind, src, dest, payload))
        return tuple(out)

    def clear(self) -> None:
        self.events.clear()
        self.structural_since = 0
