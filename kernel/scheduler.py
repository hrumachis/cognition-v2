"""Deterministic event scheduler.

Real-time semantics, simulated on logical microticks. Pending signals
are ordered by (timestamp, signal_id). New emissions default to
``current_tick + delay`` (delay ≥ 1) so a tick cannot re-enter itself.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple

from kernel.errors import ResourceLimit
from kernel.signal import Signal


@dataclass
class Scheduler:
    max_queue: int = 4096
    _heap: List[Tuple[int, int, Signal]] = field(default_factory=list)
    _clock: int = 0

    @property
    def clock(self) -> int:
        return self._clock

    @property
    def depth(self) -> int:
        return len(self._heap)

    def __len__(self) -> int:
        return len(self._heap)

    def empty(self) -> bool:
        return not self._heap

    def enqueue(self, signal: Signal) -> None:
        if len(self._heap) >= self.max_queue:
            raise ResourceLimit(f"signal queue exceeded {self.max_queue}")
        heapq.heappush(self._heap, (signal.timestamp, signal.id, signal))

    def peek_tick(self) -> Optional[int]:
        if not self._heap:
            return None
        return self._heap[0][0]

    def pop_tick(self, tick: int) -> List[Signal]:
        """Pop every signal stamped at ``tick``, already ordered by id."""
        batch: List[Signal] = []
        while self._heap and self._heap[0][0] == tick:
            _, _, signal = heapq.heappop(self._heap)
            batch.append(signal)
        return batch

    def advance_to(self, tick: int) -> None:
        if tick < self._clock:
            raise ValueError("scheduler clock cannot move backwards")
        self._clock = tick

    def snapshot_queue(self) -> List[Signal]:
        return [item[2] for item in sorted(self._heap)]

    def restore(self, clock: int, signals: Iterable[Signal]) -> None:
        self._heap.clear()
        self._clock = clock
        for signal in signals:
            self.enqueue(signal)
