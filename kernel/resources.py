"""Resource accounting. Measurements are facts, not a reward currency.

The kernel reports CPU time, memory, signal count, queue depth, module
count, parameter count and latency. It does not minimise CPU or maximise
any scalar utility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import torch


TELEMETRY_DIM = 16


@dataclass
class ResourceSnapshot:
    tick: int
    cpu_seconds: float
    memory_bytes: int
    signal_count: int
    queue_depth: int
    module_count: int
    parameter_count: int
    latency_ticks: int
    connection_count: int
    structural_ops: int

    def as_vector(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Fixed-width read-only measurement channel. Not a reward."""
        values = [
            float(self.tick),
            self.cpu_seconds,
            float(self.memory_bytes),
            float(self.signal_count),
            float(self.queue_depth),
            float(self.module_count),
            float(self.parameter_count),
            float(self.latency_ticks),
            float(self.connection_count),
            float(self.structural_ops),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
        vec = torch.tensor(values[:TELEMETRY_DIM], device=device, dtype=dtype)
        # Compress large counts so downstream spheres stay in a stable range.
        # This is a measurement encoding, not a utility transform.
        scale = torch.tensor(
            [1e-3, 1.0, 1e-6, 1e-3, 1e-3, 1e-2, 1e-6, 1e-2, 1e-2, 1e-2]
            + [1.0] * (TELEMETRY_DIM - 10),
            device=device,
            dtype=dtype,
        )
        return torch.tanh(vec * scale)


@dataclass
class ResourceMeter:
    cpu_seconds: float = 0.0
    signal_count: int = 0
    dropped_signals: int = 0
    last_input_tick: int = -1
    last_output_tick: int = -1
    structural_ops: int = 0
    cpu_samples: List[float] = field(default_factory=list)

    def add_cpu(self, seconds: float) -> None:
        if seconds > 0:
            self.cpu_seconds += seconds
            self.cpu_samples.append(seconds)

    def mark_signal(self) -> None:
        self.signal_count += 1

    def mark_drop(self) -> None:
        self.dropped_signals += 1

    def mark_input(self, tick: int) -> None:
        self.last_input_tick = tick

    def mark_output(self, tick: int) -> None:
        self.last_output_tick = tick

    def mark_structural(self) -> None:
        self.structural_ops += 1

    @property
    def latency_ticks(self) -> int:
        if self.last_input_tick < 0 or self.last_output_tick < 0:
            return 0
        return max(0, self.last_output_tick - self.last_input_tick)

    def snapshot(
        self,
        *,
        tick: int,
        memory_bytes: int,
        queue_depth: int,
        module_count: int,
        parameter_count: int,
        connection_count: int,
    ) -> ResourceSnapshot:
        return ResourceSnapshot(
            tick=tick,
            cpu_seconds=self.cpu_seconds,
            memory_bytes=memory_bytes,
            signal_count=self.signal_count,
            queue_depth=queue_depth,
            module_count=module_count,
            parameter_count=parameter_count,
            latency_ticks=self.latency_ticks,
            connection_count=connection_count,
            structural_ops=self.structural_ops,
        )
