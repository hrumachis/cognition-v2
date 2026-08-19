"""Resource accounting. Measurements are facts, not a reward currency.

Deterministic internal telemetry is the only channel that may enter the
organism. Wall-clock CPU, OS memory and machine load are diagnostics for
experiment reports and must never be injected as signals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import torch


TELEMETRY_DIM = 16


@dataclass
class DeterministicTelemetry:
    tick: int
    signal_count: int
    queue_depth: int
    module_count: int
    parameter_count: int
    connection_count: int
    structural_ops: int
    latency_ticks: int
    dropped_signals: int

    def as_vector(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Organism-facing measurement channel. No wall-clock quantities."""
        values = [
            float(self.tick),
            float(self.signal_count),
            float(self.queue_depth),
            float(self.module_count),
            float(self.parameter_count),
            float(self.connection_count),
            float(self.structural_ops),
            float(self.latency_ticks),
            float(self.dropped_signals),
        ]
        vec = torch.zeros(TELEMETRY_DIM, device=device, dtype=dtype)
        n = min(len(values), TELEMETRY_DIM)
        vec[:n] = torch.tensor(values[:n], device=device, dtype=dtype)
        scale = torch.tensor(
            [1e-3, 1e-3, 1e-3, 1e-2, 1e-6, 1e-2, 1e-2, 1e-2, 1e-3]
            + [1.0] * (TELEMETRY_DIM - 9),
            device=device,
            dtype=dtype,
        )
        return torch.tanh(vec * scale)

    def as_dict(self) -> dict:
        return {
            "tick": self.tick,
            "signal_count": self.signal_count,
            "queue_depth": self.queue_depth,
            "module_count": self.module_count,
            "parameter_count": self.parameter_count,
            "connection_count": self.connection_count,
            "structural_ops": self.structural_ops,
            "latency_ticks": self.latency_ticks,
            "dropped_signals": self.dropped_signals,
        }


@dataclass
class ExternalDiagnostics:
    """Host measurements. Never fed back into cognition."""

    cpu_seconds: float
    memory_bytes: int

    def as_dict(self) -> dict:
        return {"cpu_seconds": self.cpu_seconds, "memory_bytes": self.memory_bytes}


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

    def telemetry(
        self,
        *,
        tick: int,
        queue_depth: int,
        module_count: int,
        parameter_count: int,
        connection_count: int,
    ) -> DeterministicTelemetry:
        return DeterministicTelemetry(
            tick=tick,
            signal_count=self.signal_count,
            queue_depth=queue_depth,
            module_count=module_count,
            parameter_count=parameter_count,
            connection_count=connection_count,
            structural_ops=self.structural_ops,
            latency_ticks=self.latency_ticks,
            dropped_signals=self.dropped_signals,
        )

    def diagnostics(self, *, memory_bytes: int) -> ExternalDiagnostics:
        return ExternalDiagnostics(cpu_seconds=self.cpu_seconds, memory_bytes=memory_bytes)
