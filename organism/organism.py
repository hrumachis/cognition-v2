"""O_t = (M_t, E_t, Q_t, X_t)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch

from kernel.kernel import Kernel
from organism.config import OrganismConfig
from organism.protected_seed import build_protected_seed
from organism.telemetry import graph_summary


class Organism:
    def __init__(self, config: Optional[OrganismConfig] = None) -> None:
        self.config = config or OrganismConfig()
        seed_everything(self.config.seed)
        self.kernel = Kernel(self.config)
        self.seed_modules = build_protected_seed(self.kernel)

    @property
    def input_module(self):
        return self.seed_modules["input"]

    @property
    def output_module(self):
        return self.seed_modules["output"]

    def inject(self, payload: torch.Tensor) -> None:
        vec = _fit(payload, self.input_module.n_points, self.kernel.device, self.kernel.dtype)
        self.kernel.inject_external("env.input", vec, destination=self.input_module.id)

    def inject_state(self, payload: torch.Tensor) -> None:
        """Broadcast an environmental fact on env.state. Not a reward."""
        vec = payload.detach().flatten().to(
            device=self.kernel.device, dtype=self.kernel.dtype
        )
        if vec.numel() == 0:
            return
        self.kernel.inject_external("env.state", vec)

    def apply_actuator_progress(self, progress: float) -> None:
        """Credit the last env.output action with goal-relative progress s."""
        out = self.output_module
        stats = getattr(out, "last_actuator_stats", None)
        if callable(stats):
            payload = stats()
            if payload is not None:
                self.kernel.traces.record(
                    self.kernel.clock, "actuator_explore", **payload
                )
        apply = getattr(out, "apply_actuator_progress", None)
        if callable(apply):
            apply(float(progress))

    def step(self, inner_ticks: int = 8) -> list[torch.Tensor]:
        self.kernel.run(inner_ticks)
        return self.kernel.drain_outputs()

    def run_ticks(self, ticks: int) -> int:
        return self.kernel.run(ticks)

    def checkpoint(self, path: Path) -> None:
        self.kernel.save(path)

    def restore(self, path: Path) -> None:
        self.kernel.load(path)
        # Refresh seed_modules from the (possibly mutated) registry.
        refreshed = {}
        for key, module in self.seed_modules.items():
            if key in {"cores", "middles"}:
                refreshed[key] = [
                    self.kernel.registry.get(m.id)
                    for m in module
                    if m.id in self.kernel.registry
                ]
            else:
                if module.id in self.kernel.registry:
                    refreshed[key] = self.kernel.registry.get(module.id)
        self.seed_modules = refreshed

    def snapshot(self) -> Dict[str, Any]:
        resources = self.kernel.snapshot_resources()
        return {
            "clock": self.kernel.clock,
            "resources": resources.__dict__,
            "graph": graph_summary(self.kernel),
        }


def seed_everything(seed: int) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _fit(payload: torch.Tensor, n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    payload = payload.detach().flatten().to(device=device, dtype=dtype)
    out = torch.zeros(n, device=device, dtype=dtype)
    m = min(n, payload.numel())
    out[:m] = payload[:m]
    return out
