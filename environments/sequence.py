"""Temporal tasks where retained information matters.

No memory module is provided. Persistence has to emerge from H/Θ
if it is useful.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from environments.base import EnvEvent, Environment


class SequenceEnv(Environment):
    name = "sequence"

    def __init__(
        self,
        seed: int = 0,
        input_size: int = 100,
        delay: int = 3,
        length: int = 48,
        n_symbols: int = 4,
    ) -> None:
        super().__init__(seed, input_size)
        g = torch.Generator().manual_seed(seed)
        self.delay = delay
        self.length = length
        self.n_symbols = n_symbols
        self.symbols = torch.randint(0, n_symbols, (length,), generator=g).tolist()
        self._emitted = 0
        self.recall_errors: list[float] = []

    def reset(self) -> torch.Tensor:
        self.t = 0
        self._emitted = 0
        self._done = False
        self.recall_errors.clear()
        return self._obs_at(0)

    def observe(self) -> Optional[torch.Tensor]:
        if self._emitted >= self.length + self.delay:
            self._done = True
            return None
        obs = self._obs_at(self._emitted)
        self._emitted += 1
        self.t = self._emitted
        return obs

    def _obs_at(self, t: int) -> torch.Tensor:
        if t < self.length:
            return self._pattern(self.symbols[t], self.n_symbols)
        # Cue: a small pulse on the last coordinate asking for recall.
        vec = self._zeros()
        if vec.numel():
            vec[-1] = 1.0
        return vec

    def receive(self, output: torch.Tensor) -> list[EnvEvent]:
        # After the sequence, the organism should reconstruct symbol t-delay.
        idx = self._emitted - 1 - self.delay
        if idx < 0 or idx >= self.length:
            return []
        target = self._pattern(self.symbols[idx], self.n_symbols)
        n = min(output.numel(), target.numel())
        err = float(torch.mean((output[:n] - target[:n]) ** 2).item())
        self.recall_errors.append(err)
        return [EnvEvent(kind="recall_error", data={"mse": err, "index": idx})]

    def metrics(self) -> Dict[str, float]:
        mse = sum(self.recall_errors) / max(1, len(self.recall_errors))
        return {"t": float(self.t), "recall_mse": mse, "delay": float(self.delay)}
