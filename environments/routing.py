"""Multiple signal regimes that benefit from different internal paths.

Question (Phase 2): do modules spontaneously specialize?
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from environments.base import EnvEvent, Environment


class RoutingEnv(Environment):
    name = "routing"

    def __init__(
        self,
        seed: int = 0,
        input_size: int = 100,
        n_regimes: int = 3,
        length: int = 48,
        hold: int = 4,
    ) -> None:
        super().__init__(seed, input_size)
        self.n_regimes = n_regimes
        self.length = length
        self.hold = hold
        self._emitted = 0
        self.hits = 0
        self.seen = 0

    def reset(self) -> torch.Tensor:
        self.t = 0
        self._emitted = 0
        self._done = False
        self.hits = 0
        self.seen = 0
        return self._obs_at(0)

    def observe(self) -> Optional[torch.Tensor]:
        if self._emitted >= self.length:
            self._done = True
            return None
        obs = self._obs_at(self._emitted)
        self._emitted += 1
        self.t = self._emitted
        return obs

    def _regime(self, t: int) -> int:
        return (t // self.hold) % self.n_regimes

    def _obs_at(self, t: int) -> torch.Tensor:
        return self._pattern(self._regime(t), self.n_regimes)

    def receive(self, output: torch.Tensor) -> list[EnvEvent]:
        regime = self._regime(max(0, self._emitted - 1))
        target = self._pattern(regime, self.n_regimes)
        n = min(output.numel(), target.numel())
        # A hit is "the largest-mean block of the output matches the regime".
        width = max(1, n // self.n_regimes)
        means = [float(output[i * width : (i + 1) * width].mean().item()) for i in range(self.n_regimes)]
        pred = max(range(self.n_regimes), key=lambda i: means[i])
        self.seen += 1
        hit = pred == regime
        if hit:
            self.hits += 1
        err = float(torch.mean((output[:n] - target[:n]) ** 2).item())
        return [EnvEvent(kind="routing_outcome", data={"hit": hit, "mse": err, "regime": regime})]

    def metrics(self) -> Dict[str, float]:
        acc = self.hits / max(1, self.seen)
        return {"t": float(self.t), "routing_accuracy": acc}
