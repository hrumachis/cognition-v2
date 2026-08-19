"""Repeating structured signal sequences.

External measurement: next-signal prediction error.
That measurement is *not* installed as a universal kernel reward.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from environments.base import EnvEvent, Environment


class SignalPredictionEnv(Environment):
    name = "signal_prediction"

    def __init__(
        self,
        seed: int = 0,
        input_size: int = 100,
        period: int = 4,
        length: int = 64,
    ) -> None:
        super().__init__(seed, input_size)
        self.period = period
        self.length = length
        self._last_obs: Optional[torch.Tensor] = None
        self.prediction_se: list[float] = []

    def reset(self) -> torch.Tensor:
        self.t = 0
        self._done = False
        self.prediction_se.clear()
        obs = self._pattern(0, self.period)
        self._last_obs = obs
        return obs

    def observe(self) -> Optional[torch.Tensor]:
        if self.t >= self.length:
            self._done = True
            return None
        obs = self._pattern(self.t, self.period)
        self._last_obs = obs
        self.t += 1
        return obs

    def receive(self, output: torch.Tensor) -> list[EnvEvent]:
        if self._last_obs is None:
            return []
        # The *next* pattern is the prediction target for the just-consumed tick.
        target = self._pattern(self.t, self.period)
        n = min(output.numel(), target.numel())
        err = float(torch.mean((output[:n] - target[:n]) ** 2).item())
        self.prediction_se.append(err)
        return [EnvEvent(kind="prediction_mismatch", data={"mse": err})]

    def metrics(self) -> Dict[str, float]:
        mse = sum(self.prediction_se) / max(1, len(self.prediction_se))
        tail = self.prediction_se[-max(1, len(self.prediction_se) // 4) :]
        tail_mse = sum(tail) / max(1, len(tail))
        return {
            "t": float(self.t),
            "prediction_mse": mse,
            "prediction_mse_tail": tail_mse,
        }
