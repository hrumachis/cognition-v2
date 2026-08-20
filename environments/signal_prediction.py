"""Repeating structured signal sequences.

External measurement: next-signal prediction error.
That measurement is *not* installed as a universal kernel reward.

Temporal contract:
    reset()  -> pattern 0; the next observe() is pattern 1
    observe() -> the next unused pattern, then advances
    receive() -> scores the organism's output against the *next* pattern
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
        sequence_seed: Optional[int] = None,
        rotate: int = 0,
        cycle: Optional[list] = None,
    ) -> None:
        super().__init__(seed, input_size)
        self.period = period
        self.length = length
        self.sequence_seed = sequence_seed
        self.rotate = int(rotate)
        self._cycle = self._make_cycle(period, sequence_seed, self.rotate, cycle)
        self._last_obs: Optional[torch.Tensor] = None
        self._last_index: int = -1
        self.prediction_se: list[float] = []

    @staticmethod
    def _make_cycle(
        period: int,
        sequence_seed: Optional[int],
        rotate: int = 0,
        cycle: Optional[list] = None,
    ) -> list[int]:
        if cycle is not None:
            return [int(x) for x in cycle]
        if sequence_seed is not None:
            g = torch.Generator().manual_seed(int(sequence_seed))
            return torch.randperm(period, generator=g).tolist()
        base = list(range(period))
        if rotate:
            r = int(rotate) % period
            return base[r:] + base[:r]
        return base

    def _symbol_at(self, t: int) -> int:
        return self._cycle[t % self.period]

    def reset(self) -> torch.Tensor:
        self.t = 1
        self._done = False
        self.prediction_se.clear()
        self._last_index = 0
        obs = self._pattern(self._symbol_at(0), self.period)
        self._last_obs = obs
        return obs

    def observe(self) -> Optional[torch.Tensor]:
        if self.t >= self.length:
            self._done = True
            return None
        idx = self.t
        obs = self._pattern(self._symbol_at(idx), self.period)
        self._last_obs = obs
        self._last_index = idx
        self.t += 1
        return obs

    def receive(self, output: torch.Tensor) -> list[EnvEvent]:
        if self._last_obs is None:
            return []
        target = self._pattern(self._symbol_at(self._last_index + 1), self.period)
        n = min(output.numel(), target.numel())
        err = float(torch.mean((output[:n] - target[:n]) ** 2).item())
        self.prediction_se.append(err)
        return [EnvEvent(kind="prediction_mismatch", data={"mse": err, "target_index": self._last_index + 1})]

    def metrics(self) -> Dict[str, float]:
        mse = sum(self.prediction_se) / max(1, len(self.prediction_se))
        tail = self.prediction_se[-max(1, len(self.prediction_se) // 4) :]
        tail_mse = sum(tail) / max(1, len(tail))
        return {
            "t": float(self.t),
            "prediction_mse": mse,
            "prediction_mse_tail": tail_mse,
        }

    def dump_state(self) -> Dict[str, Any]:
        data = super().dump_state()
        data.update(
            {
                "period": int(self.period),
                "length": int(self.length),
                "sequence_seed": self.sequence_seed,
                "rotate": int(self.rotate),
                "cycle": [int(x) for x in self._cycle],
                "last_index": int(self._last_index),
                "last_obs": None
                if self._last_obs is None
                else self._last_obs.detach().cpu().clone(),
                "prediction_se": [float(x) for x in self.prediction_se],
            }
        )
        return data

    def load_state(self, data: Dict[str, Any]) -> None:
        super().load_state(data)
        self.period = int(data.get("period", self.period))
        self.length = int(data.get("length", self.length))
        self.sequence_seed = data.get("sequence_seed", self.sequence_seed)
        self.rotate = int(data.get("rotate", self.rotate))
        cycle = data.get("cycle")
        if cycle is not None:
            self._cycle = [int(x) for x in cycle]
        self._last_index = int(data.get("last_index", self._last_index))
        obs = data.get("last_obs")
        if obs is None:
            self._last_obs = None
        else:
            self._last_obs = torch.as_tensor(obs).flatten().to(dtype=torch.float32)
        self.prediction_se = [float(x) for x in (data.get("prediction_se") or [])]
