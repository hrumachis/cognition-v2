"""Two cyclic modes with a disappearing switch cue.

Mode A: 0→1→2→3→0…
Mode B: 0→3→2→1→0…

A cue fires only on the first step of a mode stretch, then vanishes.
Seeing symbol 0 without a cue is not enough to know whether the next
symbol is 1 or 3. The organism has to retain the current mode.

External mismatch is measurement only. Not a kernel reward.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from environments.base import EnvEvent, Environment

MODE_A = (0, 1, 2, 3)
MODE_B = (0, 3, 2, 1)


class CuedModeEnv(Environment):
    name = "cued_mode"

    def __init__(
        self,
        seed: int = 0,
        input_size: int = 100,
        length: int = 64,
        hold: int = 16,
        period: int = 4,
    ) -> None:
        super().__init__(seed, input_size)
        self.length = int(length)
        self.hold = max(1, int(hold))
        self.period = int(period)
        self._last_obs: Optional[torch.Tensor] = None
        self._last_symbol = 0
        self._last_mode = "A"
        self._last_cued = False
        self.prediction_se: list[float] = []

    def _mode_at(self, t: int) -> str:
        return "A" if ((int(t) // self.hold) % 2) == 0 else "B"

    def _cycle(self, mode: str) -> tuple[int, ...]:
        return MODE_A if mode == "A" else MODE_B

    def _symbol_at(self, t: int) -> int:
        mode = self._mode_at(t)
        return int(self._cycle(mode)[int(t) % self.period])

    def _cued_at(self, t: int) -> bool:
        return int(t) % self.hold == 0

    def _symbol_vec(self, symbol: int) -> torch.Tensor:
        vec = torch.zeros(self.input_size)
        payload = max(1, self.input_size - 2)
        width = max(1, payload // 4)
        start = (int(symbol) % 4) * width
        vec[start : start + width] = 1.0
        return vec

    def _obs_at(self, t: int) -> torch.Tensor:
        vec = self._symbol_vec(self._symbol_at(t))
        if self._cued_at(t):
            if self._mode_at(t) == "A":
                vec[-2] = 1.0
            else:
                vec[-1] = 1.0
        return vec

    def reset(self) -> torch.Tensor:
        self.t = 1
        self._done = False
        self.prediction_se.clear()
        obs = self._obs_at(0)
        self._last_obs = obs
        self._last_symbol = self._symbol_at(0)
        self._last_mode = self._mode_at(0)
        self._last_cued = self._cued_at(0)
        return obs

    def observe(self) -> Optional[torch.Tensor]:
        if self.t >= self.length:
            self._done = True
            return None
        idx = self.t
        obs = self._obs_at(idx)
        self._last_obs = obs
        self._last_symbol = self._symbol_at(idx)
        self._last_mode = self._mode_at(idx)
        self._last_cued = self._cued_at(idx)
        self.t += 1
        return obs

    def receive(self, output: torch.Tensor) -> list[EnvEvent]:
        if self._last_obs is None:
            return []
        t_now = int(self.t) - 1
        nxt = t_now + 1
        target = self._symbol_vec(self._symbol_at(nxt))
        n = min(output.numel(), target.numel())
        err = float(torch.mean((output[:n] - target[:n]) ** 2).item())
        self.prediction_se.append(err)
        return [
            EnvEvent(
                kind="prediction_mismatch",
                data={
                    "mse": err,
                    "symbol": int(self._last_symbol),
                    "next_symbol": int(self._symbol_at(nxt)),
                    "mode": self._last_mode,
                    "cued": bool(self._last_cued),
                },
            )
        ]

    def metrics(self) -> Dict[str, float]:
        mse = sum(self.prediction_se) / max(1, len(self.prediction_se))
        tail = self.prediction_se[-max(1, len(self.prediction_se) // 4) :]
        return {
            "t": float(self.t),
            "prediction_mse": mse,
            "prediction_mse_tail": sum(tail) / max(1, len(tail)),
            "hold": float(self.hold),
        }

    def dump_state(self) -> Dict[str, Any]:
        data = super().dump_state()
        data.update(
            {
                "length": int(self.length),
                "hold": int(self.hold),
                "period": int(self.period),
                "last_symbol": int(self._last_symbol),
                "last_mode": self._last_mode,
                "last_cued": bool(self._last_cued),
                "last_obs": None
                if self._last_obs is None
                else self._last_obs.detach().cpu().clone(),
                "prediction_se": [float(x) for x in self.prediction_se],
            }
        )
        return data

    def load_state(self, data: Dict[str, Any]) -> None:
        super().load_state(data)
        self.length = int(data.get("length", self.length))
        self.hold = int(data.get("hold", self.hold))
        self.period = int(data.get("period", self.period))
        self._last_symbol = int(data.get("last_symbol", 0))
        self._last_mode = str(data.get("last_mode") or "A")
        self._last_cued = bool(data.get("last_cued", False))
        obs = data.get("last_obs")
        self._last_obs = None if obs is None else torch.as_tensor(obs).flatten().to(dtype=torch.float32)
        self.prediction_se = [float(x) for x in (data.get("prediction_se") or [])]
