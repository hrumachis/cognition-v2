"""Independent lag channels in one observation vector.

Channel A — determined by t-1 (period 2)
Channel B — determined by t-4
Channel C — determined by t-16
Channel D — unpredictable noise

The organism is not told which slice is which. External scoring is
next-observation MSE, overall and per channel. Not a kernel reward.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch

from environments.base import EnvEvent, Environment

CHANNEL_NAMES = ("A", "B", "C", "D")
CHANNEL_PERIODS = {"A": 2, "B": 4, "C": 16, "D": 0}


def channel_widths(n: int, n_ch: int = 4) -> List[int]:
    base = n // n_ch
    rem = n % n_ch
    return [base + (1 if i < rem else 0) for i in range(n_ch)]


def channel_slices(n: int, n_ch: int = 4) -> List[slice]:
    widths = channel_widths(n, n_ch)
    out: List[slice] = []
    start = 0
    for width in widths:
        out.append(slice(start, start + width))
        start += width
    return out


class MultiTimescaleEnv(Environment):
    name = "multi_timescale"

    def __init__(
        self,
        seed: int = 0,
        input_size: int = 100,
        length: int = 128,
        sequence_seed: Optional[int] = None,
        rotate: int = 0,
        noise_seed: Optional[int] = None,
    ) -> None:
        super().__init__(seed, input_size)
        self.length = int(length)
        self.sequence_seed = int(sequence_seed if sequence_seed is not None else seed)
        self.rotate = int(rotate)
        self.noise_seed = int(noise_seed if noise_seed is not None else seed + 17)
        self._slices = channel_slices(input_size)
        self._cycles = self._make_cycles()
        self._noise_gen = torch.Generator().manual_seed(self.noise_seed)
        self._obs_cache: Dict[int, torch.Tensor] = {}
        self._last_obs: Optional[torch.Tensor] = None
        self._last_index: int = -1
        self.prediction_se: list[float] = []
        self.channel_se: Dict[str, list[float]] = {name: [] for name in CHANNEL_NAMES}

    def _make_cycles(self) -> Dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(self.sequence_seed)
        cycles: Dict[str, torch.Tensor] = {}
        for name in ("A", "B", "C"):
            period = CHANNEL_PERIODS[name]
            width = self._slices[CHANNEL_NAMES.index(name)].stop - self._slices[CHANNEL_NAMES.index(name)].start
            if width <= 0:
                cycles[name] = torch.zeros(period, 0)
                continue
            cycles[name] = torch.tanh(torch.randn(period, width, generator=g))
        return cycles

    def _channel_at(self, name: str, t: int) -> torch.Tensor:
        sl = self._slices[CHANNEL_NAMES.index(name)]
        width = sl.stop - sl.start
        if width <= 0:
            return torch.zeros(0)
        if name == "D":
            return torch.tanh(torch.randn(width, generator=self._noise_gen))
        period = CHANNEL_PERIODS[name]
        idx = (t + self.rotate) % period
        return self._cycles[name][idx]

    def _obs_at(self, t: int) -> torch.Tensor:
        if t in self._obs_cache:
            return self._obs_cache[t]
        vec = torch.zeros(self.input_size)
        for name in CHANNEL_NAMES:
            sl = self._slices[CHANNEL_NAMES.index(name)]
            part = self._channel_at(name, t)
            if part.numel():
                vec[sl] = part
        self._obs_cache[t] = vec
        return vec

    def reset(self) -> torch.Tensor:
        self.t = 1
        self._done = False
        self.prediction_se.clear()
        for name in CHANNEL_NAMES:
            self.channel_se[name].clear()
        self._noise_gen.manual_seed(self.noise_seed)
        self._obs_cache.clear()
        self._last_index = 0
        obs = self._obs_at(0)
        self._last_obs = obs
        return obs

    def observe(self) -> Optional[torch.Tensor]:
        if self.t >= self.length:
            self._done = True
            return None
        idx = self.t
        obs = self._obs_at(idx)
        self._last_obs = obs
        self._last_index = idx
        self.t += 1
        return obs

    def receive(self, output: torch.Tensor) -> list[EnvEvent]:
        if self._last_obs is None:
            return []
        target = self._obs_at(self._last_index + 1)
        n = min(output.numel(), target.numel())
        err = float(torch.mean((output[:n] - target[:n]) ** 2).item())
        self.prediction_se.append(err)
        data: Dict[str, float] = {"mse": err, "target_index": float(self._last_index + 1)}
        for name, sl in zip(CHANNEL_NAMES, self._slices):
            if sl.stop <= sl.start:
                continue
            end = min(sl.stop, output.numel(), target.numel())
            if end <= sl.start:
                continue
            ch_err = float(torch.mean((output[sl.start : end] - target[sl.start : end]) ** 2).item())
            self.channel_se[name].append(ch_err)
            data[f"mse_{name}"] = ch_err
        return [EnvEvent(kind="prediction_mismatch", data=data)]

    def metrics(self) -> Dict[str, float]:
        mse = sum(self.prediction_se) / max(1, len(self.prediction_se))
        tail = self.prediction_se[-max(1, len(self.prediction_se) // 4) :]
        out: Dict[str, float] = {
            "t": float(self.t),
            "prediction_mse": mse,
            "prediction_mse_tail": sum(tail) / max(1, len(tail)),
        }
        for name in CHANNEL_NAMES:
            vals = self.channel_se[name]
            if not vals:
                out[f"mse_{name}"] = 0.0
                out[f"mse_{name}_tail"] = 0.0
                continue
            ch_tail = vals[-max(1, len(vals) // 4) :]
            out[f"mse_{name}"] = sum(vals) / len(vals)
            out[f"mse_{name}_tail"] = sum(ch_tail) / len(ch_tail)
        return out
