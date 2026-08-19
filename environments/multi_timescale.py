"""Delayed-copy channels in one unlabeled observation vector.

IID source u_t. Four slices, no channel labels:

    A_t = u_t
    B_t = u_{t-1}
    C_t = u_{t-4}
    D_t = u_{t-16}

Next-step consequences:

    A_{t+1} = u_{t+1}     unpredictable from X_t
    B_{t+1} = u_t = A_t   available in the current observation
    C_{t+1} = u_{t-3}     needs a few steps of retained information
    D_{t+1} = u_{t-15}    needs long persistence

Current X_t cannot identify D_{t+1}. A feed-forward map from X_t is not
enough. External scoring is next-observation MSE, overall and per channel.
Not a kernel reward.

Developmental-1 used repeating period-2/4/16 vectors; that family is
kept as a frozen run, not this process.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch

from environments.base import EnvEvent, Environment

CHANNEL_NAMES = ("A", "B", "C", "D")
CHANNEL_DELAYS = {"A": 0, "B": 1, "C": 4, "D": 16}
MAX_DELAY = 16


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
        # rotate is ignored: delayed-copy has no phase to shift.
        self.rotate = int(rotate)
        self.noise_seed = int(noise_seed if noise_seed is not None else seed + 17)
        self._slices = channel_slices(input_size)
        self._u_width = max(0, self._slices[0].stop - self._slices[0].start)
        self._u: Dict[int, torch.Tensor] = {}
        self._obs_cache: Dict[int, torch.Tensor] = {}
        self._last_obs: Optional[torch.Tensor] = None
        self._last_index: int = -1
        self.prediction_se: list[float] = []
        self.channel_se: Dict[str, list[float]] = {name: [] for name in CHANNEL_NAMES}
        self._fill_source()

    def _fill_source(self) -> None:
        g = torch.Generator().manual_seed(self.sequence_seed)
        self._u.clear()
        if self._u_width <= 0:
            return
        for t in range(-MAX_DELAY, self.length + 2):
            self._u[t] = torch.tanh(torch.randn(self._u_width, generator=g))

    def u_at(self, t: int) -> torch.Tensor:
        if t not in self._u:
            return torch.zeros(self._u_width)
        return self._u[t]

    def _obs_at(self, t: int) -> torch.Tensor:
        if t in self._obs_cache:
            return self._obs_cache[t]
        vec = torch.zeros(self.input_size)
        for name, delay in CHANNEL_DELAYS.items():
            sl = self._slices[CHANNEL_NAMES.index(name)]
            width = sl.stop - sl.start
            if width <= 0:
                continue
            src = self.u_at(t - delay)
            n = min(width, src.numel())
            if n:
                vec[sl.start : sl.start + n] = src[:n]
        self._obs_cache[t] = vec
        return vec

    def reset(self) -> torch.Tensor:
        self.t = 1
        self._done = False
        self.prediction_se.clear()
        for name in CHANNEL_NAMES:
            self.channel_se[name].clear()
        self._fill_source()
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
