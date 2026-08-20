"""Two cyclic modes with a disappearing switch cue.

Mode A: 0→1→2→3→0…
Mode B: 0→3→2→1→0…

Mode stretch lengths are deterministic-but-pseudorandom from the env
seed, so there is no fixed modulo period to count. A cue fires only on
the first step of a stretch, then vanishes. Seeing symbol 0 without a
cue is not enough to know whether the next symbol is 1 or 3.

External mismatch is measurement only. Not a kernel reward.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch

from environments.base import EnvEvent, Environment

MODE_A = (0, 1, 2, 3)
MODE_B = (0, 3, 2, 1)
AMBIGUOUS = frozenset({0, 2})
MEMORY_LAGS = (1, 4, 8, 12)


class CuedModeEnv(Environment):
    name = "cued_mode"
    one_action_per_step = True

    def __init__(
        self,
        seed: int = 0,
        input_size: int = 100,
        length: int = 64,
        hold: int | None = None,
        hold_min: int = 13,
        hold_max: int = 31,
        period: int = 4,
    ) -> None:
        super().__init__(seed, input_size)
        self.length = int(length)
        if hold is not None and hold_min == 13 and hold_max == 31:
            # Legacy YAML `hold` becomes the floor of a seed-jittered range.
            self.hold_min = max(1, int(hold))
            self.hold_max = max(self.hold_min, int(hold) * 2 - 1)
        else:
            self.hold_min = max(1, int(hold_min))
            self.hold_max = max(self.hold_min, int(hold_max))
        self.hold = self.hold_min
        self.period = int(period)
        self._modes: List[str] = []
        self._cue_times: set[int] = set()
        self._build_schedule()
        self._last_obs: Optional[torch.Tensor] = None
        self._last_symbol = 0
        self._last_mode = "A"
        self._last_cued = False
        self._last_since_cue = 0
        self.prediction_se: list[float] = []
        self._eval_rows: list[dict[str, Any]] = []

    def _build_schedule(self) -> None:
        span = int(self.length) + int(self.period) + 8
        g = torch.Generator().manual_seed((int(self.seed) * 1_000_003 + 9176) & 0xFFFFFFFF)
        modes: List[str] = []
        cues: set[int] = set()
        t = 0
        mode = "A"
        while t < span:
            dur = int(
                torch.randint(self.hold_min, self.hold_max + 1, (1,), generator=g).item()
            )
            cues.add(t)
            for _ in range(dur):
                modes.append(mode)
                t += 1
            mode = "B" if mode == "A" else "A"
        self._modes = modes
        self._cue_times = cues

    def _mode_at(self, t: int) -> str:
        idx = int(t)
        if 0 <= idx < len(self._modes):
            return self._modes[idx]
        return "A"

    def _cycle(self, mode: str) -> tuple[int, ...]:
        return MODE_A if mode == "A" else MODE_B

    def _symbol_at(self, t: int) -> int:
        mode = self._mode_at(t)
        return int(self._cycle(mode)[int(t) % self.period])

    def _cued_at(self, t: int) -> bool:
        return int(t) in self._cue_times

    def _since_cue(self, t: int) -> int:
        t = int(t)
        last = 0
        for cue in self._cue_times:
            if cue <= t:
                last = max(last, cue)
        return t - last

    def _stretch_id_at(self, t: int) -> int:
        t = int(t)
        n = sum(1 for cue in self._cue_times if int(cue) <= t)
        return max(0, n - 1)

    def probe_label(self) -> Dict[str, Any]:
        """Host-only mode labels for the current observation. Not a signal."""
        t_now = int(self.t) - 1
        obs = self._last_obs
        cued = bool(self._last_cued)
        symbol = int(self._last_symbol)
        return {
            "t": t_now,
            "mode": str(self._last_mode),
            "symbol": symbol,
            "cued": cued,
            "since_cue": int(self._last_since_cue),
            "ambiguous": (not cued) and symbol in AMBIGUOUS,
            "stretch_id": self._stretch_id_at(t_now),
            "input": None
            if obs is None
            else obs.detach().cpu().flatten().clone(),
        }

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

    def _predicted_symbol(self, output: torch.Tensor) -> Optional[int]:
        payload = max(1, min(int(output.numel()), self.input_size) - 2)
        width = max(1, payload // 4)
        means: list[float] = []
        flat = output.flatten()
        for i in range(4):
            sl = flat[i * width : (i + 1) * width]
            means.append(float(sl.mean().item()) if sl.numel() else 0.0)
        if not means:
            return None
        return int(max(range(len(means)), key=lambda i: means[i]))

    def reset(self) -> torch.Tensor:
        self.t = 1
        self._done = False
        self.prediction_se.clear()
        self._eval_rows.clear()
        obs = self._obs_at(0)
        self._last_obs = obs
        self._last_symbol = self._symbol_at(0)
        self._last_mode = self._mode_at(0)
        self._last_cued = self._cued_at(0)
        self._last_since_cue = self._since_cue(0)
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
        self._last_since_cue = self._since_cue(idx)
        self.t += 1
        return obs

    def receive(self, output: torch.Tensor) -> list[EnvEvent]:
        if self._last_obs is None:
            return []
        t_now = int(self.t) - 1
        nxt = t_now + 1
        next_symbol = self._symbol_at(nxt)
        target = self._symbol_vec(next_symbol)
        n = min(output.numel(), target.numel())
        err = float(torch.mean((output[:n] - target[:n]) ** 2).item())
        self.prediction_se.append(err)
        pred = self._predicted_symbol(output)
        correct = pred is not None and int(pred) == int(next_symbol)
        since = int(self._last_since_cue)
        ambiguous = (not self._last_cued) and int(self._last_symbol) in AMBIGUOUS
        self._eval_rows.append(
            {
                "mse": err,
                "correct": float(correct),
                "ambiguous": bool(ambiguous),
                "cued": bool(self._last_cued),
                "since_cue": since,
                "symbol": int(self._last_symbol),
                "next_symbol": int(next_symbol),
            }
        )
        return [
            EnvEvent(
                kind="prediction_mismatch",
                data={
                    "mse": err,
                    "symbol": int(self._last_symbol),
                    "next_symbol": int(next_symbol),
                    "mode": self._last_mode,
                    "cued": bool(self._last_cued),
                    "since_cue": since,
                    "ambiguous": bool(ambiguous),
                    "correct": bool(correct),
                },
            )
        ]

    def metrics(self) -> Dict[str, float]:
        mse = sum(self.prediction_se) / max(1, len(self.prediction_se))
        tail = self.prediction_se[-max(1, len(self.prediction_se) // 4) :]
        out: Dict[str, float] = {
            "t": float(self.t),
            "prediction_mse": mse,
            "prediction_mse_tail": sum(tail) / max(1, len(tail)),
            "hold_min": float(self.hold_min),
            "hold_max": float(self.hold_max),
            "n_eval": float(len(self._eval_rows)),
            "one_action_per_step": float(bool(self.one_action_per_step)),
        }
        amb = [row for row in self._eval_rows if row["ambiguous"]]
        out["uncued_ambiguous_n"] = float(len(amb))
        if amb:
            out["uncued_ambiguous_mse"] = sum(float(r["mse"]) for r in amb) / len(amb)
            out["uncued_ambiguous_acc"] = sum(float(r["correct"]) for r in amb) / len(amb)
        else:
            out["uncued_ambiguous_mse"] = 0.0
            out["uncued_ambiguous_acc"] = 0.0
        for lag in MEMORY_LAGS:
            bucket = [row for row in self._eval_rows if int(row["since_cue"]) == int(lag)]
            out[f"memory_lag_{lag}_n"] = float(len(bucket))
            if bucket:
                out[f"memory_lag_{lag}_mse"] = sum(float(r["mse"]) for r in bucket) / len(bucket)
                out[f"memory_lag_{lag}_acc"] = sum(float(r["correct"]) for r in bucket) / len(
                    bucket
                )
            else:
                out[f"memory_lag_{lag}_mse"] = 0.0
                out[f"memory_lag_{lag}_acc"] = 0.0
        return out

    def dump_state(self) -> Dict[str, Any]:
        data = super().dump_state()
        data.update(
            {
                "length": int(self.length),
                "hold_min": int(self.hold_min),
                "hold_max": int(self.hold_max),
                "period": int(self.period),
                "modes": list(self._modes),
                "cue_times": sorted(int(x) for x in self._cue_times),
                "last_symbol": int(self._last_symbol),
                "last_mode": self._last_mode,
                "last_cued": bool(self._last_cued),
                "last_since_cue": int(self._last_since_cue),
                "last_obs": None
                if self._last_obs is None
                else self._last_obs.detach().cpu().clone(),
                "prediction_se": [float(x) for x in self.prediction_se],
                "eval_rows": list(self._eval_rows),
            }
        )
        return data

    def load_state(self, data: Dict[str, Any]) -> None:
        super().load_state(data)
        self.length = int(data.get("length", self.length))
        self.hold_min = int(data.get("hold_min", self.hold_min))
        self.hold_max = int(data.get("hold_max", self.hold_max))
        self.hold = self.hold_min
        self.period = int(data.get("period", self.period))
        if data.get("modes"):
            self._modes = [str(x) for x in data["modes"]]
        if data.get("cue_times") is not None:
            self._cue_times = {int(x) for x in data["cue_times"]}
        self._last_symbol = int(data.get("last_symbol", 0))
        self._last_mode = str(data.get("last_mode") or "A")
        self._last_cued = bool(data.get("last_cued", False))
        self._last_since_cue = int(data.get("last_since_cue", 0))
        obs = data.get("last_obs")
        self._last_obs = None if obs is None else torch.as_tensor(obs).flatten().to(dtype=torch.float32)
        self.prediction_se = [float(x) for x in (data.get("prediction_se") or [])]
        self._eval_rows = [dict(row) for row in (data.get("eval_rows") or [])]
