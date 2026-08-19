"""Continuous 2D reach. State and target are facts, not a reward.

The organism sees position and target. It emits a movement. The
environment steps the position and reports the new state plus
goal-relative progress s = ||e_t||^2 - ||e_{t+1}||^2 for the active
target. s belongs to that target; it is not a kernel utility.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from environments.base import EnvEvent, Environment


class ReachEnv(Environment):
    name = "reach"
    one_action_per_step = True

    def __init__(
        self,
        seed: int = 0,
        input_size: int = 100,
        length: int = 128,
        max_step: float = 0.1,
        reach_radius: float = 0.12,
        arena: float = 1.0,
        target_seed: Optional[int] = None,
    ) -> None:
        super().__init__(seed, input_size)
        self.length = int(length)
        self.max_step = float(max_step)
        self.reach_radius = float(reach_radius)
        self.arena = float(arena)
        self.target_seed = int(seed + 1_000_003 if target_seed is None else target_seed)
        self._pos_gen = torch.Generator().manual_seed(int(seed))
        self._tgt_gen = torch.Generator().manual_seed(self.target_seed)
        self.pos = torch.zeros(2)
        self.target = torch.zeros(2)
        self._actions = 0
        self.targets_presented = 0
        self.targets_reached = 0
        self.distances: list[float] = []
        self.progresses: list[float] = []
        self.reach_steps: list[int] = []
        self.efficiencies: list[float] = []
        self._steps_on_target = 0
        self._path_on_target = 0.0
        self._initial_dist = 0.0

    def reset(self) -> torch.Tensor:
        self.t = 0
        self._actions = 0
        self._done = False
        self.targets_presented = 0
        self.targets_reached = 0
        self.distances = []
        self.progresses = []
        self.reach_steps = []
        self.efficiencies = []
        self._pos_gen = torch.Generator().manual_seed(int(self.seed))
        self._tgt_gen = torch.Generator().manual_seed(self.target_seed)
        self.pos = self._sample(self._pos_gen)
        self._set_target()
        return self._encode()

    def observe(self) -> Optional[torch.Tensor]:
        if self._done or self._actions >= self.length:
            self._done = True
            return None
        return self._encode()

    def receive(self, output: torch.Tensor) -> list[EnvEvent]:
        action = self._action_from(output)
        old = self.pos.detach().clone()
        old_err = self.target - old
        old_d2 = float((old_err * old_err).sum().item())
        delta = action * self.max_step
        self.pos = torch.clamp(old + delta, -self.arena, self.arena)
        new_err = self.target - self.pos
        new_d2 = float((new_err * new_err).sum().item())
        dist = new_d2 ** 0.5
        progress = old_d2 - new_d2
        step_len = float(torch.linalg.vector_norm(self.pos - old).item())
        self._path_on_target += step_len
        self._steps_on_target += 1
        self._actions += 1
        self.t = self._actions
        self.distances.append(dist)
        self.progresses.append(progress)
        reached = dist <= self.reach_radius
        target_x = float(self.target[0])
        target_y = float(self.target[1])
        if reached:
            self.targets_reached += 1
            self.reach_steps.append(self._steps_on_target)
            if self._path_on_target > 1.0e-8:
                self.efficiencies.append(self._initial_dist / self._path_on_target)
            self._set_target()
        if self._actions >= self.length:
            self._done = True
        payload = self._encode()
        return [
            EnvEvent(
                kind="reach_outcome",
                payload=payload,
                data={
                    "progress": progress,
                    "distance": dist,
                    "reached": reached,
                    "pos_x": float(self.pos[0]),
                    "pos_y": float(self.pos[1]),
                    "target_x": target_x,
                    "target_y": target_y,
                },
            )
        ]

    def metrics(self) -> Dict[str, float]:
        n = max(1, len(self.distances))
        reached = max(1, len(self.reach_steps))
        return {
            "t": float(self.t),
            "distance": float(self.distances[-1] if self.distances else self._dist()),
            "mean_distance": float(sum(self.distances) / n) if self.distances else self._dist(),
            "targets_reached": float(self.targets_reached),
            "targets_presented": float(self.targets_presented),
            "reach_rate": self.targets_reached / max(1, self.targets_presented),
            "steps_per_reach": float(sum(self.reach_steps) / reached) if self.reach_steps else 0.0,
            "path_efficiency": (
                float(sum(self.efficiencies) / len(self.efficiencies)) if self.efficiencies else 0.0
            ),
            "mean_progress": float(sum(self.progresses) / n) if self.progresses else 0.0,
        }

    def _action_from(self, output: torch.Tensor) -> torch.Tensor:
        flat = output.detach().flatten().to(dtype=torch.float32)
        action = torch.zeros(2, dtype=torch.float32)
        n = min(2, int(flat.numel()))
        if n:
            action[:n] = torch.clamp(flat[:n], -1.0, 1.0)
        return action

    def _encode(self) -> torch.Tensor:
        vec = self._zeros()
        width = max(1, self.input_size // 4)
        values = (
            float(self.pos[0]),
            float(self.pos[1]),
            float(self.target[0]),
            float(self.target[1]),
        )
        for i, value in enumerate(values):
            vec[i * width : (i + 1) * width] = value
        return vec

    def _sample(self, gen: torch.Generator) -> torch.Tensor:
        return (torch.rand(2, generator=gen) * 2.0 - 1.0) * self.arena

    def _set_target(self) -> None:
        for _ in range(16):
            self.target = self._sample(self._tgt_gen)
            if self._dist() > self.reach_radius:
                break
        self.targets_presented += 1
        self._steps_on_target = 0
        self._path_on_target = 0.0
        self._initial_dist = self._dist()

    def _dist(self) -> float:
        err = self.target - self.pos
        return float(torch.linalg.vector_norm(err).item())
