"""A task that is cheaper with extra structure.

Phase 4 compares organisms that may CREATE/CONNECT against a frozen
topology control. The environment itself does not grant a reward; it
only reports task outcome and compute consumed (measured externally).
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from environments.base import EnvEvent, Environment


class ConstructionEnv(Environment):
    name = "construction"

    def __init__(
        self,
        seed: int = 0,
        input_size: int = 100,
        n_bits: int = 4,
        length: int = 32,
    ) -> None:
        super().__init__(seed, input_size)
        self.n_bits = n_bits
        self.length = length
        g = torch.Generator().manual_seed(seed)
        self.bits = torch.randint(0, 2, (length, n_bits), generator=g)
        self._emitted = 0
        self.parity_hits = 0
        self.seen = 0

    def reset(self) -> torch.Tensor:
        self.t = 0
        self._emitted = 0
        self._done = False
        self.parity_hits = 0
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

    def _obs_at(self, t: int) -> torch.Tensor:
        vec = self._zeros()
        bits = self.bits[t]
        width = max(1, self.input_size // (self.n_bits + 1))
        for i, bit in enumerate(bits):
            if int(bit.item()) == 1:
                vec[i * width : (i + 1) * width] = 1.0
        return vec

    def receive(self, output: torch.Tensor) -> list[EnvEvent]:
        t = max(0, self._emitted - 1)
        parity = int(self.bits[t].sum().item()) % 2
        score = float(output[: max(1, output.numel() // 4)].mean().item())
        pred = 1 if score > 0 else 0
        self.seen += 1
        hit = pred == parity
        if hit:
            self.parity_hits += 1
        # Organism-visible fact is the actual parity target after the answer,
        # not a hit/reward scalar. Experimenter metrics still use hit.
        vec = self._zeros()
        width = max(1, self.input_size // (self.n_bits + 1))
        vec[:width] = 1.0 if parity else -1.0
        return [
            EnvEvent(
                kind="task_outcome",
                payload=vec,
                data={"parity": parity, "hit": hit},
            )
        ]

    def metrics(self) -> Dict[str, float]:
        return {
            "t": float(self.t),
            "parity_accuracy": self.parity_hits / max(1, self.seen),
        }
