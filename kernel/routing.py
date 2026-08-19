"""Phase 2 routing config. Not a StrategyCore.

fixed — flood every outgoing internal edge
state — Output scores routes from H
prediction — Output scores routes from [H; P]
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RoutingConfig:
    mode: str = "fixed"
    lr_route: float = 1.0e-3
    threshold: float = 0.0

    @property
    def learned(self) -> bool:
        return self.mode in {"state", "prediction"}

    @property
    def uses_prediction(self) -> bool:
        return self.mode == "prediction"
