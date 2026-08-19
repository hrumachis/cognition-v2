"""Initial topology helpers. Harmonic Topology A only."""

from __future__ import annotations

from typing import Iterable, Tuple

from kernel.kernel import Kernel
from substrate.module import Module


def pair(kernel: Kernel, a: Module, b: Module, weight: float, frozen: bool) -> None:
    """Install both directed edges A→B and B→A with independent weights."""
    kernel.connect(a, b, weight=weight, frozen=frozen, initial=True)
    kernel.connect(b, a, weight=weight, frozen=frozen, initial=True)


def directed(
    kernel: Kernel, a: Module, b: Module, weight: float, frozen: bool = False
) -> None:
    kernel.connect(a, b, weight=weight, frozen=frozen, initial=True)


def mesh(kernel: Kernel, modules: Iterable[Module], weight: float, frozen: bool) -> None:
    mods = list(modules)
    for i, a in enumerate(mods):
        for b in mods[i + 1 :]:
            pair(kernel, a, b, weight, frozen)
