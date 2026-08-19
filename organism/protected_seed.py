"""Protected inner seed + bootstrap middle/outer fields.

Cores: three spheres of 100 points. Weights learnable; topology and
protected status immutable. Self-created modules cannot attach to them.
They interact through predefined gateway connections.

Middles: 200, 200, 500, 500 (max 10). Harmonic 200↔500 is illegal, so
middles of different sizes meet only through cores.

Outer: Input, Output/routing, Meta-0 (telemetry listener, not a Self).
"""

from __future__ import annotations

from kernel.kernel import Kernel
from kernel.permissions import Field, Origin
from kernel.sockets import (
    ENV_INPUT,
    ENV_OUTPUT,
    ENV_STATE,
    KERNEL_RESOURCES,
    KERNEL_TELEMETRY,
    KERNEL_TIMING,
    KERNEL_WORKBENCH,
    KERNEL_WORKBENCH_RESULT,
)
from organism.topology import directed, pair
from substrate.module import Module


def build_protected_seed(kernel: Kernel) -> dict[str, Module]:
    cfg = kernel.config
    cores = []
    for i, n in enumerate(cfg.core_sizes):
        cores.append(
            kernel.spawn_module(
                kind="sphere",
                n_points=n,
                field=Field.CORE,
                origin=Origin.PROTECTED_SEED,
                protected=True,
                name=f"Core-{i}",
            )
        )
    middles = []
    for i, n in enumerate(cfg.middle_sizes):
        middles.append(
            kernel.spawn_module(
                kind="sphere",
                n_points=n,
                field=Field.MIDDLE,
                origin=Origin.BOOTSTRAP,
                name=f"Middle-{i}",
            )
        )
    inp = kernel.spawn_module(
        kind="sphere",
        n_points=cfg.input_size,
        field=Field.OUTER,
        origin=Origin.BOOTSTRAP,
        anchor=True,
        name="Input",
    )
    out = kernel.spawn_module(
        kind="sphere",
        n_points=cfg.output_size,
        field=Field.OUTER,
        origin=Origin.BOOTSTRAP,
        anchor=True,
        name="Output",
    )
    meta = kernel.spawn_module(
        kind="sphere",
        n_points=cfg.meta_size,
        field=Field.OUTER,
        origin=Origin.BOOTSTRAP,
        name="Meta-0",
    )

    kernel.grant(inp, ENV_INPUT, KERNEL_TIMING)
    kernel.grant(
        out,
        ENV_OUTPUT,
        KERNEL_WORKBENCH,
        KERNEL_TIMING,
        KERNEL_WORKBENCH_RESULT,
        ENV_STATE,
    )
    kernel.grant(meta, KERNEL_TELEMETRY, KERNEL_RESOURCES, KERNEL_TIMING)

    # Protected core ring (frozen).
    if len(cores) >= 2:
        for a, b in zip(cores, cores[1:] + cores[:1]):
            pair(kernel, a, b, weight=0.2, frozen=True)

    # Gateways: each core talks to one 200-middle and one 500-middle when present.
    m200 = [m for m in middles if m.n_points == 200]
    m500 = [m for m in middles if m.n_points == 500]
    for i, core in enumerate(cores):
        if m200:
            pair(kernel, core, m200[i % len(m200)], weight=0.25, frozen=True)
        if m500:
            pair(kernel, core, m500[i % len(m500)], weight=0.2, frozen=True)

    # Same-size middle meshes (200↔500 is not Topology A).
    for group in (m200, m500):
        for i, a in enumerate(group):
            for b in group[i + 1 :]:
                pair(kernel, a, b, weight=0.15, frozen=False)

    # Input fans out to every middle; middles drain to output.
    # Output may route back into middles (bootstrap routing, not a permanent executive).
    for middle in middles:
        directed(kernel, inp, middle, weight=0.8, frozen=False)
        directed(kernel, middle, out, weight=0.8, frozen=False)
        directed(kernel, out, middle, weight=0.15, frozen=False)

    return {
        "cores": cores,
        "middles": middles,
        "input": inp,
        "output": out,
        "meta": meta,
    }
