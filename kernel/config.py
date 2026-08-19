"""Construction config and experimental-phase flags. Kernel-owned."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

from kernel.routing import RoutingConfig
from substrate.plasticity import PlasticityConfig
from substrate.sphere_geometry import (
    DEFAULT_NEIGHBORS,
    GEOMETRY_FIBONACCI_V1,
    SUBSTRATE_LOCAL_V1,
)


@dataclass
class FeatureFlags:
    """Stage-gated capabilities. Do not enable everything on day one."""

    plasticity: bool = False
    learned_routing: bool = False
    workbench_create: bool = False
    workbench_connect: bool = False
    workbench_clone: bool = False
    workbench_retire: bool = False
    workbench_resize: bool = False
    workbench_compose: bool = False
    program_modules: bool = False
    evolvable_plasticity: bool = False

    @property
    def workbench_active(self) -> bool:
        """Any structural Workbench flag. INSPECT is always implemented."""
        return any(
            (
                self.workbench_create,
                self.workbench_connect,
                self.workbench_clone,
                self.workbench_retire,
                self.workbench_resize,
                self.workbench_compose,
            )
        )


@dataclass
class OrganismConfig:
    seed: int = 0
    device: str = "cpu"
    dtype: str = "float32"
    core_sizes: Tuple[int, ...] = (100, 100, 100)
    middle_sizes: Tuple[int, ...] = (200, 200, 500, 500)
    input_size: int = 100
    output_size: int = 100
    meta_size: int = 100
    max_middle: int = 10
    max_modules: int = 48
    max_module_points: int = 1000
    max_queue: int = 4096
    max_emissions_per_activation: int = 64
    emission_threshold: float = 1.0e-7
    drop_payload_eps: float = 1.0e-6
    leak: float = 0.4
    spectral_radius: float = 0.9
    telemetry_period: int = 8
    sphere_neighbors: int = DEFAULT_NEIGHBORS
    sphere_geometry: str = GEOMETRY_FIBONACCI_V1
    substrate_revision: str = SUBSTRATE_LOCAL_V1
    flags: FeatureFlags = field(default_factory=FeatureFlags)
    plasticity: PlasticityConfig = field(default_factory=PlasticityConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)

    def __post_init__(self) -> None:
        # routing.mode is the source of truth; keep the stage flag aligned.
        self.flags.learned_routing = self.routing.learned

    def resolved_plasticity(self) -> PlasticityConfig:
        cfg = PlasticityConfig(**self.plasticity.__dict__)
        cfg.enabled = bool(self.flags.plasticity)
        return cfg


def tiny_config(seed: int = 0, **updates) -> OrganismConfig:
    """Small harmonic-legal organism for tests. Ratios: 4↔8=2, 4↔20=5."""
    kwargs = dict(
        seed=seed,
        core_sizes=(4, 4, 4),
        middle_sizes=(8, 8, 20, 20),
        input_size=4,
        output_size=4,
        meta_size=4,
        telemetry_period=10_000,
        max_modules=32,
    )
    kwargs.update(updates)
    return OrganismConfig(**kwargs)
