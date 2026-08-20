"""Construction config and experimental-phase flags. Kernel-owned."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

from kernel.permissions import Field
from kernel.routing import RoutingConfig
from substrate.plasticity import PlasticityConfig
from substrate.sphere_geometry import (
    DEFAULT_KNN_RECOMPUTE_EVERY,
    DEFAULT_NEIGHBORS,
    EXACT_KNN_V1,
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
    # Blueprint upgrade. Defaults off: Local-P0/P1 stay the local-sphere baseline.
    radial_timescales: bool = False
    learnable_geometry: bool = False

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
class RadialTimescales:
    """Field-dependent leak and plasticity rates. Used only when flagged.

    CORE structure changes slowly. MIDDLE is the configured rate (durable).
    OUTER overwrites and learns faster (current context). PROGRAM uses MIDDLE.
    Scales multiply `OrganismConfig.leak` and plasticity *learning* rates
    (`lr_pred`, `lr_hebb`, …). They do not replace `lr_pred`, and they do
    not scale `hebb_decay` (that would make the decay term ~s²).
    """

    core_leak_scale: float = 0.25
    middle_leak_scale: float = 1.0
    outer_leak_scale: float = 2.0
    core_lr_scale: float = 0.1
    middle_lr_scale: float = 1.0
    outer_lr_scale: float = 4.0

    def leak_scale(self, field: Field) -> float:
        if field is Field.CORE:
            return float(self.core_leak_scale)
        if field is Field.OUTER:
            return float(self.outer_leak_scale)
        return float(self.middle_leak_scale)

    def lr_scale(self, field: Field) -> float:
        if field is Field.CORE:
            return float(self.core_lr_scale)
        if field is Field.OUTER:
            return float(self.outer_lr_scale)
        return float(self.middle_lr_scale)


@dataclass
class LearnableGeometryConfig:
    """Slow local motion of sphere *surface* coordinates. Used only when flagged.

    This is angular reorganization on the unit sphere, not learnable radial
    depth. Topology rebuild uses exact_knn_v1 (temporary N×N similarity)
    every `knn_recompute_every` geometry steps, not every activation.
    """

    lr_geom: float = 1.0e-4
    knn_recompute_every: int = DEFAULT_KNN_RECOMPUTE_EVERY
    knn_algorithm: str = EXACT_KNN_V1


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
    radial: RadialTimescales = field(default_factory=RadialTimescales)
    geometry: LearnableGeometryConfig = field(default_factory=LearnableGeometryConfig)

    def __post_init__(self) -> None:
        # routing.mode is the source of truth; keep the stage flag aligned.
        self.flags.learned_routing = self.routing.learned

    def resolved_plasticity(self) -> PlasticityConfig:
        cfg = PlasticityConfig(**self.plasticity.__dict__)
        cfg.enabled = bool(self.flags.plasticity)
        return cfg

    def leak_for(self, field: Field) -> float:
        leak = float(self.leak)
        if not self.flags.radial_timescales:
            return leak
        scaled = leak * self.radial.leak_scale(field)
        return min(1.0, max(0.0, scaled))

    def resolved_plasticity_for(self, field: Field) -> PlasticityConfig:
        cfg = self.resolved_plasticity()
        if not self.flags.radial_timescales:
            return cfg
        scale = self.radial.lr_scale(field)
        cfg.lr_pred *= scale
        cfg.lr_r *= scale
        cfg.lr_recon *= scale
        cfg.lr_hebb *= scale
        cfg.homeostatic_rate *= scale
        cfg.lr_goal_actuator *= scale
        return cfg

    def geometry_lr_for(self, field: Field) -> float:
        if not self.flags.learnable_geometry:
            return 0.0
        lr = float(self.geometry.lr_geom)
        if self.flags.radial_timescales:
            lr *= self.radial.lr_scale(field)
        return lr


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
