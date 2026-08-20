"""Re-export construction config. Canonical definition lives in kernel.config."""

from kernel.config import (
    FeatureFlags,
    LearnableGeometryConfig,
    OrganismConfig,
    RadialTimescales,
    tiny_config,
)

__all__ = [
    "FeatureFlags",
    "LearnableGeometryConfig",
    "OrganismConfig",
    "RadialTimescales",
    "tiny_config",
]
