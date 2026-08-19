"""Re-export construction config. Canonical definition lives in kernel.config."""

from kernel.config import FeatureFlags, OrganismConfig, tiny_config

__all__ = ["FeatureFlags", "OrganismConfig", "tiny_config"]
