"""Kernel-owned failure types. Modules never catch these to alter physics."""

from __future__ import annotations


class CognitionError(Exception):
    """Base error for substrate and kernel violations."""


class ProvenanceError(CognitionError):
    """A module attempted to forge or rewrite kernel-stamped signal fields."""


class PermissionDenied(CognitionError):
    """A Workbench or socket operation is forbidden by the permission layer."""


class ProtectedViolation(CognitionError):
    """An operation would mutate protected-seed existence or topology."""


class HarmonicViolation(CognitionError):
    """A proposed connection does not satisfy Topology A (integer ratio 1..10)."""


class NumericalSafetyError(CognitionError):
    """A payload or state is non-finite or exceeds safety bounds."""


class FeatureDisabled(CognitionError):
    """An operation is implemented but gated off for the current experimental phase."""


class IsolationError(CognitionError):
    """A module attempted to reach another module's private state."""


class ResourceLimit(CognitionError):
    """A hard resource bound (queue, modules, emissions) would be exceeded."""


class SubstrateMismatch(CognitionError):
    """Checkpoint substrate revision does not match the running kernel."""


class ResumeMismatch(CognitionError):
    """Experiment resume metadata does not match the current runtime."""
