from kernel.errors import (
    CognitionError,
    FeatureDisabled,
    HarmonicViolation,
    PermissionDenied,
    ProtectedViolation,
)
from kernel.signal import KERNEL_MODULE_ID, EmissionRequest, Signal

__all__ = [
    "CognitionError",
    "EmissionRequest",
    "FeatureDisabled",
    "HarmonicViolation",
    "KERNEL_MODULE_ID",
    "PermissionDenied",
    "ProtectedViolation",
    "Signal",
]


def __getattr__(name: str):
    if name == "Kernel":
        from kernel.kernel import Kernel

        return Kernel
    if name in {"Workbench", "WorkbenchResult"}:
        from kernel.workbench import Workbench, WorkbenchResult

        return {"Workbench": Workbench, "WorkbenchResult": WorkbenchResult}[name]
    raise AttributeError(name)
