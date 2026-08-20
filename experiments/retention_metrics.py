"""Host-side retention r diagnostics. Not a faculty.

Compares an initial snapshot of per-point r to the current organism.
Reads tensors only. Does not write state, consume RNG, or enter hashes.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import torch

from kernel.permissions import Field
from organism import Organism
from substrate.sphere import NeuralSphere

R_CHANGE_EPS = 1.0e-4
R_BOUND_EPS = 1.0e-6
FIELDS = (Field.CORE, Field.MIDDLE, Field.OUTER)


def snapshot_r(organism: Organism) -> Dict[int, torch.Tensor]:
    """CPU clone of each module's r. Call before learning or resume restore."""
    out: Dict[int, torch.Tensor] = {}
    for module in organism.kernel.registry:
        r = getattr(module, "r", None)
        if r is None:
            continue
        out[int(module.id)] = r.detach().cpu().flatten().clone()
    return out


def r_change_report(
    organism: Organism,
    initial: Optional[Mapping[int, torch.Tensor]] = None,
    *,
    eps: float = R_CHANGE_EPS,
    bound_eps: float = R_BOUND_EPS,
) -> Dict[str, Any]:
    """Nested per-field and per-module r_initial / r_final / Δr summaries."""
    init = {int(k): v for k, v in (initial or {}).items()}
    fields: Dict[str, Dict[str, float]] = {}
    modules: Dict[str, Dict[str, float]] = {}
    all_final: list[torch.Tensor] = []
    all_initial: list[torch.Tensor] = []
    for field in FIELDS:
        f_final: list[torch.Tensor] = []
        f_initial: list[torch.Tensor] = []
        for module in organism.kernel.registry:
            if not isinstance(module, NeuralSphere) or module.field is not field:
                continue
            r = getattr(module, "r", None)
            if r is None:
                continue
            final = r.detach().cpu().flatten()
            start = init.get(int(module.id))
            aligned = _aligned_initial(start, final)
            group = _pair_stats(final, aligned, eps=eps, bound_eps=bound_eps)
            modules[module.name] = group
            f_final.append(final)
            all_final.append(final)
            if aligned is not None:
                f_initial.append(aligned)
                all_initial.append(aligned)
        fields[field.value] = _pair_stats(
            _cat(f_final),
            _cat(f_initial) if f_initial else None,
            eps=eps,
            bound_eps=bound_eps,
        )
    return {
        "eps": float(eps),
        "bound_eps": float(bound_eps),
        "has_initial": bool(init),
        "all": _pair_stats(
            _cat(all_final),
            _cat(all_initial) if all_initial else None,
            eps=eps,
            bound_eps=bound_eps,
        ),
        "fields": fields,
        "modules": modules,
    }


def r_change_metrics(
    organism: Organism,
    initial: Optional[Mapping[int, torch.Tensor]] = None,
    *,
    eps: float = R_CHANGE_EPS,
    bound_eps: float = R_BOUND_EPS,
) -> Dict[str, float]:
    """Flat field-level keys for report['metrics'] / inspect-run."""
    report = r_change_report(organism, initial, eps=eps, bound_eps=bound_eps)
    out: Dict[str, float] = {
        "r_change_eps": float(eps),
        "r_bound_eps": float(bound_eps),
        "r_has_initial": 1.0 if report["has_initial"] else 0.0,
    }
    out.update(_flatten("all", report["all"]))
    for field_name, group in report["fields"].items():
        out.update(_flatten(field_name, group))
    return out


def _aligned_initial(
    start: Optional[torch.Tensor], final: torch.Tensor
) -> Optional[torch.Tensor]:
    if start is None:
        return None
    vec = torch.as_tensor(start).detach().cpu().flatten()
    if int(vec.numel()) != int(final.numel()):
        return None
    return vec


def _cat(parts: list[torch.Tensor]) -> torch.Tensor:
    if not parts:
        return torch.zeros(0, dtype=torch.float64)
    return torch.cat([p.flatten().to(dtype=torch.float64) for p in parts])


def _pair_stats(
    final: torch.Tensor,
    initial: Optional[torch.Tensor],
    *,
    eps: float,
    bound_eps: float,
) -> Dict[str, float]:
    fv = torch.as_tensor(final).detach().flatten().to(dtype=torch.float64).cpu()
    out = _named_stats("final", fv)
    n = int(fv.numel())
    out["n"] = float(n)
    if n == 0:
        out["frac_bound0"] = 0.0
        out["frac_bound1"] = 0.0
    else:
        out["frac_bound0"] = float((fv <= float(bound_eps)).to(torch.float64).mean().item())
        out["frac_bound1"] = float(
            (fv >= (1.0 - float(bound_eps))).to(torch.float64).mean().item()
        )
    if initial is None or int(torch.as_tensor(initial).numel()) != n:
        return out
    iv = torch.as_tensor(initial).detach().flatten().to(dtype=torch.float64).cpu()
    out.update(_named_stats("initial", iv))
    delta = fv - iv
    out.update(_named_stats("delta", delta))
    out["delta_abs_mean"] = float(delta.abs().mean().item()) if n else 0.0
    out["frac_changed"] = (
        float((delta.abs() > float(eps)).to(torch.float64).mean().item()) if n else 0.0
    )
    return out


def _named_stats(prefix: str, vec: torch.Tensor) -> Dict[str, float]:
    v = torch.as_tensor(vec).detach().flatten().to(dtype=torch.float64).cpu()
    if v.numel() == 0:
        return {
            f"{prefix}_mean": 0.0,
            f"{prefix}_std": 0.0,
            f"{prefix}_min": 0.0,
            f"{prefix}_max": 0.0,
        }
    return {
        f"{prefix}_mean": float(v.mean().item()),
        f"{prefix}_std": float(v.std(unbiased=False).item()),
        f"{prefix}_min": float(v.min().item()),
        f"{prefix}_max": float(v.max().item()),
    }


def _flatten(prefix: str, group: Mapping[str, float]) -> Dict[str, float]:
    return {f"{prefix}_r_{key}": float(value) for key, value in group.items()}
