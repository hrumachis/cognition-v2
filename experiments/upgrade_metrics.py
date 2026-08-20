"""Measurement helpers for the B/R/G upgrade compare. Not a faculty.

Saturation, impulse decay, and geometry rebuild stats. They do not change
leak, lr_pred, or topology physics.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import torch

from kernel.permissions import Field
from organism import Organism
from substrate.sphere import NeuralSphere
from substrate.sphere_geometry import (
    geometry_spread_metrics,
    mean_cosine_displacement,
    neighbor_identity_turnover,
)

SATURATION_ABS = 0.99
IMPULSE_PROBE_STEPS = 32
FIELDS = (Field.CORE, Field.MIDDLE, Field.OUTER)


def saturation_frac(H: torch.Tensor, threshold: float = SATURATION_ABS) -> float:
    """Fraction of points with |H_i| ≥ threshold. Clipping boundary detector."""
    if H.numel() == 0:
        return 0.0
    return float((H.abs() >= float(threshold)).to(torch.float64).mean().item())


def field_activity(organism: Organism) -> Dict[str, float]:
    """Per-field |H| and saturation. Snapshot of current state."""
    extras: Dict[str, float] = {}
    for field in FIELDS:
        abs_h: List[float] = []
        sats: List[float] = []
        leaks: List[float] = []
        for module in organism.kernel.registry:
            if not isinstance(module, NeuralSphere) or module.field is not field:
                continue
            abs_h.append(float(module.H.abs().mean().item()))
            sats.append(saturation_frac(module.H))
            leaks.append(float(module.leak))
        extras[f"{field.value}_absH"] = _mean(abs_h)
        extras[f"{field.value}_saturation_frac"] = _mean(sats)
        extras[f"{field.value}_leak"] = _mean(leaks)
    return extras


def geometry_rebuild_summary(organism: Organism) -> Dict[str, float]:
    """Aggregate per-rebuild churn, cumulative turnover, spread, displacement."""
    churn: List[float] = []
    last_cumul: List[float] = []
    last_conc: List[float] = []
    all_conc: List[float] = []
    last_disp: List[float] = []
    last_nn: List[float] = []
    rebuilds = 0
    end_turn: List[float] = []
    for module in organism.kernel.registry:
        if not isinstance(module, NeuralSphere):
            continue
        rebuilds += int(getattr(module, "_knn_rebuilds", 0))
        churn.extend(list(getattr(module, "_geom_churn", []) or []))
        cumul = list(getattr(module, "_geom_cumul", []) or [])
        conc = list(getattr(module, "_geom_concentration", []) or [])
        disp = list(getattr(module, "_geom_displacement", []) or [])
        nn = list(getattr(module, "_geom_nn_cosine", []) or [])
        all_conc.extend(conc)
        if cumul:
            last_cumul.append(float(cumul[-1]))
        if conc:
            last_conc.append(float(conc[-1]))
        if disp:
            last_disp.append(float(disp[-1]))
        if nn:
            last_nn.append(float(nn[-1]))
        origin_nb = getattr(module, "_geom_neighbors0", None)
        if origin_nb is not None:
            end_turn.append(neighbor_identity_turnover(origin_nb, module.neighbors))
        origin_xy = getattr(module, "_geom_coords0", None)
        if origin_xy is not None and not disp:
            last_disp.append(mean_cosine_displacement(module.coords, origin_xy))
        if not conc:
            spread = geometry_spread_metrics(module.coords, module.neighbors)
            last_conc.append(float(spread["concentration"]))
            last_nn.append(float(spread["mean_nn_cosine"]))
    return {
        "knn_rebuilds": float(rebuilds),
        "churn_mean": _mean(churn),
        "turnover_cumul": _mean(last_cumul) if last_cumul else _mean(end_turn),
        "turnover": _mean(end_turn),
        "geom_concentration": _mean(last_conc),
        "geom_concentration_mean": _mean(all_conc) if all_conc else _mean(last_conc),
        "geom_displacement": _mean(last_disp),
        "geom_nn_cosine": _mean(last_nn),
    }


def impulse_decay_probe(
    organism: Organism,
    *,
    steps: int = IMPULSE_PROBE_STEPS,
    inner: int = 1,
) -> Dict[str, Any]:
    """After training: one standardized impulse, then zero input, field decay.

    Plasticity and geometry motion are frozen for the probe, then restored.
    Does not tune leak. Measurement, not a reward.
    """
    saved = _freeze_learning(organism)
    try:
        n = organism.input_module.n_points
        impulse = torch.zeros(n, device=organism.kernel.device, dtype=organism.kernel.dtype)
        impulse[0] = 1.0
        organism.inject(impulse)
        organism.run_ticks(max(1, int(inner)))
        curves = {field.value: [] for field in FIELDS}
        sats = {field.value: [] for field in FIELDS}
        _append_field_curves(organism, curves, sats)
        zeros = torch.zeros_like(impulse)
        for _ in range(max(0, int(steps))):
            organism.inject(zeros)
            organism.run_ticks(1)
            _append_field_curves(organism, curves, sats)
    finally:
        _restore_learning(saved)
    out: Dict[str, Any] = {"impulse_probe_steps": int(steps)}
    for field in FIELDS:
        name = field.value
        series = curves[name]
        sat_series = sats[name]
        out[f"{name}_decay_absH"] = series
        out[f"{name}_decay_saturation_frac"] = sat_series
        out[f"{name}_decay_half_life"] = half_life(series)
        out[f"{name}_decay_halved"] = 1.0 if _halved(series) else 0.0
        out[f"{name}_impulse_absH0"] = float(series[0]) if series else 0.0
        out[f"{name}_impulse_absH_end"] = float(series[-1]) if series else 0.0
        out[f"{name}_impulse_sat0"] = float(sat_series[0]) if sat_series else 0.0
        out[f"{name}_impulse_sat_end"] = float(sat_series[-1]) if sat_series else 0.0
    return out


def impulse_decay_scalars(probe: Dict[str, Any]) -> Dict[str, float]:
    """CSV-safe scalars from an impulse probe (no curves)."""
    keys = (
        "decay_half_life",
        "decay_halved",
        "impulse_absH0",
        "impulse_absH_end",
        "impulse_sat0",
        "impulse_sat_end",
    )
    out: Dict[str, float] = {}
    for field in FIELDS:
        for key in keys:
            name = f"{field.value}_{key}"
            out[name] = float(probe.get(name) or 0.0)
    return out


def half_life(series: Sequence[float]) -> float:
    """First index at which the series is ≤ half of series[0]. Censored → len-1."""
    if not series:
        return 0.0
    start = float(series[0])
    if start <= 0.0:
        return 0.0
    thresh = 0.5 * start
    for i, value in enumerate(series):
        if float(value) <= thresh:
            return float(i)
    return float(len(series) - 1)


def _halved(series: Sequence[float]) -> bool:
    if not series:
        return False
    start = float(series[0])
    if start <= 0.0:
        return True
    return float(series[-1]) <= 0.5 * start


def _append_field_curves(
    organism: Organism,
    curves: Dict[str, List[float]],
    sats: Dict[str, List[float]],
) -> None:
    snap = field_activity(organism)
    for field in FIELDS:
        name = field.value
        curves[name].append(float(snap[f"{name}_absH"]))
        sats[name].append(float(snap[f"{name}_saturation_frac"]))


def _freeze_learning(organism: Organism) -> List[Tuple[NeuralSphere, bool, float]]:
    saved: List[Tuple[NeuralSphere, bool, float]] = []
    for module in organism.kernel.registry:
        if not isinstance(module, NeuralSphere):
            continue
        saved.append(
            (module, bool(module._plasticity.config.enabled), float(module.lr_geom))
        )
        module._plasticity.config.enabled = False
        module.lr_geom = 0.0
    return saved


def _restore_learning(saved: List[Tuple[NeuralSphere, bool, float]]) -> None:
    for module, enabled, lr_geom in saved:
        module._plasticity.config.enabled = enabled
        module.lr_geom = lr_geom


def _mean(values: Any) -> float:
    vals = [float(v) for v in values]
    return float(sum(vals) / len(vals)) if vals else 0.0
