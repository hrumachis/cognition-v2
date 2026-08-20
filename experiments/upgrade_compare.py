"""Upgrade arms: baseline vs radial-only vs geometry-only.

Do not enable both new flags on one arm. lr_pred stays 0.001.
"""

from __future__ import annotations

import copy
import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from environments import make_environment
from experiments.local_p1_confirm import WINDOWS, simulate_windowed, window_means
from experiments.report import write_run
from experiments.upgrade_metrics import (
    field_activity,
    geometry_rebuild_summary,
    impulse_decay_probe,
    impulse_decay_scalars,
)
from main import config_from_protocol, load_protocol
from organism import Organism
from storage.hashing import complete_state_hash, protocol_hash, source_hash

CONFIRM_SEEDS = [1, 2, 3, 4, 5, 11, 21, 42, 73, 101]
LR_PRED = 0.001
ARMS = (
    {"name": "B", "path": Path("experiments") / "v2-008-B.yaml"},
    {"name": "R", "path": Path("experiments") / "v2-008-R.yaml"},
    {"name": "G", "path": Path("experiments") / "v2-008-G.yaml"},
)


def run_comparison(
    seeds: Optional[Sequence[int]] = None,
    ticks: Optional[int] = None,
    live: bool = False,
    every: int = 50,
    verbose: bool = False,
) -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_root = Path("experiments") / "runs" / f"upgrade-compare-{stamp}"
    out_root.mkdir(parents=True, exist_ok=True)
    src_hash = source_hash()
    templates = {arm["name"]: load_protocol(arm["path"]) for arm in ARMS}
    seed_list = list(seeds or CONFIRM_SEEDS)
    online_rows: List[Dict[str, Any]] = []
    window_rows: List[Dict[str, Any]] = []
    for seed in seed_list:
        pair: Dict[str, Any] = {"seed": seed}
        for arm in ARMS:
            name = arm["name"]
            report, windows, extras = _execute(
                templates[name],
                seed=seed,
                name=f"upg-{seed}-{name}",
                out_dir=out_root / "online" / f"{seed}-{name}",
                source=src_hash,
                protocol_path=arm["path"],
                ticks=ticks,
                live=live,
                every=every,
                verbose=verbose,
                arm=name,
            )
            pair.update(_arm_fields(name, report, extras))
            window_rows.append({"seed": seed, "arm": name, **windows})
        pair["delta_R"] = _delta(float(pair["mse_B"]), float(pair["mse_R"]))
        pair["delta_G"] = _delta(float(pair["mse_B"]), float(pair["mse_G"]))
        online_rows.append(pair)
        print(
            json.dumps(
                {
                    "seed": seed,
                    "mse_B": pair["mse_B"],
                    "mse_R": pair["mse_R"],
                    "mse_G": pair["mse_G"],
                    "delta_R": pair["delta_R"],
                    "delta_G": pair["delta_G"],
                    "turnover_G": pair.get("turnover_G"),
                    "churn_mean_G": pair.get("churn_mean_G"),
                    "core_absH_R": pair.get("core_absH_R"),
                    "outer_absH_R": pair.get("outer_absH_R"),
                    "core_saturation_frac_R": pair.get("core_saturation_frac_R"),
                    "outer_saturation_frac_R": pair.get("outer_saturation_frac_R"),
                }
            )
        )

    summary = {
        "lr_pred": LR_PRED,
        "seeds": seed_list,
        "ticks": ticks,
        "n_pairs": len(online_rows),
        "mean_delta_R": _mean(r["delta_R"] for r in online_rows),
        "mean_delta_G": _mean(r["delta_G"] for r in online_rows),
        "positive_R": sum(1 for r in online_rows if r["delta_R"] > 0),
        "positive_G": sum(1 for r in online_rows if r["delta_G"] > 0),
        "mean_mse_B": _mean(r["mse_B"] for r in online_rows),
        "mean_mse_R": _mean(r["mse_R"] for r in online_rows),
        "mean_mse_G": _mean(r["mse_G"] for r in online_rows),
        "mean_turnover_B": _mean(r["turnover_B"] for r in online_rows),
        "mean_turnover_G": _mean(r["turnover_G"] for r in online_rows),
        "mean_churn_mean_G": _mean(r["churn_mean_G"] for r in online_rows),
        "mean_core_saturation_frac_B": _mean(r["core_saturation_frac_B"] for r in online_rows),
        "mean_core_saturation_frac_R": _mean(r["core_saturation_frac_R"] for r in online_rows),
        "mean_outer_saturation_frac_R": _mean(r["outer_saturation_frac_R"] for r in online_rows),
        "source_hash": src_hash,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "question": (
            "Does a heterogeneous timescale prior produce better useful "
            "computation without CORE saturation, and does surface geometry "
            "reorganize (churn/spread) rather than sit still? "
            "Different τ by field is imposed, not a discovery."
        ),
        "method": (
            "matched B/R/G on local-sphere-v1; same seed/stream; "
            "lr_pred=0.001; B flags off; R radial_timescales only; "
            "G learnable_geometry only; exact_knn_v1 periodic; "
            "saturation_frac |H|>=0.99; impulse-decay probe after training; "
            "per-rebuild geometry churn"
        ),
        "not_confirmed": True,
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv(out_root / "online.csv", online_rows)
    _write_csv(out_root / "windows.csv", window_rows)
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_root}")
    return 0


def _execute(
    template: Dict[str, Any],
    *,
    seed: int,
    name: str,
    out_dir: Path,
    source: str,
    protocol_path: Path,
    ticks: Optional[int] = None,
    live: bool = False,
    every: int = 50,
    verbose: bool = False,
    arm: str = "",
) -> tuple[Dict[str, Any], Dict[str, float], Dict[str, float]]:
    spec = copy.deepcopy(template)
    spec["seed"] = seed
    spec["name"] = name
    spec.setdefault("plasticity", {})
    spec["plasticity"]["lr_pred"] = LR_PRED
    spec["plasticity"]["lr_r"] = 0
    spec["plasticity"]["lr_recon"] = 0
    spec["plasticity"]["lr_hebb"] = 0
    spec["plasticity"]["homeostatic_rate"] = 0
    spec.setdefault("features", {})
    spec["features"]["plasticity"] = True
    cfg = config_from_protocol(spec)
    organism = Organism(cfg)
    env_spec = dict(spec.get("environment") or {})
    env_type = env_spec.pop("type", "signal_prediction")
    env = make_environment(
        env_type,
        seed=seed,
        input_size=cfg.input_size,
        **env_spec,
    )
    n_ticks = int(ticks if ticks is not None else spec.get("ticks", 20000))
    inner = int(spec.get("inner_ticks", 6))
    start_hash = complete_state_hash(organism.kernel)
    sat_series = {"core": [], "middle": [], "outer": []}

    def _on_step(org: Organism, _step: int) -> None:
        snap = field_activity(org)
        for field_name in sat_series:
            sat_series[field_name].append(float(snap[f"{field_name}_saturation_frac"]))

    monitor = None
    if live:
        from experiments.live_monitor import LiveMonitor

        monitor = LiveMonitor(
            enabled=True,
            every=every,
            verbose=verbose,
            seed=seed,
            arm=arm or name,
        )
    metrics_rows, step_mses = simulate_windowed(
        organism, env, n_ticks, inner, on_step=_on_step, live=monitor
    )
    extras = _field_extras(organism, sat_series)
    report = write_run(
        out_dir=out_dir,
        protocol_path=protocol_path,
        spec=spec,
        organism=organism,
        env=env,
        start_hash=start_hash,
        metrics_rows=metrics_rows,
        run_source_hash=source,
        run_protocol_hash=protocol_hash(spec),
        write_checkpoint=False,
    )
    probe = impulse_decay_probe(organism)
    (out_dir / "impulse_decay.json").write_text(
        json.dumps(probe, indent=2), encoding="utf-8"
    )
    extras.update(impulse_decay_scalars(probe))
    windows = window_means(step_mses, WINDOWS)
    report["metrics"].update(windows)
    report["metrics"].update(extras)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report, windows, extras


def _field_extras(
    organism: Organism, sat_series: Dict[str, List[float]]
) -> Dict[str, float]:
    extras = field_activity(organism)
    extras.update(geometry_rebuild_summary(organism))
    for field_name, series in sat_series.items():
        extras[f"{field_name}_saturation_frac_mean"] = _mean(series)
    return extras


def _arm_fields(name: str, report: Dict[str, Any], extras: Dict[str, float]) -> Dict[str, Any]:
    metrics = report.get("metrics") or {}
    keys = (
        "turnover",
        "churn_mean",
        "turnover_cumul",
        "geom_concentration",
        "geom_displacement",
        "geom_nn_cosine",
        "core_absH",
        "middle_absH",
        "outer_absH",
        "core_saturation_frac",
        "middle_saturation_frac",
        "outer_saturation_frac",
        "core_saturation_frac_mean",
        "outer_saturation_frac_mean",
        "core_leak",
        "outer_leak",
        "core_decay_half_life",
        "outer_decay_half_life",
        "core_impulse_sat0",
    )
    out = {
        f"mse_{name}": float(metrics.get("internal_prediction_mse") or 0.0),
        f"mse_tail_{name}": float(metrics.get("internal_prediction_mse_tail") or 0.0),
    }
    for key in keys:
        out[f"{key}_{name}"] = float(extras.get(key) or 0.0)
    return out


def _delta(mse_b: float, mse_arm: float) -> float:
    if mse_b == 0.0:
        return 0.0
    return (mse_b - mse_arm) / mse_b


def _mean(values: Any) -> float:
    vals = [float(v) for v in values]
    return float(sum(vals) / len(vals)) if vals else 0.0


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    keys = sorted({k for row in rows for k in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
