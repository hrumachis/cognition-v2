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
from kernel.permissions import Field
from main import config_from_protocol, load_protocol
from organism import Organism
from storage.hashing import complete_state_hash, protocol_hash, source_hash
from substrate.sphere import NeuralSphere
from substrate.sphere_geometry import neighbor_identity_turnover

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
                    "core_absH_R": pair.get("core_absH_R"),
                    "outer_absH_R": pair.get("outer_absH_R"),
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
        "source_hash": src_hash,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "question": (
            "Do radial-only timescales and geometry-only surface motion "
            "each change the local-P1 prediction baseline without being combined?"
        ),
        "method": (
            "matched B/R/G on local-sphere-v1; same seed/stream; "
            "lr_pred=0.001; B flags off; R radial_timescales only; "
            "G learnable_geometry only; exact_knn_v1 periodic"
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
    start_neighbors = {
        module.id: module.neighbors.detach().clone()
        for module in organism.kernel.registry
        if isinstance(module, NeuralSphere)
    }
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
    metrics_rows, step_mses = simulate_windowed(organism, env, n_ticks, inner)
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
    windows = window_means(step_mses, WINDOWS)
    extras = _field_extras(organism, start_neighbors)
    report["metrics"].update(windows)
    report["metrics"].update(extras)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report, windows, extras


def _field_extras(
    organism: Organism, start_neighbors: Dict[int, Any]
) -> Dict[str, float]:
    extras: Dict[str, float] = {}
    turnovers: List[float] = []
    for field in (Field.CORE, Field.MIDDLE, Field.OUTER):
        abs_h: List[float] = []
        leaks: List[float] = []
        for module in organism.kernel.registry:
            if not isinstance(module, NeuralSphere) or module.field is not field:
                continue
            abs_h.append(float(module.H.abs().mean().item()))
            leaks.append(float(module.leak))
            start = start_neighbors.get(module.id)
            if start is not None:
                turnovers.append(neighbor_identity_turnover(start, module.neighbors))
        extras[f"{field.value}_absH"] = _mean(abs_h)
        extras[f"{field.value}_leak"] = _mean(leaks)
    extras["turnover"] = _mean(turnovers)
    return extras


def _arm_fields(name: str, report: Dict[str, Any], extras: Dict[str, float]) -> Dict[str, Any]:
    metrics = report.get("metrics") or {}
    return {
        f"mse_{name}": float(metrics.get("internal_prediction_mse") or 0.0),
        f"mse_tail_{name}": float(metrics.get("internal_prediction_mse_tail") or 0.0),
        f"turnover_{name}": float(extras.get("turnover") or 0.0),
        f"core_absH_{name}": float(extras.get("core_absH") or 0.0),
        f"middle_absH_{name}": float(extras.get("middle_absH") or 0.0),
        f"outer_absH_{name}": float(extras.get("outer_absH") or 0.0),
        f"core_leak_{name}": float(extras.get("core_leak") or 0.0),
        f"outer_leak_{name}": float(extras.get("outer_leak") or 0.0),
    }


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
