"""Phase 4 matched arms: frozen topology vs Workbench self-construction.

F — CREATE/CONNECT/CLONE/RETIRE off
W — those ops on; Output may submit neural-quantized Workbench blobs

Same seed, weights, stream, lr_pred=0.001, fixed routing, lr_r=0.
No compose/resize. Not a StrategyCore.
"""

from __future__ import annotations

import copy
import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from environments import make_environment
from experiments.report import write_run
from main import config_from_protocol, load_protocol, simulate
from organism import Organism
from storage.hashing import complete_state_hash, protocol_hash, source_hash

CONFIRM_SEEDS = [1, 2, 3, 4, 5, 11, 21, 42, 73, 101]
LR_PRED = 0.001
ARMS = (
    {"name": "F", "path": Path("experiments") / "v2-005-F.yaml"},
    {"name": "W", "path": Path("experiments") / "v2-005-W.yaml"},
)


def run_comparison() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_root = Path("experiments") / "runs" / f"phase4-compare-{stamp}"
    out_root.mkdir(parents=True, exist_ok=True)
    src_hash = source_hash()
    templates = {arm["name"]: load_protocol(arm["path"]) for arm in ARMS}
    rows: List[Dict[str, Any]] = []
    for seed in CONFIRM_SEEDS:
        pair: Dict[str, Any] = {"seed": seed}
        for arm in ARMS:
            name = arm["name"]
            report, organism = _execute(
                templates[name],
                seed=seed,
                name=f"p4-{seed}-{name}",
                out_dir=out_root / "online" / f"{seed}-{name}",
                source=src_hash,
                protocol_path=arm["path"],
            )
            pair.update(_arm_fields(name, organism, report))
        pair["delta_acc"] = _gain(float(pair["acc_F"]), float(pair["acc_W"]))
        pair["delta_mse"] = _mse_delta(float(pair["mse_F"]), float(pair["mse_W"]))
        rows.append(pair)
        print(
            json.dumps(
                {
                    "seed": seed,
                    "acc_F": pair["acc_F"],
                    "acc_W": pair["acc_W"],
                    "mse_F": pair["mse_F"],
                    "mse_W": pair["mse_W"],
                    "modules_W": pair["modules_W"],
                    "wb_ok_W": pair["wb_ok_W"],
                    "wb_fail_W": pair["wb_fail_W"],
                }
            )
        )
    summary = {
        "lr_pred": LR_PRED,
        "seeds": CONFIRM_SEEDS,
        "n_pairs": len(rows),
        "mean_acc_F": _mean(r["acc_F"] for r in rows),
        "mean_acc_W": _mean(r["acc_W"] for r in rows),
        "mean_delta_acc": _mean(r["delta_acc"] for r in rows),
        "positive_acc_pairs": sum(1 for r in rows if r["delta_acc"] > 0),
        "mean_mse_F": _mean(r["mse_F"] for r in rows),
        "mean_mse_W": _mean(r["mse_W"] for r in rows),
        "mean_delta_mse": _mean(r["delta_mse"] for r in rows),
        "positive_mse_pairs": sum(1 for r in rows if r["delta_mse"] > 0),
        "mean_modules_F": _mean(r["modules_F"] for r in rows),
        "mean_modules_W": _mean(r["modules_W"] for r in rows),
        "mean_wb_ok_W": _mean(r["wb_ok_W"] for r in rows),
        "mean_wb_fail_W": _mean(r["wb_fail_W"] for r in rows),
        "graph_changed_pairs": sum(1 for r in rows if r["modules_W"] != r["modules_F"]),
        "source_hash": src_hash,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "question": "Can the organism improve by editing its own computational graph?",
        "method": (
            "matched F/W; same seed/weights/stream/lr_pred; "
            "W enables CREATE CONNECT CLONE RETIRE; F freezes topology"
        ),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv(out_root / "online.csv", rows)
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
) -> tuple[Dict[str, Any], Organism]:
    spec = copy.deepcopy(template)
    spec["seed"] = seed
    spec["name"] = name
    spec.setdefault("plasticity", {})
    spec["plasticity"]["lr_pred"] = LR_PRED
    spec["plasticity"]["lr_r"] = 0
    spec["plasticity"]["lr_recon"] = 0
    spec["plasticity"]["lr_hebb"] = 0
    spec.setdefault("features", {})
    spec["features"]["plasticity"] = True
    cfg = config_from_protocol(spec)
    organism = Organism(cfg)
    env_spec = dict(spec.get("environment") or {})
    env_type = env_spec.pop("type", "construction")
    env = make_environment(
        env_type,
        seed=int(spec.get("seed", 0)),
        input_size=cfg.input_size,
        **env_spec,
    )
    start_hash = complete_state_hash(organism.kernel)
    metrics_rows = simulate(
        organism, env, int(spec.get("ticks", 64)), int(spec.get("inner_ticks", 6))
    )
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
    return report, organism


def _arm_fields(arm: str, organism: Organism, report: Dict[str, Any]) -> Dict[str, Any]:
    metrics = report["metrics"]
    wb = organism.kernel.traces.of_kind("workbench")
    ok = [e for e in wb if e.data.get("ok")]
    fail = [e for e in wb if not e.data.get("ok")]
    ops: Dict[str, int] = {}
    for event in ok:
        op = str(event.data.get("op", "?"))
        ops[op] = ops.get(op, 0) + 1
    return {
        f"acc_{arm}": float(metrics.get("parity_accuracy") or 0.0),
        f"mse_{arm}": float(metrics.get("internal_prediction_mse") or 0.0),
        f"modules_{arm}": int(report.get("modules") or 0),
        f"connections_{arm}": int(report.get("connections") or 0),
        f"structural_{arm}": int((report.get("telemetry") or {}).get("structural_ops") or 0),
        f"wb_ok_{arm}": len(ok),
        f"wb_fail_{arm}": len(fail),
        f"create_{arm}": int(ops.get("CREATE", 0)),
        f"connect_{arm}": int(ops.get("CONNECT", 0)),
        f"clone_{arm}": int(ops.get("CLONE", 0)),
        f"retire_{arm}": int(ops.get("RETIRE", 0)),
        f"clock_{arm}": int(report.get("clock") or 0),
    }


def _gain(frozen: float, treated: float) -> float:
    """Positive if treated accuracy is higher."""
    if frozen == 0:
        return 0.0
    return (treated - frozen) / frozen


def _mse_delta(frozen: float, treated: float) -> float:
    """Positive if treated MSE is lower."""
    if frozen == 0:
        return 0.0
    return (frozen - treated) / frozen


def _mean(values) -> float:
    vals = list(values)
    return sum(vals) / max(1, len(vals))


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
