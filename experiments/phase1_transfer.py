"""Fresh-state transfer: only W_pred is transplanted.

T1 — same identity cycle (did knowledge crystallize into weights?)
T2 — phase-shifted cycle 2,3,0,1 (same transitions, new phase)
T3 — different permutation (new transition structure)
"""

from __future__ import annotations

import copy
import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from environments import make_environment
from experiments.report import write_run
from main import config_from_protocol, load_protocol, simulate
from organism import Organism
from storage.hashing import complete_state_hash, protocol_hash, source_hash
from substrate.sphere import NeuralSphere

CONFIRM_SEEDS = [1, 2, 3, 4, 5, 11, 21, 42, 73, 101]
LR_PRED = 0.001
TEMPLATE = Path("experiments") / "v2-002.yaml"

# T1: identity. T2: rotate by 2. T3: permutation from sequence_seed 99.
LEVELS = (
    {"name": "T1", "env": {}},
    {"name": "T2", "env": {"rotate": 2}},
    {"name": "T3", "env": {"sequence_seed": 99}},
)


def run_transfer() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_root = Path("experiments") / "runs" / f"phase1-transfer-{stamp}"
    out_root.mkdir(parents=True, exist_ok=True)
    src_hash = source_hash()
    template = load_protocol(TEMPLATE)
    rows: List[Dict[str, Any]] = []
    for seed in CONFIRM_SEEDS:
        trained = _train_on_identity(template, seed)
        learned = extract_w_pred(trained)
        train_mse = float(trained.kernel.traces.prediction_metrics()["internal_prediction_mse"])
        row: Dict[str, Any] = {"seed": seed, "mse_train_A": train_mse}
        for level in LEVELS:
            learned_rep = _eval_fresh(
                template,
                seed=seed,
                env_kw=level["env"],
                w_pred=learned,
                name=f"{level['name']}-{seed}-learned",
                out_dir=out_root / level["name"] / f"{seed}-learned",
                source=src_hash,
            )
            frozen_rep = _eval_fresh(
                template,
                seed=seed,
                env_kw=level["env"],
                w_pred=None,
                name=f"{level['name']}-{seed}-frozen",
                out_dir=out_root / level["name"] / f"{seed}-frozen",
                source=src_hash,
            )
            mse_l = float(learned_rep["metrics"]["internal_prediction_mse"])
            mse_f = float(frozen_rep["metrics"]["internal_prediction_mse"])
            row[f"{level['name']}_learned"] = mse_l
            row[f"{level['name']}_frozen"] = mse_f
            row[f"{level['name']}_delta"] = _delta(mse_f, mse_l)
            row[f"{level['name']}_clock_learned"] = learned_rep["clock"]
            row[f"{level['name']}_clock_frozen"] = frozen_rep["clock"]
        rows.append(row)
        print(
            json.dumps(
                {
                    "seed": seed,
                    "T1": row["T1_delta"],
                    "T2": row["T2_delta"],
                    "T3": row["T3_delta"],
                    "clocks_match": row["T1_clock_learned"] == row["T1_clock_frozen"],
                }
            )
        )

    summary = {
        "lr_pred": LR_PRED,
        "seeds": CONFIRM_SEEDS,
        "method": "transplant W_pred into a fresh organism; plasticity off",
        "levels": {
            level["name"]: _level_summary(rows, level["name"]) for level in LEVELS
        },
        "source_hash": src_hash,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv(out_root / "transfer.csv", rows)
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_root}")
    return 0


def extract_w_pred(organism: Organism) -> Dict[int, Dict[str, torch.Tensor]]:
    out: Dict[int, Dict[str, torch.Tensor]] = {}
    for module in organism.kernel.registry:
        if isinstance(module, NeuralSphere):
            out[module.id] = {
                "self": module.w_pred_self.detach().clone(),
                "local": module.W_pred_local.detach().clone(),
            }
    return out


def implant_w_pred(organism: Organism, weights: Dict[int, Dict[str, torch.Tensor]]) -> None:
    for module in organism.kernel.registry:
        if isinstance(module, NeuralSphere) and module.id in weights:
            packed = weights[module.id]
            module.w_pred_self = packed["self"].to(device=module.device, dtype=module.dtype).detach().clone()
            module.W_pred_local = packed["local"].to(device=module.device, dtype=module.dtype).detach().clone()
        plast = getattr(module, "_plasticity", None)
        if plast is not None:
            plast.config.enabled = False
            plast.config.lr_pred = 0.0
            if hasattr(plast.config, "lr_r"):
                plast.config.lr_r = 0.0
    organism.kernel.flags.plasticity = False
    organism.config.flags.plasticity = False
    organism.config.plasticity.enabled = False
    organism.config.plasticity.lr_pred = 0.0


def _train_on_identity(template: Dict[str, Any], seed: int) -> Organism:
    spec = _spec(template, seed, lr_pred=LR_PRED, env_kw={})
    cfg = config_from_protocol(spec)
    organism = Organism(cfg)
    env = make_environment(
        "signal_prediction",
        seed=seed,
        input_size=cfg.input_size,
        period=4,
        length=int(spec.get("ticks", 64)),
    )
    simulate(organism, env, int(spec.get("ticks", 64)), int(spec.get("inner_ticks", 6)))
    return organism


def _eval_fresh(
    template: Dict[str, Any],
    *,
    seed: int,
    env_kw: Dict[str, Any],
    w_pred: Optional[Dict[int, torch.Tensor]],
    name: str,
    out_dir: Path,
    source: str,
) -> Dict[str, Any]:
    spec = _spec(template, seed, lr_pred=0.0, env_kw=env_kw)
    spec["name"] = name
    cfg = config_from_protocol(spec)
    organism = Organism(cfg)
    if w_pred is not None:
        implant_w_pred(organism, w_pred)
    env_spec = dict(spec.get("environment") or {})
    env_type = env_spec.pop("type", "signal_prediction")
    env = make_environment(
        env_type,
        seed=seed,
        input_size=cfg.input_size,
        **env_spec,
    )
    start_hash = complete_state_hash(organism.kernel)
    assert organism.kernel.clock == 0
    assert organism.kernel.scheduler.empty()
    metrics_rows = simulate(
        organism, env, int(spec.get("ticks", 64)), int(spec.get("inner_ticks", 6))
    )
    return write_run(
        out_dir=out_dir,
        protocol_path=TEMPLATE,
        spec=spec,
        organism=organism,
        env=env,
        start_hash=start_hash,
        metrics_rows=metrics_rows,
        run_source_hash=source,
        run_protocol_hash=protocol_hash(spec),
        write_checkpoint=False,
    )


def _spec(
    template: Dict[str, Any], seed: int, lr_pred: float, env_kw: Dict[str, Any]
) -> Dict[str, Any]:
    spec = copy.deepcopy(template)
    spec["seed"] = seed
    spec["features"]["plasticity"] = True
    spec.setdefault("plasticity", {})
    spec["plasticity"]["lr_pred"] = lr_pred
    spec["plasticity"]["lr_recon"] = 0
    spec["plasticity"]["lr_hebb"] = 0
    spec["plasticity"]["homeostatic_rate"] = 0
    spec.setdefault("environment", {})
    spec["environment"].update(env_kw)
    return spec


def _level_summary(rows: List[Dict[str, Any]], level: str) -> Dict[str, Any]:
    deltas = [r[f"{level}_delta"] for r in rows]
    return {
        "mean_delta": sum(deltas) / len(deltas),
        "median_delta": statistics.median(deltas),
        "positive_pairs": sum(1 for d in deltas if d > 0),
        "n_pairs": len(deltas),
        "mean_mse_learned": sum(r[f"{level}_learned"] for r in rows) / len(rows),
        "mean_mse_frozen": sum(r[f"{level}_frozen"] for r in rows) / len(rows),
    }


def _delta(frozen: float, plastic: float) -> float:
    if frozen == 0:
        return 0.0
    return (frozen - plastic) / frozen


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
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
