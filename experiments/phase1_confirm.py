"""Phase 1 confirmation: multi-seed pairs and held-out transfer.

Does not change lr_pred. Plastic = 0.001, control = 0.
Δ = (MSE_frozen - MSE_plastic) / MSE_frozen. Positive means plastic is better.
"""

from __future__ import annotations

import copy
import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from environments import make_environment
from experiments.report import write_run
from main import config_from_protocol, load_protocol, simulate
from organism import Organism
from storage.hashing import complete_state_hash, protocol_hash, source_hash

CONFIRM_SEEDS = [1, 2, 3, 4, 5, 11, 21, 42, 73, 101]
LR_PRED = 0.001
TRAIN_SEQUENCE_SEED = 0
TEST_SEQUENCE_SEED = 99
TEMPLATE = Path("experiments") / "v2-002.yaml"


def run_confirmation() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_root = Path("experiments") / "runs" / f"phase1-confirm-{stamp}"
    out_root.mkdir(parents=True, exist_ok=True)
    frozen_hash = source_hash()
    template = load_protocol(TEMPLATE)

    pair_rows: List[Dict[str, Any]] = []
    module_rows: List[Dict[str, Any]] = []
    for seed in CONFIRM_SEEDS:
        frozen = _execute(
            template,
            seed=seed,
            lr_pred=0.0,
            name=f"confirm-{seed}-frozen",
            out_dir=out_root / "seeds" / f"{seed}-frozen",
            source=frozen_hash,
        )
        plastic = _execute(
            template,
            seed=seed,
            lr_pred=LR_PRED,
            name=f"confirm-{seed}-plastic",
            out_dir=out_root / "seeds" / f"{seed}-plastic",
            source=frozen_hash,
        )
        row = _pair_row(seed, frozen, plastic)
        pair_rows.append(row)
        for rec in plastic.get("per_module") or []:
            module_rows.append({"seed": seed, "condition": "plastic", **rec})
        for rec in frozen.get("per_module") or []:
            module_rows.append({"seed": seed, "condition": "frozen", **rec})
        print(
            json.dumps(
                {
                    "seed": seed,
                    "delta": row["delta"],
                    "delta_tail": row["delta_tail"],
                    "mse_plastic": row["mse_plastic"],
                    "mse_frozen": row["mse_frozen"],
                }
            )
        )

    transfer_rows = _run_transfer(template, frozen_hash, out_root)
    summary = {
        "lr_pred": LR_PRED,
        "seeds": CONFIRM_SEEDS,
        "n_pairs": len(pair_rows),
        "mean_delta": _mean(r["delta"] for r in pair_rows),
        "median_delta": statistics.median(r["delta"] for r in pair_rows),
        "positive_pairs": sum(1 for r in pair_rows if r["delta"] > 0),
        "mean_delta_tail": _mean(r["delta_tail"] for r in pair_rows),
        "median_delta_tail": statistics.median(r["delta_tail"] for r in pair_rows),
        "positive_tail_pairs": sum(1 for r in pair_rows if r["delta_tail"] > 0),
        "mean_mse_plastic": _mean(r["mse_plastic"] for r in pair_rows),
        "mean_mse_frozen": _mean(r["mse_frozen"] for r in pair_rows),
        "transfer": _transfer_summary(transfer_rows),
        "source_hash": frozen_hash,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv(out_root / "matrix.csv", pair_rows)
    _write_csv(out_root / "per_module.csv", module_rows)
    _write_csv(out_root / "transfer.csv", transfer_rows)
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_root}")
    return 0


def _execute(
    template: Dict[str, Any],
    *,
    seed: int,
    lr_pred: float,
    name: str,
    out_dir: Path,
    source: str,
    sequence_seed: Optional[int] = None,
    ticks: Optional[int] = None,
    organism: Optional[Organism] = None,
) -> Dict[str, Any]:
    spec = copy.deepcopy(template)
    spec["seed"] = seed
    spec["name"] = name
    spec.setdefault("plasticity", {})
    spec["plasticity"]["lr_pred"] = lr_pred
    spec["plasticity"]["lr_recon"] = 0
    spec["plasticity"]["lr_hebb"] = 0
    spec["plasticity"]["homeostatic_rate"] = 0
    spec["features"]["plasticity"] = True
    if sequence_seed is not None:
        spec.setdefault("environment", {})
        spec["environment"]["sequence_seed"] = sequence_seed
    if ticks is not None:
        spec["ticks"] = ticks
        spec.setdefault("environment", {})
        spec["environment"]["length"] = ticks
    cfg = config_from_protocol(spec)
    if organism is None:
        organism = Organism(cfg)
    env_spec = dict(spec.get("environment") or {})
    env_type = env_spec.pop("type", "signal_prediction")
    env = make_environment(
        env_type,
        seed=int(spec.get("seed", 0)),
        input_size=cfg.input_size,
        **env_spec,
    )
    inner = int(spec.get("inner_ticks", 6))
    n_ticks = int(spec.get("ticks", 64))
    start_hash = complete_state_hash(organism.kernel)
    metrics_rows = simulate(organism, env, n_ticks, inner)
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


def _run_transfer(
    template: Dict[str, Any], source: str, out_root: Path
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for seed in CONFIRM_SEEDS:
        spec = copy.deepcopy(template)
        spec["seed"] = seed
        spec["features"]["plasticity"] = True
        spec.setdefault("plasticity", {})
        spec["plasticity"]["lr_pred"] = LR_PRED
        spec["plasticity"]["lr_recon"] = 0
        spec["plasticity"]["lr_hebb"] = 0
        spec["plasticity"]["homeostatic_rate"] = 0
        spec.setdefault("environment", {})
        spec["environment"]["sequence_seed"] = TRAIN_SEQUENCE_SEED
        cfg = config_from_protocol(spec)
        organism = Organism(cfg)
        env_a = make_environment(
            "signal_prediction",
            seed=seed,
            input_size=cfg.input_size,
            period=4,
            length=int(spec.get("ticks", 64)),
            sequence_seed=TRAIN_SEQUENCE_SEED,
        )
        simulate(organism, env_a, int(spec.get("ticks", 64)), int(spec.get("inner_ticks", 6)))
        train_mse = float(organism.kernel.traces.prediction_metrics()["internal_prediction_mse"])
        freeze_predictors(organism)
        organism.kernel.traces.clear()
        env_b = make_environment(
            "signal_prediction",
            seed=seed,
            input_size=cfg.input_size,
            period=4,
            length=int(spec.get("ticks", 64)),
            sequence_seed=TEST_SEQUENCE_SEED,
        )
        start_hash = complete_state_hash(organism.kernel)
        metrics_rows = simulate(
            organism, env_b, int(spec.get("ticks", 64)), int(spec.get("inner_ticks", 6))
        )
        spec_b = copy.deepcopy(spec)
        spec_b["name"] = f"transfer-{seed}-learned-B"
        spec_b["environment"]["sequence_seed"] = TEST_SEQUENCE_SEED
        learned_b = write_run(
            out_dir=out_root / "transfer" / f"{seed}-learned-B",
            protocol_path=TEMPLATE,
            spec=spec_b,
            organism=organism,
            env=env_b,
            start_hash=start_hash,
            metrics_rows=metrics_rows,
            run_source_hash=source,
            run_protocol_hash=protocol_hash(spec_b),
            write_checkpoint=False,
        )
        frozen_b = _execute(
            template,
            seed=seed,
            lr_pred=0.0,
            sequence_seed=TEST_SEQUENCE_SEED,
            name=f"transfer-{seed}-frozen-B",
            out_dir=out_root / "transfer" / f"{seed}-frozen-B",
            source=source,
        )
        mse_l = float(learned_b["metrics"]["internal_prediction_mse"])
        mse_f = float(frozen_b["metrics"]["internal_prediction_mse"])
        rows.append(
            {
                "seed": seed,
                "mse_learned_B": mse_l,
                "mse_frozen_B": mse_f,
                "delta": _delta(mse_f, mse_l),
                "mse_train_A_plastic": train_mse,
            }
        )
    return rows


def freeze_predictors(organism: Organism) -> None:
    organism.kernel.flags.plasticity = False
    organism.config.flags.plasticity = False
    organism.config.plasticity.enabled = False
    organism.config.plasticity.lr_pred = 0.0
    for module in organism.kernel.registry:
        plast = getattr(module, "_plasticity", None)
        if plast is not None:
            plast.config.enabled = False
            plast.config.lr_pred = 0.0
        if hasattr(module, "_open_prediction"):
            module._open_prediction = None
            module._open_prediction_state = None
            module._prediction_due = None
            module._prediction_state_due = None
            module._last_prediction_mse = None


def _pair_row(seed: int, frozen: Dict[str, Any], plastic: Dict[str, Any]) -> Dict[str, Any]:
    mse_f = float(frozen["metrics"]["internal_prediction_mse"])
    mse_p = float(plastic["metrics"]["internal_prediction_mse"])
    tail_f = float(frozen["metrics"]["internal_prediction_mse_tail"])
    tail_p = float(plastic["metrics"]["internal_prediction_mse_tail"])
    return {
        "seed": seed,
        "mse_frozen": mse_f,
        "mse_plastic": mse_p,
        "delta": _delta(mse_f, mse_p),
        "mse_frozen_tail": tail_f,
        "mse_plastic_tail": tail_p,
        "delta_tail": _delta(tail_f, tail_p),
        "external_frozen": frozen["metrics"].get("external_output_next_pattern_mse"),
        "external_plastic": plastic["metrics"].get("external_output_next_pattern_mse"),
    }


def _transfer_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    return {
        "mean_delta": _mean(r["delta"] for r in rows),
        "median_delta": statistics.median(r["delta"] for r in rows),
        "positive_pairs": sum(1 for r in rows if r["delta"] > 0),
        "n_pairs": len(rows),
        "mean_mse_learned_B": _mean(r["mse_learned_B"] for r in rows),
        "mean_mse_frozen_B": _mean(r["mse_frozen_B"] for r in rows),
        "train_sequence_seed": TRAIN_SEQUENCE_SEED,
        "test_sequence_seed": TEST_SEQUENCE_SEED,
    }


def _delta(frozen: float, plastic: float) -> float:
    if frozen == 0:
        return 0.0
    return (frozen - plastic) / frozen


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
