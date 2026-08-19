"""Phase 3 matched arms: fixed vs learnable per-point retention.

F — r_i frozen at 1-leak
L — r_i adapted from local next-activation prediction error

Same seed, weights, topology, input stream, lr_pred=0.001, fixed routing.
No Hebbian / reconstruction / homeostasis. No W_r learning.
"""

from __future__ import annotations

import copy
import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import torch

from environments import make_environment
from experiments.phase1_transfer import extract_w_pred, implant_w_pred
from experiments.report import write_run
from main import config_from_protocol, load_protocol, simulate
from organism import Organism
from storage.hashing import complete_state_hash, protocol_hash, source_hash

CONFIRM_SEEDS = [1, 2, 3, 4, 5, 11, 21, 42, 73, 101]
LR_PRED = 0.001
LR_R = 0.01
ARMS = (
    {"name": "F", "path": Path("experiments") / "v2-004-F.yaml", "lr_r": 0.0},
    {"name": "L", "path": Path("experiments") / "v2-004-L.yaml", "lr_r": LR_R},
)
TRANSFER_ENV = {"sequence_seed": 99}


def run_comparison() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_root = Path("experiments") / "runs" / f"phase3-compare-{stamp}"
    out_root.mkdir(parents=True, exist_ok=True)
    src_hash = source_hash()
    templates = {arm["name"]: load_protocol(arm["path"]) for arm in ARMS}

    online_rows: List[Dict[str, Any]] = []
    transfer_rows: List[Dict[str, Any]] = []
    retention_rows: List[Dict[str, Any]] = []
    trained: Dict[tuple[int, str], Organism] = {}
    for seed in CONFIRM_SEEDS:
        pair: Dict[str, Any] = {"seed": seed}
        for arm in ARMS:
            name = arm["name"]
            report, organism = _execute(
                templates[name],
                seed=seed,
                name=f"p3-{seed}-{name}",
                out_dir=out_root / "online" / f"{seed}-{name}",
                source=src_hash,
                protocol_path=arm["path"],
                lr_r=arm["lr_r"],
            )
            trained[(seed, name)] = organism
            pair.update(_arm_fields(name, organism, report))
            for rec in retention_stats(organism):
                retention_rows.append({"seed": seed, "condition": "online", "arm": name, **rec})
        pair["delta"] = _delta(float(pair["mse_F"]), float(pair["mse_L"]))
        pair["delta_external"] = _delta(float(pair["external_F"] or 0), float(pair["external_L"] or 0))
        online_rows.append(pair)
        print(
            json.dumps(
                {
                    "seed": seed,
                    "mse_F": pair["mse_F"],
                    "mse_L": pair["mse_L"],
                    "delta": pair["delta"],
                    "ext_F": pair["external_F"],
                    "ext_L": pair["external_L"],
                    "input_A_F": pair.get("input_mse_A_F"),
                    "input_A_L": pair.get("input_mse_A_L"),
                    "input_C_F": pair.get("input_mse_C_F"),
                    "input_C_L": pair.get("input_mse_C_L"),
                }
            )
        )
        trow: Dict[str, Any] = {"seed": seed}
        for arm in ARMS:
            name = arm["name"]
            source_org = trained[(seed, name)]
            report, t_org = _eval_fresh(
                templates[name],
                seed=seed,
                env_kw=TRANSFER_ENV,
                w_pred=extract_w_pred(source_org),
                retention=extract_retention(source_org),
                name=f"p3-T2-{seed}-{name}",
                out_dir=out_root / "transfer" / f"{seed}-{name}",
                source=src_hash,
                protocol_path=arm["path"],
            )
            trow.update(_arm_fields(name, t_org, report, prefix="T2_"))
            for rec in retention_stats(t_org):
                retention_rows.append({"seed": seed, "condition": "T2", "arm": name, **rec})
        trow["T2_delta"] = _delta(float(trow["T2_mse_F"]), float(trow["T2_mse_L"]))
        transfer_rows.append(trow)
        del trained[(seed, "F")]
        del trained[(seed, "L")]

    summary = {
        "lr_pred": LR_PRED,
        "lr_r": LR_R,
        "seeds": CONFIRM_SEEDS,
        "n_pairs": len(online_rows),
        "online": _pair_summary(online_rows, prefix=""),
        "transfer_T2": _pair_summary(transfer_rows, prefix="T2_"),
        "source_hash": src_hash,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "question": "Can the organism learn what information should persist, and for how long?",
        "method": (
            "matched F/L delayed-copy; same seed/weights/topology/stream/lr_pred; "
            "L adapts per-point r from local prediction error using W_pred that formed P; "
            "transfer transplants W_pred and r into a fresh organism with learners off"
        ),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv(out_root / "online.csv", online_rows)
    _write_csv(out_root / "transfer.csv", transfer_rows)
    _write_csv(out_root / "retention.csv", retention_rows)
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_root}")
    return 0


def extract_retention(organism: Organism) -> Dict[int, torch.Tensor]:
    out: Dict[int, torch.Tensor] = {}
    for module in organism.kernel.registry:
        r = getattr(module, "r", None)
        if r is not None:
            out[module.id] = r.detach().clone()
    return out


def implant_retention(organism: Organism, values: Dict[int, torch.Tensor]) -> None:
    for module in organism.kernel.registry:
        if getattr(module, "r", None) is not None and module.id in values:
            module.r = values[module.id].to(device=module.device, dtype=module.dtype).detach().clone()
        plast = getattr(module, "_plasticity", None)
        if plast is not None and hasattr(plast.config, "lr_r"):
            plast.config.lr_r = 0.0
    organism.config.plasticity.lr_r = 0.0


def retention_stats(organism: Organism) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for module in sorted(organism.kernel.registry, key=lambda m: m.name):
        r = getattr(module, "r", None)
        if r is None:
            continue
        rv = r.detach().flatten().cpu()
        rows.append(
            {
                "module": module.name,
                "field": getattr(module.field, "value", ""),
                "n": int(rv.numel()),
                "mean_r": float(rv.mean()),
                "median_r": float(rv.median()),
                "std_r": float(rv.std(unbiased=False)),
                "min_r": float(rv.min()),
                "max_r": float(rv.max()),
                "frac_fast": float((rv < 0.2).float().mean()),
                "frac_slow": float((rv > 0.8).float().mean()),
            }
        )
    return rows


def _execute(
    template: Dict[str, Any],
    *,
    seed: int,
    name: str,
    out_dir: Path,
    source: str,
    protocol_path: Path,
    lr_r: float,
) -> tuple[Dict[str, Any], Organism]:
    spec = copy.deepcopy(template)
    spec["seed"] = seed
    spec["name"] = name
    spec.setdefault("plasticity", {})
    spec["plasticity"]["lr_pred"] = LR_PRED
    spec["plasticity"]["lr_r"] = lr_r
    spec["plasticity"]["lr_recon"] = 0
    spec["plasticity"]["lr_hebb"] = 0
    spec["plasticity"]["homeostatic_rate"] = 0
    spec.setdefault("features", {})
    spec["features"]["plasticity"] = True
    cfg = config_from_protocol(spec)
    organism = Organism(cfg)
    env_spec = dict(spec.get("environment") or {})
    env_type = env_spec.pop("type", "multi_timescale")
    env = make_environment(
        env_type,
        seed=int(spec.get("seed", 0)),
        input_size=cfg.input_size,
        **env_spec,
    )
    inner = int(spec.get("inner_ticks", 6))
    n_ticks = int(spec.get("ticks", 128))
    start_hash = complete_state_hash(organism.kernel)
    metrics_rows = simulate(organism, env, n_ticks, inner)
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


def _eval_fresh(
    template: Dict[str, Any],
    *,
    seed: int,
    env_kw: Dict[str, Any],
    w_pred: Dict[int, torch.Tensor],
    retention: Dict[int, torch.Tensor],
    name: str,
    out_dir: Path,
    source: str,
    protocol_path: Path,
) -> tuple[Dict[str, Any], Organism]:
    spec = copy.deepcopy(template)
    spec["seed"] = seed
    spec["name"] = name
    spec.setdefault("plasticity", {})
    spec["plasticity"]["lr_pred"] = 0.0
    spec["plasticity"]["lr_r"] = 0.0
    spec["plasticity"]["lr_recon"] = 0
    spec["plasticity"]["lr_hebb"] = 0
    spec["plasticity"]["homeostatic_rate"] = 0
    spec.setdefault("environment", {})
    spec["environment"].update(env_kw)
    spec.setdefault("features", {})
    spec["features"]["plasticity"] = True
    cfg = config_from_protocol(spec)
    organism = Organism(cfg)
    implant_w_pred(organism, w_pred)
    implant_retention(organism, retention)
    assert organism.kernel.clock == 0
    assert organism.kernel.scheduler.empty()
    env_spec = dict(spec.get("environment") or {})
    env_type = env_spec.pop("type", "multi_timescale")
    env = make_environment(
        env_type,
        seed=seed,
        input_size=cfg.input_size,
        **env_spec,
    )
    start_hash = complete_state_hash(organism.kernel)
    metrics_rows = simulate(
        organism, env, int(spec.get("ticks", 128)), int(spec.get("inner_ticks", 6))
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


def _arm_fields(
    arm: str,
    organism: Organism,
    report: Dict[str, Any],
    prefix: str = "",
) -> Dict[str, Any]:
    metrics = report["metrics"]
    fields = {
        f"{prefix}mse_{arm}": float(metrics["internal_prediction_mse"]),
        f"{prefix}mse_tail_{arm}": float(metrics["internal_prediction_mse_tail"]),
        f"{prefix}external_{arm}": metrics.get("external_output_next_pattern_mse"),
        f"{prefix}mse_A_{arm}": metrics.get("mse_A"),
        f"{prefix}mse_B_{arm}": metrics.get("mse_B"),
        f"{prefix}mse_C_{arm}": metrics.get("mse_C"),
        f"{prefix}mse_D_{arm}": metrics.get("mse_D"),
        f"{prefix}input_mse_A_{arm}": metrics.get("input_mse_A"),
        f"{prefix}input_mse_B_{arm}": metrics.get("input_mse_B"),
        f"{prefix}input_mse_C_{arm}": metrics.get("input_mse_C"),
        f"{prefix}input_mse_D_{arm}": metrics.get("input_mse_D"),
        f"{prefix}clock_{arm}": int(report.get("clock") or 0),
    }
    stats = {rec["module"]: rec for rec in retention_stats(organism)}
    for module_name, rec in stats.items():
        fields[f"{prefix}mean_r_{module_name}_{arm}"] = rec["mean_r"]
        fields[f"{prefix}frac_slow_{module_name}_{arm}"] = rec["frac_slow"]
        fields[f"{prefix}frac_fast_{module_name}_{arm}"] = rec["frac_fast"]
    return fields


def _pair_summary(rows: List[Dict[str, Any]], prefix: str) -> Dict[str, Any]:
    if not rows:
        return {}
    mse_f = [float(r[f"{prefix}mse_F"]) for r in rows]
    mse_l = [float(r[f"{prefix}mse_L"]) for r in rows]
    deltas = [_delta(a, b) for a, b in zip(mse_f, mse_l)]
    ext_f = [float(r[f"{prefix}external_F"] or 0) for r in rows]
    ext_l = [float(r[f"{prefix}external_L"] or 0) for r in rows]
    ext_d = [_delta(a, b) for a, b in zip(ext_f, ext_l)]
    out: Dict[str, Any] = {
        "mean_mse_F": _mean(mse_f),
        "mean_mse_L": _mean(mse_l),
        "mean_delta": _mean(deltas),
        "median_delta": statistics.median(deltas),
        "positive_pairs": sum(1 for d in deltas if d > 0),
        "mean_external_F": _mean(ext_f),
        "mean_external_L": _mean(ext_l),
        "mean_delta_external": _mean(ext_d),
        "positive_external_pairs": sum(1 for d in ext_d if d > 0),
        "n": len(rows),
    }
    for ch in ("A", "B", "C", "D"):
        f_vals = [float(r.get(f"{prefix}mse_{ch}_F") or 0) for r in rows]
        l_vals = [float(r.get(f"{prefix}mse_{ch}_L") or 0) for r in rows]
        out[f"mean_ext_{ch}_F"] = _mean(f_vals)
        out[f"mean_ext_{ch}_L"] = _mean(l_vals)
        out[f"mean_delta_ext_{ch}"] = _mean(_delta(a, b) for a, b in zip(f_vals, l_vals))
        in_f = [float(r.get(f"{prefix}input_mse_{ch}_F") or 0) for r in rows]
        in_l = [float(r.get(f"{prefix}input_mse_{ch}_L") or 0) for r in rows]
        out[f"mean_input_{ch}_F"] = _mean(in_f)
        out[f"mean_input_{ch}_L"] = _mean(in_l)
        out[f"mean_delta_input_{ch}"] = _mean(_delta(a, b) for a, b in zip(in_f, in_l))
    return out


def _delta(frozen: float, learned: float) -> float:
    if frozen == 0:
        return 0.0
    return (frozen - learned) / frozen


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
