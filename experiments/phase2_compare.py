"""Phase 2 matched arms: flood vs sparse-random vs state vs prediction routing.

F — Output floods every outgoing internal edge
S — random dests at R's per-decision width; no W_r
R — Output scores routes from H
P — Output scores routes from [H; P]

Same seed, sphere weights, topology, input stream, compute limits, lr_pred=0.001.
Only the routing information differs. S is the sparsity control for R.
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
from experiments.phase1_transfer import extract_w_pred, implant_w_pred
from experiments.report import write_run
from main import config_from_protocol, load_protocol, simulate
from organism import Organism
from storage.hashing import complete_state_hash, protocol_hash, source_hash

CONFIRM_SEEDS = [1, 2, 3, 4, 5, 11, 21, 42, 73, 101]
LR_PRED = 0.001
ARMS = (
    {"name": "F", "path": Path("experiments") / "v2-003-F.yaml"},
    {"name": "S", "path": Path("experiments") / "v2-003-S.yaml"},
    {"name": "R", "path": Path("experiments") / "v2-003-R.yaml"},
    {"name": "P", "path": Path("experiments") / "v2-003-P.yaml"},
)
ARM_BY_NAME = {arm["name"]: arm for arm in ARMS}
ONLINE_ORDER = ("R", "S", "F", "P")
TRANSFER_ORDER = ("R", "S", "F", "P")
TRANSFER_ENV = {"rotate": 2}


def run_comparison() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_root = Path("experiments") / "runs" / f"phase2-compare-{stamp}"
    out_root.mkdir(parents=True, exist_ok=True)
    src_hash = source_hash()
    templates = {arm["name"]: load_protocol(arm["path"]) for arm in ARMS}

    online_rows: List[Dict[str, Any]] = []
    transfer_rows: List[Dict[str, Any]] = []
    trained: Dict[tuple[int, str], Organism] = {}
    for seed in CONFIRM_SEEDS:
        pair: Dict[str, Any] = {"seed": seed}
        r_widths: List[int] = []
        for name in ONLINE_ORDER:
            arm = ARM_BY_NAME[name]
            widths = r_widths if name == "S" else None
            report, organism = _execute(
                templates[name],
                seed=seed,
                name=f"p2-{seed}-{name}",
                out_dir=out_root / "online" / f"{seed}-{name}",
                source=src_hash,
                protocol_path=arm["path"],
                sparse_widths=widths,
            )
            trained[(seed, name)] = organism
            pair.update(_arm_fields(name, organism, report))
            if name == "R":
                r_widths = organism.kernel.traces.route_widths()
                pair["width_match_n"] = len(r_widths)
        online_rows.append(pair)
        print(
            json.dumps(
                {
                    "seed": seed,
                    "mse_F": pair["mse_F"],
                    "mse_S": pair["mse_S"],
                    "mse_R": pair["mse_R"],
                    "mse_P": pair["mse_P"],
                    "signals_F": pair["signals_F"],
                    "signals_S": pair["signals_S"],
                    "signals_R": pair["signals_R"],
                    "signals_P": pair["signals_P"],
                    "width_S": pair["width_S"],
                    "width_R": pair["width_R"],
                    "width_P": pair["width_P"],
                }
            )
        )
        trow: Dict[str, Any] = {"seed": seed}
        t2_widths: List[int] = []
        for name in TRANSFER_ORDER:
            arm = ARM_BY_NAME[name]
            source_org = trained[(seed, name)]
            report, t_org = _eval_fresh(
                templates[name],
                seed=seed,
                env_kw=TRANSFER_ENV,
                w_pred=extract_w_pred(source_org),
                routing=extract_routing(source_org),
                name=f"p2-T2-{seed}-{name}",
                out_dir=out_root / "transfer" / f"{seed}-{name}",
                source=src_hash,
                protocol_path=arm["path"],
                sparse_widths=t2_widths if name == "S" else None,
            )
            trow.update(_arm_fields(name, t_org, report, prefix="T2_"))
            if name == "R":
                t2_widths = t_org.kernel.traces.route_widths()
        transfer_rows.append(trow)
        for name in ONLINE_ORDER:
            del trained[(seed, name)]

    summary = {
        "lr_pred": LR_PRED,
        "seeds": CONFIRM_SEEDS,
        "n_pairs": len(online_rows),
        "online": _arm_summary(online_rows, prefix=""),
        "transfer_T2": _arm_summary(transfer_rows, prefix="T2_"),
        "source_hash": src_hash,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "question": "Is learned route selection better than equally sparse random routing?",
        "method": (
            "matched F/S/R/P; same seed/weights/topology/stream/lr_pred; "
            "S uses R's per-decision route widths with seeded random dests and no W_r; "
            "transfer transplants W_pred and W_r into a fresh organism with learners off"
        ),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv(out_root / "online.csv", online_rows)
    _write_csv(out_root / "transfer.csv", transfer_rows)
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_root}")
    return 0


def extract_routing(organism: Organism) -> Dict[str, Any]:
    out = organism.output_module
    pack: Dict[str, Any] = {"ema": float(out._route_ema_l)}
    if getattr(out, "W_r", None) is not None:
        pack["W_r"] = out.W_r.detach().clone()
        pack["b_r"] = out.b_r.detach().clone()
    else:
        pack["W_r"] = None
        pack["b_r"] = None
    return pack


def implant_routing(organism: Organism, pack: Dict[str, Any]) -> None:
    out = organism.output_module
    if pack.get("W_r") is not None:
        out.W_r = pack["W_r"].to(device=out.device, dtype=out.dtype).detach().clone()
        out.b_r = pack["b_r"].to(device=out.device, dtype=out.dtype).detach().clone()
        out.is_router = True
    if "ema" in pack:
        out._route_ema_l = float(pack["ema"])
    organism.config.routing.lr_route = 0.0


def _execute(
    template: Dict[str, Any],
    *,
    seed: int,
    name: str,
    out_dir: Path,
    source: str,
    protocol_path: Path,
    organism: Optional[Organism] = None,
    env_kw: Optional[Dict[str, Any]] = None,
    lr_pred: Optional[float] = None,
    sparse_widths: Optional[List[int]] = None,
) -> tuple[Dict[str, Any], Organism]:
    spec = copy.deepcopy(template)
    spec["seed"] = seed
    spec["name"] = name
    spec.setdefault("plasticity", {})
    spec["plasticity"]["lr_pred"] = LR_PRED if lr_pred is None else lr_pred
    spec["plasticity"]["lr_recon"] = 0
    spec["plasticity"]["lr_hebb"] = 0
    spec["plasticity"]["homeostatic_rate"] = 0
    spec.setdefault("features", {})
    spec["features"]["plasticity"] = True
    if env_kw:
        spec.setdefault("environment", {})
        spec["environment"].update(env_kw)
    cfg = config_from_protocol(spec)
    if organism is None:
        organism = Organism(cfg)
    if sparse_widths is not None:
        organism.kernel.set_sparse_widths(sparse_widths)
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
    routing: Dict[str, Any],
    name: str,
    out_dir: Path,
    source: str,
    protocol_path: Path,
    sparse_widths: Optional[List[int]] = None,
) -> tuple[Dict[str, Any], Organism]:
    spec = copy.deepcopy(template)
    spec["seed"] = seed
    spec["name"] = name
    spec.setdefault("plasticity", {})
    spec["plasticity"]["lr_pred"] = 0.0
    spec["plasticity"]["lr_recon"] = 0
    spec["plasticity"]["lr_hebb"] = 0
    spec["plasticity"]["homeostatic_rate"] = 0
    spec.setdefault("routing", {})
    spec["routing"]["lr_route"] = 0.0
    spec.setdefault("environment", {})
    spec["environment"].update(env_kw)
    spec.setdefault("features", {})
    spec["features"]["plasticity"] = True
    cfg = config_from_protocol(spec)
    organism = Organism(cfg)
    implant_w_pred(organism, w_pred)
    implant_routing(organism, routing)
    if sparse_widths is not None:
        organism.kernel.set_sparse_widths(sparse_widths)
    assert organism.kernel.clock == 0
    assert organism.kernel.scheduler.empty()
    env_spec = dict(spec.get("environment") or {})
    env_type = env_spec.pop("type", "signal_prediction")
    env = make_environment(
        env_type,
        seed=seed,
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


def _arm_fields(
    arm: str,
    organism: Optional[Organism],
    report: Dict[str, Any],
    prefix: str = "",
) -> Dict[str, Any]:
    metrics = report["metrics"]
    compute = report.get("compute") or {}
    fields = {
        f"{prefix}mse_{arm}": float(metrics["internal_prediction_mse"]),
        f"{prefix}mse_tail_{arm}": float(metrics["internal_prediction_mse_tail"]),
        f"{prefix}external_{arm}": metrics.get("external_output_next_pattern_mse"),
        f"{prefix}signals_{arm}": int(metrics.get("n_signals") or compute.get("n_signals") or 0),
        f"{prefix}activations_{arm}": int(
            metrics.get("n_activations") or compute.get("n_activations") or 0
        ),
        f"{prefix}width_{arm}": float(metrics.get("mean_route_width") or 0.0),
        f"{prefix}routes_{arm}": int(metrics.get("n_route_decisions") or 0),
        f"{prefix}clock_{arm}": int(report.get("clock") or 0),
    }
    if organism is not None:
        fan = _output_middle_counts(organism)
        fields[f"{prefix}out_middle_{arm}"] = int(sum(fan.values()))
        for name, count in sorted(fan.items()):
            fields[f"{prefix}{name}_{arm}"] = int(count)
        acts = (report.get("compute") or {}).get("activations_by_module") or {}
        for name, count in sorted(acts.items()):
            fields[f"{prefix}act_{name}_{arm}"] = int(count)
    return fields


def _output_middle_counts(organism: Organism) -> Dict[str, int]:
    names = {m.id: m.name for m in organism.kernel.registry if m.name.startswith("Middle-")}
    counts = {name: 0 for name in names.values()}
    for event in organism.kernel.traces.of_kind("signal"):
        dest = event.data.get("dest")
        if event.data.get("src") == "Output" and dest in names:
            counts[names[dest]] += 1
    return counts


def _arm_summary(rows: List[Dict[str, Any]], prefix: str) -> Dict[str, Any]:
    if not rows:
        return {}
    out: Dict[str, Any] = {}
    for arm in ("F", "S", "R", "P"):
        mse = [float(r[f"{prefix}mse_{arm}"]) for r in rows]
        signals = [float(r[f"{prefix}signals_{arm}"]) for r in rows]
        acts = [float(r[f"{prefix}activations_{arm}"]) for r in rows]
        out[arm] = {
            "mean_mse": _mean(mse),
            "median_mse": statistics.median(mse),
            "mean_signals": _mean(signals),
            "mean_activations": _mean(acts),
        }
        if arm != "F":
            width = [float(r[f"{prefix}width_{arm}"]) for r in rows]
            out[arm]["mean_route_width"] = _mean(width)
    out["P_vs_F"] = _contrast(rows, prefix, "P", "F")
    out["R_vs_F"] = _contrast(rows, prefix, "R", "F")
    out["S_vs_F"] = _contrast(rows, prefix, "S", "F")
    out["R_vs_S"] = _contrast(rows, prefix, "R", "S")
    out["P_vs_R"] = _contrast(rows, prefix, "P", "R")
    return out


def _contrast(rows: List[Dict[str, Any]], prefix: str, left: str, right: str) -> Dict[str, Any]:
    mse_l = [float(r[f"{prefix}mse_{left}"]) for r in rows]
    mse_r = [float(r[f"{prefix}mse_{right}"]) for r in rows]
    sig_l = [float(r[f"{prefix}signals_{left}"]) for r in rows]
    sig_r = [float(r[f"{prefix}signals_{right}"]) for r in rows]
    deltas = [_delta(b, a) for a, b in zip(mse_l, mse_r)]
    sig_ratios = [a / b if b else 0.0 for a, b in zip(sig_l, sig_r)]
    return {
        "mean_delta_mse": _mean(deltas),
        "median_delta_mse": statistics.median(deltas),
        "positive_mse_pairs": sum(1 for d in deltas if d > 0),
        "mean_signal_ratio": _mean(sig_ratios),
        "fewer_signal_pairs": sum(1 for a, b in zip(sig_l, sig_r) if a < b),
        "n": len(rows),
    }


def _delta(baseline: float, candidate: float) -> float:
    if baseline == 0:
        return 0.0
    return (baseline - candidate) / baseline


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
