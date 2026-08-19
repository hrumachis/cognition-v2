"""Phase 4B matched arms: frozen vs random vs adaptive reach actuators.

F — frozen env.output head
R — exploration only (matched σ)
A — goal-relative actuator update at the same σ

Same seed, weights, topology, reach stream, lr_pred=0.001, fixed routing.
No Workbench, no GoalManager, no planner. Decisive comparison is A>R.
"""

from __future__ import annotations

import copy
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import torch

from environments import make_environment
from experiments.report import write_run
from kernel.sockets import ENV_OUTPUT
from main import config_from_protocol, load_protocol, simulate
from organism import Organism
from storage.hashing import complete_state_hash, protocol_hash, source_hash

CONFIRM_SEEDS = [1, 2, 3, 4, 5, 11, 21, 42, 73, 101]
LR_PRED = 0.001
LR_GOAL = 0.001
SIGMA = 0.05
TRANSFER_ENV = {"target_seed": 99}
ARMS = (
    {
        "name": "F",
        "path": Path("experiments") / "v2-006-F.yaml",
        "lr_goal_actuator": 0.0,
        "actuator_exploration": 0.0,
    },
    {
        "name": "R",
        "path": Path("experiments") / "v2-006-R.yaml",
        "lr_goal_actuator": 0.0,
        "actuator_exploration": SIGMA,
    },
    {
        "name": "A",
        "path": Path("experiments") / "v2-006-A.yaml",
        "lr_goal_actuator": LR_GOAL,
        "actuator_exploration": SIGMA,
    },
)


def run_comparison() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_root = Path("experiments") / "runs" / f"phase4b-compare-{stamp}"
    out_root.mkdir(parents=True, exist_ok=True)
    src_hash = source_hash()
    templates = {arm["name"]: load_protocol(arm["path"]) for arm in ARMS}
    online_rows: List[Dict[str, Any]] = []
    transfer_rows: List[Dict[str, Any]] = []
    for seed in CONFIRM_SEEDS:
        pair: Dict[str, Any] = {"seed": seed}
        trained: Dict[str, Organism] = {}
        for arm in ARMS:
            name = arm["name"]
            report, organism = _execute(
                templates[name],
                seed=seed,
                name=f"p4b-{seed}-{name}",
                out_dir=out_root / "online" / f"{seed}-{name}",
                source=src_hash,
                protocol_path=arm["path"],
                lr_goal_actuator=float(arm["lr_goal_actuator"]),
                actuator_exploration=float(arm["actuator_exploration"]),
            )
            trained[name] = organism
            pair.update(_arm_fields(name, report))
        pair["delta_dist_AR"] = _dist_delta(float(pair["dist_R"]), float(pair["dist_A"]))
        pair["delta_dist_AF"] = _dist_delta(float(pair["dist_F"]), float(pair["dist_A"]))
        pair["delta_reach_AR"] = float(pair["reach_A"]) - float(pair["reach_R"])
        online_rows.append(pair)
        print(
            json.dumps(
                {
                    "seed": seed,
                    "dist_F": pair["dist_F"],
                    "dist_R": pair["dist_R"],
                    "dist_A": pair["dist_A"],
                    "reach_F": pair["reach_F"],
                    "reach_R": pair["reach_R"],
                    "reach_A": pair["reach_A"],
                    "delta_dist_AR": pair["delta_dist_AR"],
                }
            )
        )
        trow: Dict[str, Any] = {"seed": seed}
        for arm in ARMS:
            name = arm["name"]
            report, _ = _eval_fresh(
                templates[name],
                seed=seed,
                env_kw=TRANSFER_ENV,
                actuator=extract_env_actuator(trained[name]),
                name=f"p4b-T-{seed}-{name}",
                out_dir=out_root / "transfer" / f"{seed}-{name}",
                source=src_hash,
                protocol_path=arm["path"],
            )
            trow.update(_arm_fields(name, report, prefix="T_"))
        trow["T_delta_dist_AR"] = _dist_delta(float(trow["T_dist_R"]), float(trow["T_dist_A"]))
        trow["T_delta_reach_AR"] = float(trow["T_reach_A"]) - float(trow["T_reach_R"])
        transfer_rows.append(trow)
        del trained

    summary = {
        "lr_pred": LR_PRED,
        "lr_goal_actuator": LR_GOAL,
        "actuator_exploration": SIGMA,
        "seeds": CONFIRM_SEEDS,
        "n_triples": len(online_rows),
        "online": _arm_summary(online_rows, prefix=""),
        "transfer": _arm_summary(transfer_rows, prefix="T_"),
        "source_hash": src_hash,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "question": "Can the organism pursue a local target by acting and learning from progress?",
        "method": (
            "matched F/R/A reach; same seed/weights/topology/stream/lr_pred; "
            "F frozen actuator; R exploration only; A goal-relative env.output update; "
            "transfer implants W_act,b_act into a fresh organism with learners off "
            "on unseen target_seed=99"
        ),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv(out_root / "online.csv", online_rows)
    _write_csv(out_root / "transfer.csv", transfer_rows)
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_root}")
    return 0


def extract_env_actuator(organism: Organism) -> Dict[str, torch.Tensor]:
    out = organism.output_module
    out.ensure_actuator(ENV_OUTPUT)
    return {
        "gain": out.act_gain[ENV_OUTPUT].detach().clone(),
        "b": out.act_bias[ENV_OUTPUT].detach().clone(),
    }


def implant_env_actuator(organism: Organism, packed: Dict[str, torch.Tensor]) -> None:
    out = organism.output_module
    out.ensure_actuator(ENV_OUTPUT)
    key = "gain" if "gain" in packed else "W"
    out.act_gain[ENV_OUTPUT] = packed[key].to(device=out.device, dtype=out.dtype).detach().clone()
    out.act_bias[ENV_OUTPUT] = packed["b"].to(device=out.device, dtype=out.dtype).detach().clone()
    for module in organism.kernel.registry:
        plast = getattr(module, "_plasticity", None)
        if plast is None:
            continue
        plast.config.lr_goal_actuator = 0.0
        plast.config.actuator_exploration = 0.0
        plast.config.lr_pred = 0.0
        plast.config.lr_r = 0.0
        plast.config.enabled = False
    organism.config.plasticity.lr_goal_actuator = 0.0
    organism.config.plasticity.actuator_exploration = 0.0
    organism.config.plasticity.lr_pred = 0.0
    organism.config.plasticity.enabled = False
    organism.kernel.flags.plasticity = False
    organism.config.flags.plasticity = False


def _execute(
    template: Dict[str, Any],
    *,
    seed: int,
    name: str,
    out_dir: Path,
    source: str,
    protocol_path: Path,
    lr_goal_actuator: float,
    actuator_exploration: float,
) -> tuple[Dict[str, Any], Organism]:
    spec = copy.deepcopy(template)
    spec["seed"] = seed
    spec["name"] = name
    spec.setdefault("plasticity", {})
    spec["plasticity"]["lr_pred"] = LR_PRED
    spec["plasticity"]["lr_r"] = 0
    spec["plasticity"]["lr_recon"] = 0
    spec["plasticity"]["lr_hebb"] = 0
    spec["plasticity"]["homeostatic_rate"] = 0
    spec["plasticity"]["lr_goal_actuator"] = lr_goal_actuator
    spec["plasticity"]["actuator_exploration"] = actuator_exploration
    spec["plasticity"]["actuator_action_dims"] = 2
    spec.setdefault("features", {})
    spec["features"]["plasticity"] = True
    cfg = config_from_protocol(spec)
    organism = Organism(cfg)
    env_spec = dict(spec.get("environment") or {})
    env_type = env_spec.pop("type", "reach")
    env = make_environment(
        env_type,
        seed=int(spec.get("seed", 0)),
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


def _eval_fresh(
    template: Dict[str, Any],
    *,
    seed: int,
    env_kw: Dict[str, Any],
    actuator: Dict[str, torch.Tensor],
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
    spec["plasticity"]["lr_goal_actuator"] = 0.0
    spec["plasticity"]["actuator_exploration"] = 0.0
    spec["plasticity"]["lr_recon"] = 0
    spec["plasticity"]["lr_hebb"] = 0
    spec.setdefault("environment", {})
    spec["environment"].update(env_kw)
    spec.setdefault("features", {})
    spec["features"]["plasticity"] = True
    cfg = config_from_protocol(spec)
    organism = Organism(cfg)
    implant_env_actuator(organism, actuator)
    assert organism.kernel.clock == 0
    env_spec = dict(spec.get("environment") or {})
    env_type = env_spec.pop("type", "reach")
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


def _arm_fields(arm: str, report: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    metrics = report["metrics"]
    return {
        f"{prefix}dist_{arm}": float(metrics.get("mean_distance") or 0.0),
        f"{prefix}final_{arm}": float(metrics.get("distance") or 0.0),
        f"{prefix}reach_{arm}": float(metrics.get("targets_reached") or 0.0),
        f"{prefix}rate_{arm}": float(metrics.get("reach_rate") or 0.0),
        f"{prefix}steps_{arm}": float(metrics.get("steps_per_reach") or 0.0),
        f"{prefix}eff_{arm}": float(metrics.get("path_efficiency") or 0.0),
        f"{prefix}progress_{arm}": float(metrics.get("mean_progress") or 0.0),
        f"{prefix}presented_{arm}": float(metrics.get("targets_presented") or 0.0),
        f"{prefix}sat_{arm}": float(metrics.get("actuator_sat_frac") or 0.0),
        f"{prefix}raw_{arm}": float(metrics.get("actuator_mean_raw_eps") or 0.0),
        f"{prefix}effeps_{arm}": float(metrics.get("actuator_mean_eff_eps") or 0.0),
        f"{prefix}zero_{arm}": float(metrics.get("actuator_zero_frac") or 0.0),
    }


def _dist_delta(control: float, treated: float) -> float:
    """Positive if treated mean distance is lower."""
    if control == 0:
        return 0.0
    return (control - treated) / control


def _mean(values) -> float:
    vals = list(values)
    return sum(vals) / max(1, len(vals))


def _arm_summary(rows: List[Dict[str, Any]], prefix: str) -> Dict[str, Any]:
    def col(name: str) -> List[float]:
        return [float(row[f"{prefix}{name}"]) for row in rows]

    if prefix:
        dist_ar = [float(row["T_delta_dist_AR"]) for row in rows]
        reach_ar = [float(row["T_delta_reach_AR"]) for row in rows]
    else:
        dist_ar = [float(row["delta_dist_AR"]) for row in rows]
        reach_ar = [float(row["delta_reach_AR"]) for row in rows]
    return {
        "mean_dist_F": _mean(col("dist_F")),
        "mean_dist_R": _mean(col("dist_R")),
        "mean_dist_A": _mean(col("dist_A")),
        "mean_reach_F": _mean(col("reach_F")),
        "mean_reach_R": _mean(col("reach_R")),
        "mean_reach_A": _mean(col("reach_A")),
        "mean_delta_dist_AR": _mean(dist_ar),
        "positive_dist_AR": sum(1 for x in dist_ar if x > 0),
        "mean_delta_reach_AR": _mean(reach_ar),
        "positive_reach_AR": sum(1 for x in reach_ar if x > 0),
        "mean_progress_A": _mean(col("progress_A")),
        "mean_eff_A": _mean(col("eff_A")),
        "mean_sat_R": _mean(col("sat_R")),
        "mean_sat_A": _mean(col("sat_A")),
        "mean_raw_A": _mean(col("raw_A")),
        "mean_effeps_A": _mean(col("effeps_A")),
        "mean_zero_A": _mean(col("zero_A")),
    }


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
