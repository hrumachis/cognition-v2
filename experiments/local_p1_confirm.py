"""Local-P1 confirmation: matched P vs F on the local-sphere substrate.

Hypothesis: local prediction plasticity has lower next-activation error
than a frozen local predictor. lr_pred stays 0.001. Transfer implants
w_pred_self + W_pred_local into a fresh organism on a new stream.
"""

from __future__ import annotations

import copy
import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from environments import make_environment
from experiments.phase1_transfer import extract_w_pred, implant_w_pred
from experiments.report import write_run
from main import config_from_protocol, load_protocol, simulate
from organism import Organism
from storage.hashing import complete_state_hash, protocol_hash, source_hash

CONFIRM_SEEDS = [1, 2, 3, 4, 5, 11, 21, 42, 73, 101]
LR_PRED = 0.001
WINDOWS = (100, 500, 1000, 2000, 5000, 10000, 20000)
TRANSFER_TICKS = 1000
TRANSFER_SEQUENCE_SEED = 99
TEMPLATE_P = Path("experiments") / "v2-007-P.yaml"
TEMPLATE_F = Path("experiments") / "v2-007-F.yaml"


def run_confirmation() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_root = Path("experiments") / "runs" / f"local-p1-confirm-{stamp}"
    out_root.mkdir(parents=True, exist_ok=True)
    src_hash = source_hash()
    template_p = load_protocol(TEMPLATE_P)
    template_f = load_protocol(TEMPLATE_F)
    pair_rows: List[Dict[str, Any]] = []
    window_rows: List[Dict[str, Any]] = []
    transfer_rows: List[Dict[str, Any]] = []
    for seed in CONFIRM_SEEDS:
        frozen, win_f, _ = _execute(
            template_f,
            seed=seed,
            lr_pred=0.0,
            name=f"lp1-{seed}-F",
            out_dir=out_root / "online" / f"{seed}-F",
            source=src_hash,
            protocol_path=TEMPLATE_F,
        )
        plastic, win_p, organism_p = _execute(
            template_p,
            seed=seed,
            lr_pred=LR_PRED,
            name=f"lp1-{seed}-P",
            out_dir=out_root / "online" / f"{seed}-P",
            source=src_hash,
            protocol_path=TEMPLATE_P,
            keep_organism=True,
        )
        row = _pair_row(seed, frozen, plastic)
        row.update(_window_deltas(win_f, win_p))
        pair_rows.append(row)
        window_rows.append({"seed": seed, "arm": "F", **win_f})
        window_rows.append({"seed": seed, "arm": "P", **win_p})
        print(
            json.dumps(
                {
                    "seed": seed,
                    "mse_F": row["mse_F"],
                    "mse_P": row["mse_P"],
                    "delta": row["delta"],
                    "mse_20000_F": win_f.get("mse_20000"),
                    "mse_20000_P": win_p.get("mse_20000"),
                }
            )
        )
        trow = _transfer_seed(
            template_p,
            seed=seed,
            trained=organism_p,
            source=src_hash,
            out_root=out_root,
        )
        transfer_rows.append(trow)
        del organism_p
        print(json.dumps({"seed": seed, "transfer": trow}, default=str))

    summary = {
        "lr_pred": LR_PRED,
        "seeds": CONFIRM_SEEDS,
        "windows": list(WINDOWS),
        "n_pairs": len(pair_rows),
        "mean_delta": _mean(r["delta"] for r in pair_rows),
        "median_delta": statistics.median(r["delta"] for r in pair_rows) if pair_rows else 0.0,
        "positive_pairs": sum(1 for r in pair_rows if r["delta"] > 0),
        "mean_mse_P": _mean(r["mse_P"] for r in pair_rows),
        "mean_mse_F": _mean(r["mse_F"] for r in pair_rows),
        "mean_tail_P": _mean(r["mse_tail_P"] for r in pair_rows),
        "mean_tail_F": _mean(r["mse_tail_F"] for r in pair_rows),
        "windows_mean": _window_means(window_rows),
        "transfer": _transfer_summary(transfer_rows),
        "source_hash": src_hash,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "question": "Does local prediction plasticity beat a frozen local predictor?",
        "method": (
            "matched P/F on local-sphere-v1; same seed/weights/topology/stream; "
            "lr_pred=0.001 vs 0; windowed internal MSE; "
            "fresh-state transplant of w_pred_self+W_pred_local onto sequence_seed=99"
        ),
        "developmental_overnight": {
            "seed": 42,
            "mse_P": 0.015360515407699022,
            "mse_F": 1.4187242178078368,
            "runs": [
                "experiments/runs/local-p1-overnight-P-20260819T152206Z",
                "experiments/runs/local-p1-overnight-F-20260819T154011Z",
            ],
        },
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv(out_root / "online.csv", pair_rows)
    _write_csv(out_root / "windows.csv", window_rows)
    _write_csv(out_root / "transfer.csv", transfer_rows)
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_root}")
    return 0


def window_means(step_mses: Sequence[Optional[float]], windows: Sequence[int] = WINDOWS) -> Dict[str, float]:
    """Mean internal MSE in (prev, w] outer steps. Empty windows are omitted."""
    out: Dict[str, float] = {}
    prev = 0
    n = len(step_mses)
    for w in windows:
        if w > n:
            break
        chunk = [float(m) for m in step_mses[prev:w] if m is not None]
        if chunk:
            out[f"mse_{w}"] = sum(chunk) / len(chunk)
        cum = [float(m) for m in step_mses[:w] if m is not None]
        if cum:
            out[f"mse_cum_{w}"] = sum(cum) / len(cum)
        prev = w
    return out


def simulate_windowed(
    organism: Organism,
    env: Any,
    ticks: int,
    inner: int,
    on_step: Optional[Callable[[Organism, int], None]] = None,
    live: Any = None,
    start_step: int = 0,
    skip_reset: bool = False,
    metrics_rows: Optional[list] = None,
    step_mses: Optional[list] = None,
    checkpoint_every: int = 0,
    checkpoint_fn: Optional[Callable[[int, list, list], None]] = None,
    output_log: Optional[list] = None,
) -> tuple[list[dict], list[Optional[float]]]:
    last_only = bool(getattr(env, "one_action_per_step", False))
    if skip_reset:
        metrics_rows = list(metrics_rows or [])
        step_mses = list(step_mses or [])
    else:
        obs = env.reset()
        organism.inject(obs)
        metrics_rows = []
        step_mses = []
    cursor = len(organism.kernel.traces.prediction_mse_log)
    log = organism.kernel.traces.prediction_mse_log
    completed = int(start_step)
    in_step = False
    try:
        for step_i in range(int(start_step), ticks):
            in_step = True
            outputs = organism.step(inner_ticks=inner)
            chosen = outputs[-1:] if last_only and outputs else outputs
            last_events: list[Any] = []
            last_output = chosen[-1] if chosen else None
            if output_log is not None and last_output is not None:
                output_log.append(last_output.detach().cpu().flatten().clone())
            for payload in chosen:
                events = env.receive(payload)
                last_events.extend(events)
                for event in events:
                    fact = getattr(event, "payload", None)
                    if fact is not None:
                        organism.inject_state(fact)
                    data = getattr(event, "data", None) or {}
                    if "progress" in data:
                        organism.apply_actuator_progress(float(data["progress"]))
            new = log[cursor:]
            cursor = len(log)
            step_mse = (sum(new) / len(new)) if new else None
            step_mses.append(step_mse)
            row = {"step": step_i, **env.metrics(), "internal_mse_step": step_mse}
            metrics_rows.append(row)
            if on_step is not None:
                on_step(organism, step_i)
            if live is not None:
                live.maybe_emit(
                    organism,
                    env,
                    step=step_i,
                    ticks=ticks,
                    output=last_output,
                    events=last_events,
                    internal_mse=step_mse,
                )
            finished = bool(env.done())
            if not finished:
                nxt = env.observe()
                if nxt is None:
                    finished = True
                else:
                    organism.inject(nxt)
            in_step = False
            completed = step_i + 1
            if (
                checkpoint_fn is not None
                and int(checkpoint_every) > 0
                and completed % int(checkpoint_every) == 0
            ):
                checkpoint_fn(completed, metrics_rows, step_mses)
            if finished:
                break
    except KeyboardInterrupt:
        if checkpoint_fn is not None and not in_step and completed > int(start_step):
            checkpoint_fn(completed, metrics_rows, step_mses)
        from experiments.resume import ExperimentInterrupted

        raise ExperimentInterrupted(Path("."), "") from None
    return metrics_rows, step_mses


def _execute(
    template: Dict[str, Any],
    *,
    seed: int,
    lr_pred: float,
    name: str,
    out_dir: Path,
    source: str,
    protocol_path: Path,
    keep_organism: bool = False,
) -> tuple[Dict[str, Any], Dict[str, float], Optional[Organism]]:
    spec = copy.deepcopy(template)
    spec["seed"] = seed
    spec["name"] = name
    spec.setdefault("plasticity", {})
    spec["plasticity"]["lr_pred"] = lr_pred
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
    n_ticks = int(spec.get("ticks", 20000))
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
    report["metrics"].update(windows)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    kept = organism if keep_organism else None
    return report, windows, kept


def _transfer_seed(
    template: Dict[str, Any],
    *,
    seed: int,
    trained: Organism,
    source: str,
    out_root: Path,
) -> Dict[str, Any]:
    weights = extract_w_pred(trained)
    learned = _eval_fresh(
        template,
        seed=seed,
        lr_pred=0.0,
        env_kw={"sequence_seed": TRANSFER_SEQUENCE_SEED, "length": TRANSFER_TICKS},
        ticks=TRANSFER_TICKS,
        w_pred=weights,
        name=f"lp1-T-{seed}-P",
        out_dir=out_root / "transfer" / f"{seed}-P",
        source=source,
        protocol_path=TEMPLATE_P,
    )
    frozen = _eval_fresh(
        template,
        seed=seed,
        lr_pred=0.0,
        env_kw={"sequence_seed": TRANSFER_SEQUENCE_SEED, "length": TRANSFER_TICKS},
        ticks=TRANSFER_TICKS,
        w_pred=None,
        name=f"lp1-T-{seed}-F",
        out_dir=out_root / "transfer" / f"{seed}-F",
        source=source,
        protocol_path=TEMPLATE_F,
    )
    mse_p = float(learned["metrics"]["internal_prediction_mse"])
    mse_f = float(frozen["metrics"]["internal_prediction_mse"])
    return {
        "seed": seed,
        "mse_P": mse_p,
        "mse_F": mse_f,
        "delta": _delta(mse_f, mse_p),
        "clock_P": int(learned.get("clock") or 0),
        "clock_F": int(frozen.get("clock") or 0),
    }


def _eval_fresh(
    template: Dict[str, Any],
    *,
    seed: int,
    lr_pred: float,
    env_kw: Dict[str, Any],
    ticks: int,
    w_pred: Optional[Dict[int, Dict]],
    name: str,
    out_dir: Path,
    source: str,
    protocol_path: Path,
) -> Dict[str, Any]:
    spec = copy.deepcopy(template)
    spec["seed"] = seed
    spec["name"] = name
    spec["ticks"] = ticks
    spec.setdefault("plasticity", {})
    spec["plasticity"]["lr_pred"] = lr_pred
    spec["plasticity"]["lr_r"] = 0
    spec.setdefault("environment", {})
    spec["environment"].update(env_kw)
    spec.setdefault("features", {})
    spec["features"]["plasticity"] = True
    cfg = config_from_protocol(spec)
    organism = Organism(cfg)
    if w_pred is not None:
        implant_w_pred(organism, w_pred)
    assert organism.kernel.clock == 0
    env_spec = dict(spec.get("environment") or {})
    env_type = env_spec.pop("type", "signal_prediction")
    env = make_environment(
        env_type,
        seed=seed,
        input_size=cfg.input_size,
        **env_spec,
    )
    start_hash = complete_state_hash(organism.kernel)
    metrics_rows = simulate(organism, env, ticks, int(spec.get("inner_ticks", 6)))
    return write_run(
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


def _pair_row(seed: int, frozen: Dict[str, Any], plastic: Dict[str, Any]) -> Dict[str, Any]:
    mse_f = float(frozen["metrics"]["internal_prediction_mse"])
    mse_p = float(plastic["metrics"]["internal_prediction_mse"])
    return {
        "seed": seed,
        "mse_F": mse_f,
        "mse_P": mse_p,
        "delta": _delta(mse_f, mse_p),
        "mse_tail_F": float(frozen["metrics"]["internal_prediction_mse_tail"]),
        "mse_tail_P": float(plastic["metrics"]["internal_prediction_mse_tail"]),
        "delta_tail": _delta(
            float(frozen["metrics"]["internal_prediction_mse_tail"]),
            float(plastic["metrics"]["internal_prediction_mse_tail"]),
        ),
        "params": int((frozen.get("telemetry") or {}).get("parameter_count") or 0),
    }


def _window_deltas(win_f: Dict[str, float], win_p: Dict[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for w in WINDOWS:
        key = f"mse_{w}"
        if key in win_f and key in win_p:
            out[f"delta_{w}"] = _delta(win_f[key], win_p[key])
            out[f"{key}_F"] = win_f[key]
            out[f"{key}_P"] = win_p[key]
    return out


def _window_means(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for arm in ("F", "P"):
        arm_rows = [r for r in rows if r.get("arm") == arm]
        for w in WINDOWS:
            key = f"mse_{w}"
            vals = [float(r[key]) for r in arm_rows if key in r]
            if vals:
                out[f"mean_{key}_{arm}"] = sum(vals) / len(vals)
    return out


def _transfer_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    return {
        "mean_delta": _mean(r["delta"] for r in rows),
        "positive_pairs": sum(1 for r in rows if r["delta"] > 0),
        "n_pairs": len(rows),
        "mean_mse_P": _mean(r["mse_P"] for r in rows),
        "mean_mse_F": _mean(r["mse_F"] for r in rows),
        "eval_ticks": TRANSFER_TICKS,
        "sequence_seed": TRANSFER_SEQUENCE_SEED,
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
