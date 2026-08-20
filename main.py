"""cognition-v2 entry point.

Usage:
    python main.py run experiments/v2-001.yaml
    python main.py run experiments/protocols/v2-002.yaml
    python main.py validate
    python main.py inspect-run experiments/runs/<dir>
    python main.py compare-phase2
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import torch
import yaml

from environments import make_environment
from experiments.report import write_run
from kernel.routing import RoutingConfig
from organism import FeatureFlags, LearnableGeometryConfig, Organism, OrganismConfig, RadialTimescales
from storage.hashing import complete_state_hash, complete_trace_hash, protocol_hash, source_hash
from substrate.plasticity import PlasticityConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cognition-v2")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run_p = sub.add_parser("run", help="run an experiment protocol YAML")
    run_p.add_argument("protocol", type=Path, nargs="?", default=None)
    run_p.add_argument("--ticks", type=int, default=None, help="override YAML outer steps")
    run_p.add_argument("--resume", type=Path, default=None, help="resume a previous run directory")
    run_p.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="save live resume bundle every N outer steps (0 = off)",
    )
    _add_observe_flags(run_p)
    sub.add_parser("validate", help="run in-process Phase 0 substrate checks")
    sub.add_parser(
        "confirm-phase1",
        help="paired multi-seed in-distribution confirmation (lr_pred frozen at 0.001)",
    )
    sub.add_parser(
        "transfer-phase1",
        help="fresh-state W_pred transplant: T1 same cycle, T2 phase shift, T3 new permutation",
    )
    sub.add_parser(
        "compare-phase2",
        help="matched F/S/R/P routing arms (flood vs sparse-random vs H vs [H;P]); lr_pred stays 0.001",
    )
    sub.add_parser(
        "compare-phase3",
        help="matched F/L retention arms (fixed leak vs learnable r); lr_pred stays 0.001",
    )
    sub.add_parser(
        "compare-phase4",
        help="matched frozen topology vs CREATE/CONNECT/CLONE/RETIRE; lr_pred stays 0.001",
    )
    sub.add_parser(
        "compare-phase4b",
        help="matched F/R/A reach actuators (frozen vs random vs adaptive); lr_pred stays 0.001",
    )
    sub.add_parser(
        "confirm-local-p1",
        help="matched local-sphere P vs F prediction (lr_pred stays 0.001); windowed MSE + fresh-state transfer",
    )
    up = sub.add_parser(
        "compare-upgrade",
        help="matched B/R/G upgrade arms (baseline vs radial-only vs geometry-only); lr_pred stays 0.001",
    )
    up.add_argument("--seeds", type=str, default=None, help="comma-separated seeds")
    up.add_argument("--ticks", type=int, default=None, help="outer environment steps")
    up.add_argument("--resume", type=Path, default=None, help="resume a previous compare directory")
    up.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="save live resume bundle every N outer steps (0 = off)",
    )
    _add_observe_flags(up)
    inspect_p = sub.add_parser(
        "inspect-run",
        help="print cued-mode / attractor keys from a finished run directory (no organism)",
    )
    inspect_p.add_argument("run_dir", type=Path)
    return parser


def _add_observe_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--live",
        action="store_true",
        help="human live monitor; does not enter the organism or change hashes",
    )
    parser.add_argument(
        "--every",
        type=int,
        default=50,
        help="live monitor period in environment steps (default 50)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="deeper live diagnostics (activation bars)",
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "run":
        protocol = args.protocol
        if protocol is None and args.resume is not None:
            from experiments.resume import RESUME_NAME, live_dir, resolve_run_dir

            meta = json.loads(
                (live_dir(resolve_run_dir(args.resume)) / RESUME_NAME).read_text(
                    encoding="utf-8"
                )
            )
            protocol = Path(meta["protocol_path"])
        if protocol is None:
            parser.error("run requires a protocol path or --resume")
        return run_protocol(
            protocol,
            live=bool(args.live),
            every=int(args.every),
            verbose=bool(args.verbose),
            ticks=args.ticks,
            resume=args.resume,
            checkpoint_every=int(args.checkpoint_every or 0),
        )
    if args.cmd == "validate":
        return run_validate()
    if args.cmd == "confirm-phase1":
        from experiments.phase1_confirm import run_confirmation

        return run_confirmation()
    if args.cmd == "transfer-phase1":
        from experiments.phase1_transfer import run_transfer

        return run_transfer()
    if args.cmd == "compare-phase2":
        from experiments.phase2_compare import run_comparison

        return run_comparison()
    if args.cmd == "compare-phase3":
        from experiments.phase3_compare import run_comparison

        return run_comparison()
    if args.cmd == "compare-phase4":
        from experiments.phase4_compare import run_comparison

        return run_comparison()
    if args.cmd == "compare-phase4b":
        from experiments.phase4b_compare import run_comparison

        return run_comparison()
    if args.cmd == "confirm-local-p1":
        from experiments.local_p1_confirm import run_confirmation

        return run_confirmation()
    if args.cmd == "compare-upgrade":
        from experiments.live_monitor import parse_seed_list
        from experiments.upgrade_compare import run_comparison

        seeds = parse_seed_list(args.seeds) if args.seeds else None
        return run_comparison(
            seeds=seeds,
            ticks=args.ticks,
            live=bool(args.live),
            every=int(args.every),
            verbose=bool(args.verbose),
            resume=args.resume,
            checkpoint_every=int(args.checkpoint_every or 0),
        )
    if args.cmd == "inspect-run":
        from experiments.inspect_run import run_inspect

        return run_inspect(args.run_dir)
    return 2


def load_protocol(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def config_from_protocol(spec: Dict[str, Any]) -> OrganismConfig:
    org = spec.get("organism") or {}
    feat = spec.get("features") or {}
    routing = _routing_from_protocol(spec)
    flags = FeatureFlags(
        plasticity=bool(feat.get("plasticity", False)),
        learned_routing=routing.learned,
        workbench_create=bool(feat.get("workbench_create", False)),
        workbench_connect=bool(feat.get("workbench_connect", False)),
        workbench_clone=bool(feat.get("workbench_clone", False)),
        workbench_retire=bool(feat.get("workbench_retire", False)),
        workbench_resize=bool(feat.get("workbench_resize", False)),
        workbench_compose=bool(feat.get("workbench_compose", False)),
        program_modules=bool(feat.get("program_modules", False)),
        radial_timescales=bool(feat.get("radial_timescales", False)),
        learnable_geometry=bool(feat.get("learnable_geometry", False)),
    )
    return OrganismConfig(
        seed=int(spec.get("seed", 0)),
        core_sizes=tuple(org.get("cores", (100, 100, 100))),
        middle_sizes=tuple(org.get("middles", (200, 200, 500, 500))),
        input_size=int(org.get("input_size", 100)),
        output_size=int(org.get("output_size", 100)),
        meta_size=int(org.get("meta_size", 100)),
        max_middle=int(org.get("max_middle", 10)),
        flags=flags,
        plasticity=_plasticity_from_protocol(spec, flags.plasticity),
        routing=routing,
        radial=_radial_from_protocol(spec),
        geometry=_geometry_from_protocol(spec),
    )


def _radial_from_protocol(spec: Dict[str, Any]) -> RadialTimescales:
    raw = spec.get("radial") or {}
    return RadialTimescales(
        core_leak_scale=float(raw.get("core_leak_scale", 0.25)),
        middle_leak_scale=float(raw.get("middle_leak_scale", 1.0)),
        outer_leak_scale=float(raw.get("outer_leak_scale", 2.0)),
        core_lr_scale=float(raw.get("core_lr_scale", 0.1)),
        middle_lr_scale=float(raw.get("middle_lr_scale", 1.0)),
        outer_lr_scale=float(raw.get("outer_lr_scale", 4.0)),
    )


def _geometry_from_protocol(spec: Dict[str, Any]) -> LearnableGeometryConfig:
    raw = spec.get("geometry") or {}
    return LearnableGeometryConfig(
        lr_geom=float(raw.get("lr_geom", 1.0e-4)),
        knn_recompute_every=int(raw.get("knn_recompute_every", 8)),
        knn_algorithm=str(raw.get("knn_algorithm", "exact_knn_v1")),
    )


def _routing_from_protocol(spec: Dict[str, Any]) -> RoutingConfig:
    raw = spec.get("routing") or {}
    mode = str(raw.get("mode", "fixed"))
    return RoutingConfig(
        mode=mode,
        lr_route=float(raw.get("lr_route", 1.0e-3)),
        threshold=float(raw.get("threshold", 0.0)),
    )


def _plasticity_from_protocol(spec: Dict[str, Any], enabled: bool) -> PlasticityConfig:
    raw = spec.get("plasticity") or {}
    return PlasticityConfig(
        enabled=enabled,
        lr_pred=float(raw.get("lr_pred", 1.0e-3 if enabled else 0.0)),
        lr_r=float(raw.get("lr_r", 0.0)),
        lr_recon=float(raw.get("lr_recon", 0.0)),
        lr_hebb=float(raw.get("lr_hebb", 0.0)),
        hebb_decay=float(raw.get("hebb_decay", 1.0e-4)),
        homeostatic_rate=float(raw.get("homeostatic_rate", 0.0)),
        homeostatic_target=float(raw.get("homeostatic_target", 0.3)),
        max_delta=float(raw.get("max_delta", 1.0e-2)),
        lr_goal_actuator=float(raw.get("lr_goal_actuator", 0.0)),
        actuator_exploration=float(raw.get("actuator_exploration", 0.0)),
        actuator_action_dims=int(raw.get("actuator_action_dims", 0)),
    )


def simulate(
    organism: Organism,
    env: Any,
    ticks: int,
    inner: int,
    live: Any = None,
    start_step: int = 0,
    skip_reset: bool = False,
    metrics_rows: list | None = None,
    checkpoint_every: int = 0,
    checkpoint_fn: Any = None,
    output_log: list | None = None,
    state_log: list | None = None,
) -> list[dict]:
    last_only = bool(getattr(env, "one_action_per_step", False))
    snap_state = None
    if state_log is not None:
        from experiments.mode_decode import snapshot_mode_state

        snap_state = snapshot_mode_state
    if skip_reset:
        metrics_rows = list(metrics_rows or [])
    else:
        obs = env.reset()
        organism.inject(obs)
        metrics_rows = []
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
            if snap_state is not None and state_log is not None:
                row = snap_state(organism, env, step_i)
                if row is not None:
                    state_log.append(row)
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
            row = {"step": step_i, **env.metrics()}
            metrics_rows.append(row)
            if live is not None:
                live.maybe_emit(
                    organism,
                    env,
                    step=step_i,
                    ticks=ticks,
                    output=last_output,
                    events=last_events,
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
                checkpoint_fn(completed, metrics_rows)
            if finished:
                break
    except KeyboardInterrupt:
        if checkpoint_fn is not None and not in_step and completed > int(start_step):
            checkpoint_fn(completed, metrics_rows)
        from experiments.resume import ExperimentInterrupted

        raise ExperimentInterrupted(Path("."), "") from None
    return metrics_rows


def run_protocol(
    path: Path,
    *,
    live: bool = False,
    every: int = 50,
    verbose: bool = False,
    ticks: int | None = None,
    resume: Path | None = None,
    checkpoint_every: int = 0,
) -> int:
    from experiments.resume import (
        ExperimentInterrupted,
        load_experiment,
        resume_command,
        save_experiment,
    )

    spec = load_protocol(path)
    spec = dict(spec)
    from experiments.report import stamp_ticks

    used_ticks = stamp_ticks(spec, ticks)
    # Freeze provenance before constructing the organism so a long run
    # cannot hash source that was edited after start.
    run_source_hash = source_hash()
    run_protocol_hash = protocol_hash(spec)
    cfg = config_from_protocol(spec)
    organism = Organism(cfg)
    from experiments.retention_metrics import snapshot_r

    r_initial = snapshot_r(organism)
    env_spec = dict(spec.get("environment") or {})
    env_type = env_spec.pop("type", "signal_prediction")
    env = make_environment(
        env_type,
        seed=int(spec.get("seed", 0)),
        input_size=cfg.input_size,
        **env_spec,
    )
    ticks = used_ticks
    inner = int(spec.get("inner_ticks", 6))
    name = spec.get("name", path.stem)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path("experiments") / "runs" / f"{name}-{stamp}"
    start_step = 0
    skip_reset = False
    metrics_rows: list[dict] = []
    output_log: list = []
    state_log: list = []
    start_hash = complete_state_hash(organism.kernel)
    arm_name = str(spec.get("name", path.stem))
    seed_n = int(spec.get("seed", 0))
    if resume is not None:
        from storage.hashing import substrate_config_hash

        loaded = load_experiment(
            resume,
            organism=organism,
            env=env,
            expected={
                "source_hash": run_source_hash,
                "protocol_hash": run_protocol_hash,
                "substrate_config_hash": substrate_config_hash(cfg),
                "seed": seed_n,
                "arm": arm_name,
                "target_ticks": ticks,
                "inner_ticks": inner,
            },
        )
        out_dir = Path(resume) if (Path(resume) / "live").exists() else Path(resume)
        from experiments.resume import resolve_run_dir

        out_dir = resolve_run_dir(resume)
        start_step = int(loaded["completed_step"])
        skip_reset = True
        metrics_rows = list(loaded["metrics_rows"])
        output_log = list(loaded.get("output_log") or [])
        state_log = list(loaded.get("state_log") or [])
        start_hash = str(loaded.get("start_hash") or start_hash)
    out_dir.mkdir(parents=True, exist_ok=True)
    monitor = None
    if live:
        from experiments.live_monitor import LiveMonitor

        monitor = LiveMonitor(
            enabled=True,
            every=every,
            verbose=verbose,
            seed=seed_n,
            arm=arm_name,
        )
        if skip_reset:
            monitor._last_signal_count = int(organism.kernel.resources.signal_count)
            for module in organism.kernel.registry:
                monitor._last_activation_counts[module.id] = int(
                    getattr(module, "_activation_count", 0)
                )

    def _ckpt(completed: int, rows: list, _mses: list | None = None) -> None:
        from experiments.resume import save_experiment as _save

        _save(
            out_dir,
            organism=organism,
            env=env,
            completed_step=completed,
            target_ticks=ticks,
            inner_ticks=inner,
            metrics_rows=rows,
            output_log=output_log,
            state_log=state_log,
            resume_meta={
                "kind": "run",
                "source_hash": run_source_hash,
                "protocol_hash": run_protocol_hash,
                "seed": seed_n,
                "arm": arm_name,
                "start_hash": start_hash,
                "protocol_path": str(path),
            },
        )
        print(f"[checkpoint] seed={seed_n} arm={arm_name} step={completed}/{ticks}")
        print(f"Resume with:\n  {resume_command(out_dir, kind='run')}")

    try:
        metrics_rows = simulate(
            organism,
            env,
            ticks,
            inner,
            live=monitor,
            start_step=start_step,
            skip_reset=skip_reset,
            metrics_rows=metrics_rows,
            checkpoint_every=checkpoint_every,
            checkpoint_fn=_ckpt if checkpoint_every else None,
            output_log=output_log,
            state_log=state_log,
        )
    except ExperimentInterrupted as exc:
        _ckpt(len(metrics_rows), metrics_rows)
        print(f"Saved:\n{out_dir / 'live' / 'resume.json'}")
        print(f"Resume with:\n  {resume_command(out_dir, kind='run')}")
        del exc
        return 130
    from experiments.attractor import attractor_metrics
    from experiments.mode_decode import mode_decode_metrics, mode_decode_report

    decode = mode_decode_report(state_log) if state_log else None
    extra = dict(attractor_metrics(output_log))
    extra.update(mode_decode_metrics(decode))
    report = write_run(
        out_dir=out_dir,
        protocol_path=path,
        spec=spec,
        organism=organism,
        env=env,
        start_hash=start_hash,
        metrics_rows=metrics_rows,
        run_source_hash=run_source_hash,
        run_protocol_hash=run_protocol_hash,
        extra_metrics=extra,
        r_initial=r_initial,
        mode_decode=decode,
    )
    print(json.dumps(report, indent=2))
    print(f"wrote {out_dir}")
    return 0


def run_validate() -> int:
    """Mechanical Phase 0 checks used when pytest is not being invoked."""
    from kernel.errors import HarmonicViolation, ProtectedViolation
    from organism.config import tiny_config
    from substrate.binary_vm import Instruction, Opcode
    from substrate.connections import harmonic_project, harmonic_ratio

    failures: list[str] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        if not cond:
            failures.append(f"{name}: {detail or 'failed'}")

    # Harmonic fan.
    src = torch.tensor([0.0, 1.0, 2.0, 3.0])
    up = harmonic_project(src, 4, 8, 1.0)
    check("fan-up", torch.equal(up, torch.tensor([0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0])))
    down = harmonic_project(torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]), 8, 4, 1.0)
    check("fan-down", torch.allclose(down, torch.tensor([0.5, 2.5, 4.5, 6.5])))
    try:
        harmonic_ratio(100, 350)
        check("reject-350", False, "100↔350 should be illegal")
    except HarmonicViolation:
        check("reject-350", True)

    # Determinism + routing + protected retire.
    a = Organism(tiny_config(7))
    b = Organism(tiny_config(7))
    impulse = torch.tensor([1.0, 0.0, 0.0, 0.0])
    a.inject(impulse)
    b.inject(impulse)
    a.run_ticks(8)
    b.run_ticks(8)
    check(
        "determinism-state",
        complete_state_hash(a.kernel) == complete_state_hash(b.kernel),
    )
    check(
        "determinism-traces",
        complete_trace_hash(a.kernel.traces) == complete_trace_hash(b.kernel.traces),
    )
    check("signals-moved", any(e.kind == "signal" for e in a.kernel.traces.events))
    check("output-emitted", any(e.kind == "output" for e in a.kernel.traces.events))
    core = a.kernel.registry.require("Core-0")
    result = a.kernel.submit_workbench(Instruction(Opcode.RETIRE, (core.id,)))
    check("protected-retire-blocked", result.ok is False)
    try:
        a.kernel.retire(core.id)
        check("protected-direct-retire", False, "kernel.retire should refuse a core")
    except (ProtectedViolation, Exception) as exc:
        check("protected-direct-retire", "protected" in str(exc).lower() or type(exc).__name__ == "ProtectedViolation")

    if failures:
        print("VALIDATE FAILED")
        for item in failures:
            print(f"  - {item}")
        return 1
    print("Phase 0 substrate validation passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
