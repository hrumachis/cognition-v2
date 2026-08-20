"""Tracked experiment artifacts. Live tensors stay under live/ and are ignored."""

from __future__ import annotations

import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import torch

from storage.hashing import complete_state_hash, complete_trace_hash


def stamp_ticks(spec: Dict[str, Any], ticks: int | None = None) -> int:
    """Record actual outer steps vs the YAML horizon. Mutates spec."""
    yaml_ticks = int(spec.get("ticks", 32))
    used = int(ticks) if ticks is not None else yaml_ticks
    spec["ticks_yaml"] = yaml_ticks
    spec["ticks"] = used
    return used


def write_run(
    *,
    out_dir: Path,
    protocol_path: Path,
    spec: Dict[str, Any],
    organism: Any,
    env: Any,
    start_hash: str,
    metrics_rows: List[Dict[str, Any]],
    run_source_hash: str,
    run_protocol_hash: str,
    write_checkpoint: bool = True,
    extra_metrics: Dict[str, Any] | None = None,
    r_initial: Dict[int, Any] | None = None,
    mode_decode: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if write_checkpoint:
        live = out_dir / "live"
        live.mkdir(parents=True, exist_ok=True)
        organism.checkpoint(live / "checkpoint.pt")

    proto_copy = out_dir / "protocol.yaml"
    shutil.copyfile(protocol_path, proto_copy)
    if spec.get("ticks_yaml") is not None:
        (out_dir / "executed_spec.json").write_text(
            json.dumps(spec, indent=2, default=str), encoding="utf-8"
        )

    end_state = complete_state_hash(organism.kernel)
    end_trace = complete_trace_hash(organism.kernel.traces)
    telemetry = organism.kernel.snapshot_telemetry().as_dict()
    diagnostics = organism.kernel.snapshot_diagnostics().as_dict()
    env_metrics = env.metrics()
    internal = organism.kernel.traces.prediction_metrics()
    channels = organism.kernel.traces.channel_metrics()
    compute = organism.kernel.traces.compute_metrics()
    traces = organism.kernel.traces
    compute["n_signals_source"] = "trace_window"
    compute["n_activations_source"] = "trace_window"
    compute["trace_event_count"] = len(traces.events)
    compute["trace_capacity"] = int(traces.capacity)
    compute["trace_capped"] = bool(len(traces.events) >= traces.capacity)
    compute["cumulative_signal_count"] = int(organism.kernel.resources.signal_count)
    compute["cumulative_activation_count"] = int(
        sum(int(getattr(m, "_activation_count", 0)) for m in organism.kernel.registry)
    )
    from experiments.retention_metrics import r_change_metrics, r_change_report
    from experiments.upgrade_metrics import field_activity

    host_metrics = dict(field_activity(organism))
    host_metrics.update(r_change_metrics(organism, r_initial))
    retention = r_change_report(organism, r_initial)
    metrics = {
        **env_metrics,
        "external_output_next_pattern_mse": env_metrics.get("prediction_mse"),
        "external_output_next_pattern_mse_tail": env_metrics.get("prediction_mse_tail"),
        **internal,
        **channels,
        "n_activations": compute["n_activations"],
        "n_signals": compute["n_signals"],
        "n_outputs": compute["n_outputs"],
        "n_route_decisions": compute["n_route_decisions"],
        "mean_route_width": compute["mean_route_width"],
        "trace_n_signals": compute["n_signals"],
        "trace_n_activations": compute["n_activations"],
        "cumulative_signal_count": compute["cumulative_signal_count"],
        "cumulative_activation_count": compute["cumulative_activation_count"],
        "trace_capped": float(compute["trace_capped"]),
        **organism.kernel.traces.actuator_metrics(),
        **host_metrics,
        **(extra_metrics or {}),
    }

    manifest = {
        "name": spec.get("name", protocol_path.stem),
        "phase": spec.get("phase"),
        "seed": organism.config.seed,
        "source_hash": run_source_hash,
        "protocol_hash": run_protocol_hash,
        "torch_version": torch.__version__,
        "device": str(organism.kernel.device),
        "dtype": str(organism.kernel.dtype),
        "start_state_hash": start_hash,
        "end_state_hash": end_state,
        "end_trace_hash": end_trace,
        "clock": organism.kernel.clock,
        "ticks": spec.get("ticks"),
        "ticks_yaml": spec.get("ticks_yaml"),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    report = {
        **manifest,
        "metrics": metrics,
        "telemetry": telemetry,
        "diagnostics": diagnostics,
        "modules": len(organism.kernel.registry),
        "connections": len(organism.kernel.connections),
        "trace_events": len(organism.kernel.traces.events),
        "compute": compute,
        "retention": retention,
    }
    if mode_decode:
        report["mode_decode"] = mode_decode
        (out_dir / "mode_decode.json").write_text(
            json.dumps(mode_decode, indent=2, default=str), encoding="utf-8"
        )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    per_module = organism.kernel.traces.prediction_metrics_by_module()
    report["per_module"] = per_module
    (out_dir / "trace_summary.json").write_text(
        json.dumps(organism.kernel.traces.summary(), indent=2), encoding="utf-8"
    )
    (out_dir / "per_module.json").write_text(json.dumps(per_module, indent=2), encoding="utf-8")
    _write_metrics_csv(out_dir / "metrics.csv", metrics_rows)
    _write_metrics_csv(out_dir / "per_module.csv", per_module)
    return report


def _write_metrics_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("step\n", encoding="utf-8")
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
