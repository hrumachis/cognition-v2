"""Cognitive traces. Observable facts, not an automatic self-model input.

Traces are exposed through the telemetry socket. The organism decides
whether to listen. Nothing here is a SelfModel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from storage.hashing import complete_trace_hash


@dataclass(frozen=True)
class TraceEvent:
    tick: int
    kind: str
    data: Dict[str, Any]


class TraceLog:
    def __init__(self, capacity: int = 100_000) -> None:
        self.capacity = capacity
        self.events: List[TraceEvent] = []
        self.structural_since: int = 0
        # Uncapped series for windowed experiment metrics. Not a kernel reward.
        self.prediction_mse_log: List[float] = []

    def record(self, tick: int, kind: str, **data: Any) -> None:
        self.events.append(TraceEvent(tick=tick, kind=kind, data=data))
        if kind == "prediction_error" and "mse" in data:
            self.prediction_mse_log.append(float(data["mse"]))
        if kind in {"workbench", "create", "retire", "connect", "disconnect"}:
            self.structural_since += 1
        if len(self.events) > self.capacity:
            overflow = len(self.events) - self.capacity
            del self.events[:overflow]

    def of_kind(self, kind: str) -> List[TraceEvent]:
        return [e for e in self.events if e.kind == kind]

    def prediction_metrics(self) -> Dict[str, float]:
        """Internal next-activation ||P_{t-1}-X_t||^2. Not a reward."""
        vals = list(self.prediction_mse_log)
        if not vals:
            vals = [
                float(e.data["mse"])
                for e in self.of_kind("prediction_error")
                if "mse" in e.data
            ]
        if not vals:
            return {
                "internal_prediction_mse": 0.0,
                "internal_prediction_mse_tail": 0.0,
                "internal_prediction_n": 0.0,
            }
        tail = vals[-max(1, len(vals) // 4) :]
        return {
            "internal_prediction_mse": sum(vals) / len(vals),
            "internal_prediction_mse_tail": sum(tail) / len(tail),
            "internal_prediction_n": float(len(vals)),
        }

    def channel_metrics(self) -> Dict[str, float]:
        """Input-sphere next-activation MSE by equal-width channel. Not a reward."""
        keys = ("A", "B", "C", "D")
        buckets: Dict[str, List[float]] = {k: [] for k in keys}
        for event in self.of_kind("prediction_error"):
            if str(event.data.get("module", "")) != "Input":
                continue
            for key in keys:
                name = f"mse_{key}"
                if name in event.data:
                    buckets[key].append(float(event.data[name]))
        out: Dict[str, float] = {}
        for key in keys:
            vals = buckets[key]
            if not vals:
                out[f"input_mse_{key}"] = 0.0
                out[f"input_mse_{key}_tail"] = 0.0
                continue
            tail = vals[-max(1, len(vals) // 4) :]
            out[f"input_mse_{key}"] = sum(vals) / len(vals)
            out[f"input_mse_{key}_tail"] = sum(tail) / len(tail)
        return out

    def prediction_metrics_by_module(self) -> List[Dict[str, Any]]:
        buckets: Dict[str, Dict[str, Any]] = {}
        for event in self.of_kind("prediction_error"):
            name = str(event.data.get("module", "?"))
            bucket = buckets.setdefault(
                name,
                {
                    "module": name,
                    "field": event.data.get("field", ""),
                    "mses": [],
                },
            )
            if event.data.get("field"):
                bucket["field"] = event.data["field"]
            if "mse" in event.data:
                bucket["mses"].append(float(event.data["mse"]))
        rows: List[Dict[str, Any]] = []
        for name in sorted(buckets):
            vals = buckets[name]["mses"]
            if not vals:
                continue
            tail = vals[-max(1, len(vals) // 4) :]
            rows.append(
                {
                    "module": name,
                    "field": buckets[name]["field"],
                    "n_predictions": len(vals),
                    "mean_mse": sum(vals) / len(vals),
                    "tail_mse": sum(tail) / len(tail),
                }
            )
        return rows

    def route_widths(self) -> List[int]:
        return [int(event.data.get("n", 0)) for event in self.of_kind("route")]

    def compute_metrics(self) -> Dict[str, Any]:
        """Signals, activations, and Output route width. Facts, not a reward."""
        activations = self.of_kind("activation")
        signals = self.of_kind("signal")
        routes = self.of_kind("route")
        outputs = self.of_kind("output")
        by_module: Dict[str, int] = {}
        for event in activations:
            name = str(event.data.get("module", "?"))
            by_module[name] = by_module.get(name, 0) + 1
        widths = [int(event.data.get("n", 0)) for event in routes]
        out: Dict[str, Any] = {
            "n_activations": len(activations),
            "n_signals": len(signals),
            "n_outputs": len(outputs),
            "n_route_decisions": len(routes),
            "mean_route_width": (sum(widths) / len(widths)) if widths else 0.0,
            "activations_by_module": by_module,
        }
        out.update(self.actuator_metrics())
        return out

    def actuator_metrics(self) -> Dict[str, float]:
        """Last-action exploration diagnostics. Not a reward."""
        evs = self.of_kind("actuator_explore")
        empty = {
            "actuator_n": 0.0,
            "actuator_sat_frac": 0.0,
            "actuator_mean_raw_eps": 0.0,
            "actuator_mean_eff_eps": 0.0,
            "actuator_zero_frac": 0.0,
        }
        if not evs:
            return empty
        n = float(len(evs))
        sat = sum(1 for e in evs if e.data.get("saturated"))
        zero = sum(1 for e in evs if e.data.get("zero_change"))
        raw = [float(e.data.get("raw_abs") or 0.0) for e in evs]
        eff = [float(e.data.get("eff_abs") or 0.0) for e in evs]
        return {
            "actuator_n": n,
            "actuator_sat_frac": sat / n,
            "actuator_mean_raw_eps": sum(raw) / n,
            "actuator_mean_eff_eps": sum(eff) / n,
            "actuator_zero_frac": zero / n,
        }

    def fingerprint(self) -> str:
        return complete_trace_hash(self)

    def summary(self) -> Dict[str, Any]:
        kinds: Dict[str, int] = {}
        for event in self.events:
            kinds[event.kind] = kinds.get(event.kind, 0) + 1
        tail = [
            {"tick": e.tick, "kind": e.kind, "data": e.data} for e in self.events[-32:]
        ]
        return {
            "n_events": len(self.events),
            "kinds": kinds,
            "trace_hash": complete_trace_hash(self),
            "tail": tail,
        }

    def clear(self) -> None:
        self.events.clear()
        self.structural_since = 0
        self.prediction_mse_log.clear()

    def dump_state(self) -> Dict[str, Any]:
        """Host-side resume blob. Completes kernel checkpoints."""
        return {
            "capacity": int(self.capacity),
            "structural_since": int(self.structural_since),
            "prediction_mse_log": [float(x) for x in self.prediction_mse_log],
            "events": [
                {"tick": int(e.tick), "kind": str(e.kind), "data": dict(e.data)}
                for e in self.events
            ],
        }

    def load_state(self, data: Dict[str, Any]) -> None:
        self.capacity = int(data.get("capacity", self.capacity))
        self.structural_since = int(data.get("structural_since", 0))
        self.prediction_mse_log = [float(x) for x in (data.get("prediction_mse_log") or [])]
        self.events = [
            TraceEvent(
                tick=int(item["tick"]),
                kind=str(item["kind"]),
                data=dict(item.get("data") or {}),
            )
            for item in (data.get("events") or [])
        ]
