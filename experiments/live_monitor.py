"""Host live view of an organism run.

The monitor observes Cognition. Cognition does not observe the monitor.
It must not inject signals, consume RNG, write traces, or change tensors.
`--live` and quiet runs must produce the same complete_state_hash.
"""

from __future__ import annotations

import sys
from typing import Any, Optional, Sequence, TextIO

import torch

from experiments.upgrade_metrics import field_activity, geometry_rebuild_summary
from organism import Organism
from substrate.sphere import NeuralSphere

DEFAULT_EVERY = 50


class LiveMonitor:
    def __init__(
        self,
        *,
        enabled: bool = False,
        every: int = DEFAULT_EVERY,
        verbose: bool = False,
        stream: Optional[TextIO] = None,
        arm: str = "",
        seed: Optional[int] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.every = max(1, int(every))
        self.verbose = bool(verbose)
        self.stream = stream if stream is not None else sys.stdout
        self.arm = arm
        self.seed = seed
        self._last_signal_count = 0
        self._last_activation_counts: dict[int, int] = {}

    def maybe_emit(
        self,
        organism: Organism,
        env: Any,
        *,
        step: int,
        ticks: int,
        output: Optional[torch.Tensor] = None,
        events: Optional[Sequence[Any]] = None,
        internal_mse: Optional[float] = None,
    ) -> None:
        if not self.enabled:
            return
        last = int(step) >= int(ticks) - 1 or bool(getattr(env, "done", lambda: False)())
        if not last and (int(step) + 1) % self.every != 0:
            return
        frame = format_frame(
            organism,
            env,
            step=step,
            ticks=ticks,
            output=output,
            events=events or (),
            internal_mse=internal_mse,
            arm=self.arm,
            seed=self.seed,
            verbose=self.verbose,
            new_acts=self._new_counts(organism),
        )
        self.stream.write(frame)
        if not frame.endswith("\n"):
            self.stream.write("\n")
        self.stream.flush()

    def _new_counts(self, organism: Organism) -> dict[str, Any]:
        """Host-side deltas from cumulative counters. Independent of TraceLog capacity."""
        current_signals = int(organism.kernel.resources.signal_count)
        n_sig = current_signals - self._last_signal_count
        self._last_signal_count = current_signals
        acts: dict[str, int] = {}
        for module in organism.kernel.registry:
            current = int(getattr(module, "_activation_count", 0))
            previous = int(self._last_activation_counts.get(module.id, 0))
            delta = current - previous
            self._last_activation_counts[module.id] = current
            if delta > 0:
                acts[module.name] = delta
        return {"activations": acts, "n_signals": max(0, n_sig)}


def format_frame(
    organism: Organism,
    env: Any,
    *,
    step: int,
    ticks: int,
    output: Optional[torch.Tensor] = None,
    events: Sequence[Any] = (),
    internal_mse: Optional[float] = None,
    arm: str = "",
    seed: Optional[int] = None,
    verbose: bool = False,
    new_acts: Optional[dict[str, Any]] = None,
) -> str:
    kernel = organism.kernel
    fields = field_activity(organism)
    geom = geometry_rebuild_summary(organism)
    acts = (new_acts or {}).get("activations") or {}
    n_sig = int((new_acts or {}).get("n_signals") or 0)
    n_act = sum(acts.values())
    seed_s = "?" if seed is None else str(seed)
    arm_s = arm or "-"
    lines = [
        "============================================================",
        f" Cognition v2 | seed={seed_s} | arm={arm_s} | step={int(step) + 1}/{int(ticks)}",
        f" kernel tick={kernel.clock}",
        "------------------------------------------------------------",
        "",
    ]
    lines.extend(_env_lines(env, output, events))
    lines.append("INTERNAL")
    if internal_mse is None:
        log = kernel.traces.prediction_mse_log
        internal_mse = float(log[-1]) if log else None
    mse_s = "n/a" if internal_mse is None else f"{float(internal_mse):.4f}"
    lines.append(f"  internal pred MSE   : {mse_s}")
    lines.append("")
    lines.append("  field      |H|     saturation")
    for name in ("core", "middle", "outer"):
        abs_h = float(fields.get(f"{name}_absH") or 0.0)
        sat = float(fields.get(f"{name}_saturation_frac") or 0.0)
        lines.append(f"  {name.upper():<8} {abs_h:7.3f}   {100.0 * sat:5.1f}%")
    lines.append("")
    lines.append("ACTIVITY")
    lines.append(f"  activations          : +{n_act}")
    lines.append(f"  signals              : +{n_sig}")
    lines.append(f"  queue depth          : {kernel.scheduler.depth}")
    if acts:
        names = " ".join(sorted(acts, key=lambda n: (-acts[n], n))[:8])
        lines.append(f"  active modules       : {names}")
    lines.append("")
    lines.append("GEOMETRY")
    last_churn = _last_churn(organism)
    lines.append(f"  rebuilds             : {int(geom.get('knn_rebuilds') or 0)}")
    lines.append(f"  last churn           : {last_churn:.4f}")
    lines.append(f"  cumulative turnover  : {float(geom.get('turnover_cumul') or 0.0):.4f}")
    lines.append(f"  displacement         : {float(geom.get('geom_displacement') or 0.0):.4f}")
    lines.append(f"  concentration        : {float(geom.get('geom_concentration') or 0.0):.4f}")
    if verbose and acts:
        lines.append("")
        lines.append("ACTIVATIONS SINCE LAST UPDATE")
        max_n = max(acts.values()) if acts else 1
        for name in sorted(acts):
            lines.append(f"  {name:<10} {_bar(acts[name], max_n)} {acts[name]}")
    lines.append("============================================================")
    lines.append("")
    return "\n".join(lines)


def _env_lines(env: Any, output: Optional[torch.Tensor], events: Sequence[Any]) -> list[str]:
    lines = ["ENVIRONMENT"]
    view = signal_prediction_view(env, output)
    if view is None:
        metrics = env.metrics() if hasattr(env, "metrics") else {}
        lines.append(f"  metrics              : {metrics}")
        if output is not None and output.numel():
            lines.append(
                f"  output min/max       : {float(output.min()):.2f} / {float(output.max()):.2f}"
            )
        lines.append("")
        return lines
    region = view["active_region"]
    lines.append(f"  input symbol        : {view['input_symbol']}")
    lines.append(f"  active region       : [{region[0]}:{region[1]}]")
    lines.append(f"  next target         : {view['target_symbol']}")
    lines.append(f"  ENV  : [{view['env_bar']}] symbol {view['input_symbol']}")
    lines.append("")
    lines.append("ORGANISM OUTPUT")
    means = " ".join(f"{m:5.2f}" for m in view["block_means"])
    pred = view["predicted_symbol"]
    pred_s = "n/a" if pred is None else str(pred)
    lines.append(f"  MODEL: [{means}] predicts symbol {pred_s}")
    if output is not None and output.numel():
        lines.append(
            f"  output min/max      : {float(output.min()):.2f} / {float(output.max()):.2f}"
        )
    mismatch = None
    for event in events:
        data = getattr(event, "data", None) or {}
        if "mse" in data:
            mismatch = float(data["mse"])
    if mismatch is not None:
        lines.append("ENVIRONMENT RESPONSE")
        lines.append(f"  prediction mismatch : MSE={mismatch:.4f}")
    lines.append("")
    return lines


def signal_prediction_view(
    env: Any, output: Optional[torch.Tensor]
) -> Optional[dict[str, Any]]:
    """Human view of the 4-block signal-prediction pattern. Read-only."""
    if getattr(env, "name", "") != "signal_prediction":
        return None
    period = int(getattr(env, "period", 4) or 4)
    n = int(getattr(env, "input_size", 0) or 0)
    width = max(1, n // period) if n else 1
    last_index = int(getattr(env, "_last_index", 0) or 0)
    symbol_at = getattr(env, "_symbol_at", None)
    if not callable(symbol_at):
        return None
    input_symbol = int(symbol_at(last_index))
    target_symbol = int(symbol_at(last_index + 1))
    start = (input_symbol % period) * width
    block_means: list[float] = []
    predicted: Optional[int] = None
    if output is not None and output.numel():
        flat = output.detach().flatten()
        for i in range(period):
            sl = flat[i * width : (i + 1) * width]
            block_means.append(float(sl.mean().item()) if sl.numel() else 0.0)
        if block_means:
            predicted = int(max(range(len(block_means)), key=lambda i: block_means[i]))
    mse = None
    se = getattr(env, "prediction_se", None)
    if se:
        mse = float(se[-1])
    cells = 5
    env_bar = "".join(("█" * cells) if i == input_symbol else ("." * cells) for i in range(period))
    return {
        "input_symbol": input_symbol,
        "target_symbol": target_symbol,
        "active_region": (start, start + width),
        "block_means": block_means,
        "predicted_symbol": predicted,
        "mismatch_mse": mse,
        "env_bar": env_bar,
    }


def _last_churn(organism: Organism) -> float:
    values: list[float] = []
    for module in organism.kernel.registry:
        if not isinstance(module, NeuralSphere):
            continue
        log = getattr(module, "_geom_churn", None) or []
        if log:
            values.append(float(log[-1]))
    return float(sum(values) / len(values)) if values else 0.0


def _bar(n: int, max_n: int, width: int = 9) -> str:
    if max_n <= 0:
        filled = 0
    else:
        filled = min(width, int(round(width * int(n) / max_n)))
    return "#" * filled + " " * (width - filled)


def parse_seed_list(text: str) -> list[int]:
    return [int(part.strip()) for part in text.split(",") if part.strip()]
