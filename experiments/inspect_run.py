"""Print the cued-mode / attractor keys from a finished run directory.

Host-only. Does not construct an organism or consume RNG.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

INSPECT_KEYS = (
    "uncued_ambiguous_acc",
    "uncued_ambiguous_mse",
    "uncued_ambiguous_n",
    "memory_lag_1_acc",
    "memory_lag_4_acc",
    "memory_lag_8_acc",
    "memory_lag_12_acc",
    "memory_lag_1_mse",
    "memory_lag_4_mse",
    "memory_lag_8_mse",
    "memory_lag_12_mse",
    "dominant_period",
    "dominant_lag_similarity",
    "n_unique_patterns",
    "mean_block_selectivity",
    "internal_prediction_mse",
    "prediction_mse",
    "prediction_mse_tail",
    "ticks",
    "ticks_yaml",
)


def inspect_run(run_dir: Path) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    report_path = run_dir / "report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"no report.json in {run_dir}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    metrics = dict(report.get("metrics") or {})
    out: Dict[str, Any] = {"run_dir": str(run_dir), "name": report.get("name")}
    for key in INSPECT_KEYS:
        if key in report:
            out[key] = report[key]
        elif key in metrics:
            out[key] = metrics[key]
        else:
            out[key] = None
    return out


def run_inspect(run_dir: Path) -> int:
    try:
        payload = inspect_run(run_dir)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(payload, indent=2, default=str))
    return 0
