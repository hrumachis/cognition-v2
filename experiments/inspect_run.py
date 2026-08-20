"""Print cued-mode, attractor, r-change, saturation, and mode-decode keys.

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
    "n_eval",
    "n_outputs",
    "one_action_per_step",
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
    "core_saturation_frac",
    "middle_saturation_frac",
    "outer_saturation_frac",
    "core_absH",
    "middle_absH",
    "outer_absH",
    "r_has_initial",
    "all_r_initial_mean",
    "all_r_final_mean",
    "all_r_delta_mean",
    "all_r_delta_abs_mean",
    "all_r_frac_changed",
    "all_r_frac_bound0",
    "all_r_frac_bound1",
    "core_r_initial_mean",
    "core_r_final_mean",
    "core_r_delta_mean",
    "core_r_frac_changed",
    "middle_r_initial_mean",
    "middle_r_final_mean",
    "middle_r_delta_mean",
    "middle_r_frac_changed",
    "outer_r_initial_mean",
    "outer_r_final_mean",
    "outer_r_delta_mean",
    "outer_r_frac_changed",
    "mode_decode_n",
    "mode_decode_n_stretches",
    "mode_decode_input_acc",
    "mode_decode_Output_acc",
    "mode_decode_best_acc",
    "mode_decode_input_acc_lag1",
    "mode_decode_input_acc_lag4",
    "mode_decode_input_acc_lag8",
    "mode_decode_input_acc_lag12",
    "mode_decode_Output_acc_lag1",
    "mode_decode_Output_acc_lag4",
    "mode_decode_Output_acc_lag8",
    "mode_decode_Output_acc_lag12",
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
    if "retention" in report:
        out["retention"] = report["retention"]
    if "mode_decode" in report:
        out["mode_decode"] = report["mode_decode"]
    return out


def run_inspect(run_dir: Path) -> int:
    try:
        payload = inspect_run(run_dir)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(payload, indent=2, default=str))
    return 0
