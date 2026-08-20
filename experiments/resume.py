"""Experiment-level resume. Kernel checkpoint is necessary but not sufficient.

A live/ bundle holds the organism, environment, traces, metrics, and
geometry diagnostics. Writes are atomic (tmp then replace). Cognition
does not observe this host state.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from kernel.errors import ResumeMismatch
from organism import Organism
from storage.hashing import substrate_config_hash
from substrate.sphere import NeuralSphere

CKPT_NAME = "checkpoint.pt"
STATE_NAME = "experiment_state.pt"
RESUME_NAME = "resume.json"


class ExperimentInterrupted(Exception):
    """Ctrl+C after a completed outer step. Checkpoint is on disk."""

    def __init__(self, run_dir: Path, resume_cmd: str) -> None:
        super().__init__(f"interrupted; resume with: {resume_cmd}")
        self.run_dir = Path(run_dir)
        self.resume_cmd = resume_cmd


def live_dir(run_dir: Path) -> Path:
    return Path(run_dir) / "live"


def resolve_run_dir(path: Path) -> Path:
    path = Path(path)
    if (path / "live" / RESUME_NAME).is_file():
        return path
    if path.name == "live" and (path / RESUME_NAME).is_file():
        return path.parent
    if (path / RESUME_NAME).is_file():
        return path.parent
    raise ResumeMismatch(f"no {RESUME_NAME} under {path}")


def atomic_torch_save(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def save_kernel_atomic(organism: Organism, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    organism.checkpoint(tmp)
    tmp.replace(path)


def dump_geometry(organism: Organism) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for module in organism.kernel.registry:
        if not isinstance(module, NeuralSphere):
            continue
        out[str(module.id)] = {
            "knn_rebuilds": int(getattr(module, "_knn_rebuilds", 0)),
            "churn": [float(x) for x in (getattr(module, "_geom_churn", None) or [])],
            "cumul": [float(x) for x in (getattr(module, "_geom_cumul", None) or [])],
            "concentration": [
                float(x) for x in (getattr(module, "_geom_concentration", None) or [])
            ],
            "nn_cosine": [float(x) for x in (getattr(module, "_geom_nn_cosine", None) or [])],
            "displacement": [
                float(x) for x in (getattr(module, "_geom_displacement", None) or [])
            ],
            "coords0": getattr(module, "_geom_coords0", module.coords).detach().cpu().clone(),
            "neighbors0": getattr(module, "_geom_neighbors0", module.neighbors)
            .detach()
            .cpu()
            .clone(),
        }
    return out


def load_geometry(organism: Organism, blob: Dict[str, Any]) -> None:
    for module in organism.kernel.registry:
        if not isinstance(module, NeuralSphere):
            continue
        packed = blob.get(str(module.id))
        if not packed:
            continue
        module._knn_rebuilds = int(packed.get("knn_rebuilds", 0))
        module._geom_churn = [float(x) for x in (packed.get("churn") or [])]
        module._geom_cumul = [float(x) for x in (packed.get("cumul") or [])]
        module._geom_concentration = [float(x) for x in (packed.get("concentration") or [])]
        module._geom_nn_cosine = [float(x) for x in (packed.get("nn_cosine") or [])]
        module._geom_displacement = [float(x) for x in (packed.get("displacement") or [])]
        coords0 = packed.get("coords0")
        if coords0 is not None:
            module._geom_coords0 = torch.as_tensor(coords0).to(
                device=module.device, dtype=module.dtype
            )
        neighbors0 = packed.get("neighbors0")
        if neighbors0 is not None:
            module._geom_neighbors0 = torch.as_tensor(neighbors0).to(
                device=module.device, dtype=torch.int64
            )


def dump_activation_counts(organism: Organism) -> Dict[str, int]:
    return {
        str(module.id): int(getattr(module, "_activation_count", 0))
        for module in organism.kernel.registry
    }


def load_activation_counts(organism: Organism, blob: Dict[str, int]) -> None:
    for module in organism.kernel.registry:
        if str(module.id) in blob:
            module._activation_count = int(blob[str(module.id)])


def save_experiment(
    run_dir: Path,
    *,
    organism: Organism,
    env: Any,
    completed_step: int,
    target_ticks: int,
    inner_ticks: int,
    metrics_rows: list,
    step_mses: Optional[list] = None,
    sat_series: Optional[dict] = None,
    output_log: Optional[list] = None,
    state_log: Optional[list] = None,
    resume_meta: Dict[str, Any],
) -> Path:
    """Write live/checkpoint.pt, experiment_state.pt, resume.json atomically."""
    run_dir = Path(run_dir)
    dest = live_dir(run_dir)
    dest.mkdir(parents=True, exist_ok=True)
    save_kernel_atomic(organism, dest / CKPT_NAME)
    state = {
        "completed_step": int(completed_step),
        "target_ticks": int(target_ticks),
        "inner_ticks": int(inner_ticks),
        "metrics_rows": list(metrics_rows),
        "step_mses": list(step_mses or []),
        "sat_series": {k: list(v) for k, v in (sat_series or {}).items()},
        "env": env.dump_state(),
        "traces": organism.kernel.traces.dump_state(),
        "geometry": dump_geometry(organism),
        "activation_counts": dump_activation_counts(organism),
        "output_log": [
            torch.as_tensor(x).detach().cpu().flatten().clone() for x in (output_log or [])
        ],
        "state_log": list(state_log or []),
    }
    atomic_torch_save(dest / STATE_NAME, state)
    meta = dict(resume_meta)
    meta.update(
        {
            "completed_step": int(completed_step),
            "target_ticks": int(target_ticks),
            "inner_ticks": int(inner_ticks),
            "substrate_config_hash": substrate_config_hash(organism.config),
        }
    )
    atomic_write_json(dest / RESUME_NAME, meta)
    return dest


def load_experiment(
    run_dir: Path,
    *,
    organism: Organism,
    env: Any,
    expected: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    run_dir = resolve_run_dir(run_dir)
    dest = live_dir(run_dir)
    meta_path = dest / RESUME_NAME
    state_path = dest / STATE_NAME
    ckpt_path = dest / CKPT_NAME
    if not meta_path.is_file() or not state_path.is_file() or not ckpt_path.is_file():
        raise ResumeMismatch(f"incomplete live bundle under {dest}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if expected:
        check_resume_meta(meta, expected)
    organism.restore(ckpt_path)
    try:
        state = torch.load(state_path, map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(state_path, map_location="cpu")
    env.load_state(state["env"])
    organism.kernel.traces.load_state(state["traces"])
    load_geometry(organism, state.get("geometry") or {})
    load_activation_counts(organism, state.get("activation_counts") or {})
    return {
        "meta": meta,
        "completed_step": int(state.get("completed_step") or 0),
        "target_ticks": int(state.get("target_ticks") or 0),
        "inner_ticks": int(state.get("inner_ticks") or 0),
        "metrics_rows": list(state.get("metrics_rows") or []),
        "step_mses": list(state.get("step_mses") or []),
        "sat_series": {
            k: list(v) for k, v in (state.get("sat_series") or {}).items()
        },
        "start_hash": meta.get("start_hash"),
        "output_log": list(state.get("output_log") or []),
        "state_log": list(state.get("state_log") or []),
    }


def check_resume_meta(meta: Dict[str, Any], expected: Dict[str, Any]) -> None:
    for key in (
        "source_hash",
        "protocol_hash",
        "substrate_config_hash",
        "seed",
        "arm",
        "target_ticks",
        "inner_ticks",
    ):
        if key not in expected:
            continue
        if meta.get(key) != expected[key]:
            raise ResumeMismatch(
                f"resume {key} = {meta.get(key)!r}\n"
                f"runtime {key}    = {expected[key]!r}\n"
                "incompatible experiment resume"
            )


def resume_command(run_dir: Path, kind: str = "run") -> str:
    path = Path(run_dir).as_posix()
    if kind == "upgrade-compare":
        return f"python main.py compare-upgrade --resume {path}"
    return f"python main.py run --resume {path}"
