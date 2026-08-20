"""Termination + resume is equivalent to continuous execution."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from environments.signal_prediction import SignalPredictionEnv
from experiments.local_p1_confirm import simulate_windowed
from experiments.resume import (
    ResumeMismatch,
    load_experiment,
    save_experiment,
)
from kernel.errors import ResumeMismatch as KernelResumeMismatch
from main import build_parser
from organism import FeatureFlags, Organism
from organism.config import tiny_config
from storage.hashing import complete_state_hash, complete_trace_hash, source_hash, substrate_config_hash
from substrate.plasticity import PlasticityConfig

assert ResumeMismatch is KernelResumeMismatch


def _env(seed: int, length: int = 80) -> SignalPredictionEnv:
    return SignalPredictionEnv(seed=seed, input_size=4, period=4, length=length)


def _cfg(seed: int, **flags) -> object:
    return tiny_config(
        seed,
        flags=FeatureFlags(plasticity=True, **flags),
        plasticity=PlasticityConfig(enabled=True, lr_pred=0.001),
    )


def _meta(cfg, seed: int, ticks: int, inner: int, arm: str = "B") -> dict:
    return {
        "kind": "test",
        "source_hash": source_hash(),
        "protocol_hash": "test-protocol",
        "seed": seed,
        "arm": arm,
        "start_hash": "unused",
        "target_ticks": ticks,
        "inner_ticks": inner,
        "substrate_config_hash": substrate_config_hash(cfg),
    }


def test_resume_cli_flags_parse():
    args = build_parser().parse_args(
        [
            "compare-upgrade",
            "--seeds",
            "1,2,3",
            "--ticks",
            "5000",
            "--checkpoint-every",
            "250",
            "--resume",
            "experiments/runs/example",
        ]
    )
    assert args.checkpoint_every == 250
    assert args.resume == Path("experiments/runs/example")
    run = build_parser().parse_args(["run", "--resume", "experiments/runs/x"])
    assert run.protocol is None
    assert run.resume == Path("experiments/runs/x")


def test_continuous_matches_checkpoint_resume(tmp_path: Path):
    seed, ticks, inner, split = 7, 40, 2, 16
    cfg = _cfg(seed)
    live = Organism(cfg)
    live_env = _env(seed)
    rows_a, mses_a = simulate_windowed(live, live_env, ticks, inner)
    hash_a = complete_state_hash(live.kernel)
    trace_a = complete_trace_hash(live.kernel.traces)
    metrics_a = live_env.metrics()

    first = Organism(cfg)
    env_b = _env(seed)
    rows_1, mses_1 = simulate_windowed(first, env_b, split, inner)
    meta = _meta(cfg, seed, ticks, inner)
    save_experiment(
        tmp_path,
        organism=first,
        env=env_b,
        completed_step=split,
        target_ticks=ticks,
        inner_ticks=inner,
        metrics_rows=rows_1,
        step_mses=mses_1,
        resume_meta=meta,
    )

    second = Organism(cfg)
    env_c = _env(seed)
    loaded = load_experiment(tmp_path, organism=second, env=env_c, expected=meta)
    assert loaded["completed_step"] == split
    rows_2, mses_2 = simulate_windowed(
        second,
        env_c,
        ticks,
        inner,
        start_step=split,
        skip_reset=True,
        metrics_rows=loaded["metrics_rows"],
        step_mses=loaded["step_mses"],
    )
    assert complete_state_hash(second.kernel) == hash_a
    assert complete_trace_hash(second.kernel.traces) == trace_a
    assert env_c.metrics() == metrics_a
    assert rows_2 == rows_a
    assert mses_2 == mses_a
    out_a = live.kernel.drain_outputs()
    out_b = second.kernel.drain_outputs()
    assert len(out_a) == len(out_b)
    for left, right in zip(out_a, out_b):
        assert torch.equal(left, right)


def test_geometry_resume_preserves_knn_schedule(tmp_path: Path):
    seed, ticks, inner, split = 9, 24, 2, 8
    cfg = _cfg(seed, learnable_geometry=True)
    live = Organism(cfg)
    rows_a, _ = simulate_windowed(live, _env(seed), ticks, inner)
    core = live.kernel.registry.require("Core-0")
    steps_a = int(core._geom_steps)
    churn_a = list(core._geom_churn)
    hash_a = complete_state_hash(live.kernel)

    first = Organism(cfg)
    env_b = _env(seed)
    rows_1, mses_1 = simulate_windowed(first, env_b, split, inner)
    meta = _meta(cfg, seed, ticks, inner, arm="G")
    save_experiment(
        tmp_path,
        organism=first,
        env=env_b,
        completed_step=split,
        target_ticks=ticks,
        inner_ticks=inner,
        metrics_rows=rows_1,
        step_mses=mses_1,
        resume_meta=meta,
    )
    second = Organism(cfg)
    env_c = _env(seed)
    loaded = load_experiment(tmp_path, organism=second, env=env_c, expected=meta)
    simulate_windowed(
        second,
        env_c,
        ticks,
        inner,
        start_step=split,
        skip_reset=True,
        metrics_rows=loaded["metrics_rows"],
        step_mses=loaded["step_mses"],
    )
    core_b = second.kernel.registry.require("Core-0")
    assert int(core_b._geom_steps) == steps_a
    assert list(core_b._geom_churn) == churn_a
    assert complete_state_hash(second.kernel) == hash_a
    assert len(rows_a) == ticks


def test_resume_refuses_source_mismatch(tmp_path: Path):
    cfg = _cfg(3)
    org = Organism(cfg)
    env = _env(3)
    rows, mses = simulate_windowed(org, env, 4, 1)
    meta = _meta(cfg, 3, 8, 1)
    save_experiment(
        tmp_path,
        organism=org,
        env=env,
        completed_step=4,
        target_ticks=8,
        inner_ticks=1,
        metrics_rows=rows,
        step_mses=mses,
        resume_meta=meta,
    )
    expected = dict(meta)
    expected["source_hash"] = "not-the-same"
    fresh = Organism(cfg)
    with pytest.raises(ResumeMismatch):
        load_experiment(tmp_path, organism=fresh, env=_env(3), expected=expected)
