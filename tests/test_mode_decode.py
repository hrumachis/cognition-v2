"""Host-only H → mode decoder. Does not enter the organism."""

from __future__ import annotations

from pathlib import Path

import torch

from environments.cued_mode import CuedModeEnv
from experiments.mode_decode import (
    _loso_folds,
    mode_decode_metrics,
    mode_decode_report,
)
from experiments.report import write_run
from main import simulate
from organism import Organism
from organism.config import tiny_config
from storage.hashing import complete_state_hash, complete_trace_hash


def _row(
    *,
    stretch: int,
    mode: str,
    h: list[float],
    inp: list[float],
    since: int = 4,
    symbol: int = 0,
    cued: bool = False,
    output: list[float] | None = None,
    step: int = 0,
) -> dict:
    return {
        "step": step,
        "stretch_id": stretch,
        "mode": mode,
        "symbol": symbol,
        "cued": cued,
        "since_cue": since,
        "ambiguous": (not cued) and symbol in (0, 2),
        "input": torch.tensor(inp, dtype=torch.float64),
        "H": {
            "Core-0": torch.tensor(h, dtype=torch.float64),
            "Output": torch.tensor(output if output is not None else [0.0, 0.0], dtype=torch.float64),
        },
    }


def _stretch_rows(stretch: int, mode: str, h: list[float], n: int = 8, since: int = 4) -> list[dict]:
    return [
        _row(
            stretch=stretch,
            mode=mode,
            h=h,
            inp=[1.0, 0.0, 0.0, 0.0],
            since=since,
            step=stretch * n + i,
        )
        for i in range(n)
    ]


def test_loso_never_splits_a_stretch():
    rows = (
        _stretch_rows(0, "A", [1.0, 0.0])
        + _stretch_rows(1, "B", [0.0, 1.0])
        + _stretch_rows(2, "A", [1.0, 0.0])
        + _stretch_rows(3, "B", [0.0, 1.0])
    )
    folds = _loso_folds(rows)
    assert len(folds) == 4
    for train, test in folds:
        train_ids = {int(r["stretch_id"]) for r in train}
        test_ids = {int(r["stretch_id"]) for r in test}
        assert len(test_ids) == 1
        assert train_ids.isdisjoint(test_ids)


def test_perfect_h_decodes_and_identical_input_stays_chance():
    rows = (
        _stretch_rows(0, "A", [1.0, 0.0])
        + _stretch_rows(1, "B", [0.0, 1.0])
        + _stretch_rows(2, "A", [1.0, 0.0])
        + _stretch_rows(3, "B", [0.0, 1.0])
    )
    report = mode_decode_report(rows)
    assert report["n"] == 32.0
    assert report["modules"]["Core-0"]["balanced_acc"] == 1.0
    assert report["modules"]["input"]["balanced_acc"] == 0.5
    assert report["best_module"] == "Core-0"
    assert report["best_acc"] == 1.0
    flat = mode_decode_metrics(report)
    assert flat["mode_decode_input_acc"] == 0.5
    assert flat["mode_decode_best_acc"] == 1.0


def test_uninformative_h_is_near_chance():
    rows = (
        _stretch_rows(0, "A", [0.0, 0.0])
        + _stretch_rows(1, "B", [0.0, 0.0])
        + _stretch_rows(2, "A", [0.0, 0.0])
        + _stretch_rows(3, "B", [0.0, 0.0])
    )
    acc = mode_decode_report(rows)["modules"]["Core-0"]["balanced_acc"]
    assert acc == 0.5


def test_cued_and_non_ambiguous_rows_are_ignored():
    useful = (
        _stretch_rows(0, "A", [1.0, 0.0])
        + _stretch_rows(1, "B", [0.0, 1.0])
        + _stretch_rows(2, "A", [1.0, 0.0])
        + _stretch_rows(3, "B", [0.0, 1.0])
    )
    leak = _row(
        stretch=9,
        mode="A",
        h=[1.0, 0.0],
        inp=[0.0, 1.0, 0.0, 0.0],
        cued=True,
        symbol=0,
    )
    report = mode_decode_report(useful + [leak])
    assert report["n"] == 32.0


def test_lag_buckets_use_since_cue():
    rows = []
    for stretch, mode, h in (
        (0, "A", [1.0, 0.0]),
        (1, "B", [0.0, 1.0]),
        (2, "A", [1.0, 0.0]),
        (3, "B", [0.0, 1.0]),
    ):
        rows.extend(_stretch_rows(stretch, mode, h, n=4, since=1))
        rows.extend(
            [
                _row(stretch=stretch, mode=mode, h=h, inp=[1.0, 0.0, 0.0, 0.0], since=4)
                for _ in range(4)
            ]
        )
    rec = mode_decode_report(rows)["modules"]["Core-0"]
    assert rec["lags"]["1"]["n"] == 16.0
    assert rec["lags"]["4"]["n"] == 16.0
    assert rec["lags"]["1"]["balanced_acc"] == 1.0
    assert rec["lags"]["8"]["n"] == 0.0


def test_snapshot_does_not_change_hashes():
    def _run(collect: bool) -> tuple[str, str, list]:
        org = Organism(tiny_config(3))
        env = CuedModeEnv(seed=3, input_size=4, length=16, hold_min=3, hold_max=5)
        log: list = []
        simulate(org, env, ticks=6, inner=2, state_log=log if collect else None)
        return complete_state_hash(org.kernel), complete_trace_hash(org.kernel.traces), log

    h_on, t_on, log = _run(True)
    h_off, t_off, _ = _run(False)
    assert h_on == h_off
    assert t_on == t_off
    assert log
    assert "Core-0" in log[0]["H"]
    assert "input" in log[0]


def test_write_run_records_mode_decode(tmp_path: Path):
    org = Organism(tiny_config(2))
    env = CuedModeEnv(seed=2, input_size=4, length=16, hold_min=3, hold_max=5)
    state_log: list = []
    rows = simulate(org, env, ticks=12, inner=2, state_log=state_log)
    decode = mode_decode_report(state_log)
    proto = tmp_path / "p.yaml"
    proto.write_text("name: t\nticks: 12\n", encoding="utf-8")
    report = write_run(
        out_dir=tmp_path / "run",
        protocol_path=proto,
        spec={"name": "t", "ticks": 12, "ticks_yaml": 12},
        organism=org,
        env=env,
        start_hash="x",
        metrics_rows=rows,
        run_source_hash="s",
        run_protocol_hash="p",
        write_checkpoint=False,
        extra_metrics=mode_decode_metrics(decode),
        mode_decode=decode,
    )
    assert "mode_decode" in report
    assert (tmp_path / "run" / "mode_decode.json").is_file()
    assert "mode_decode_n" in report["metrics"]
    assert "input" in report["mode_decode"]["modules"]


def test_resume_preserves_state_log(tmp_path: Path):
    from experiments.resume import load_experiment, save_experiment
    from storage.hashing import source_hash, substrate_config_hash

    org = Organism(tiny_config(2))
    env = CuedModeEnv(seed=2, input_size=4, length=8, hold_min=3, hold_max=5)
    env.reset()
    blob = [{"step": 0, "mode": "A", "H": {"Core-0": torch.zeros(4)}}]
    cfg = org.config
    meta = {
        "kind": "test",
        "source_hash": source_hash(),
        "protocol_hash": "test-protocol",
        "seed": 2,
        "arm": "B",
        "start_hash": "unused",
        "target_ticks": 8,
        "inner_ticks": 2,
        "substrate_config_hash": substrate_config_hash(cfg),
    }
    save_experiment(
        tmp_path,
        organism=org,
        env=env,
        completed_step=1,
        target_ticks=8,
        inner_ticks=2,
        metrics_rows=[],
        state_log=blob,
        resume_meta=meta,
    )
    other = Organism(tiny_config(2))
    env2 = CuedModeEnv(seed=2, input_size=4, length=8, hold_min=3, hold_max=5)
    loaded = load_experiment(tmp_path, organism=other, env=env2, expected=meta)
    assert loaded["state_log"][0]["mode"] == "A"
