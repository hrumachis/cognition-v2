# cognition-v2

A minimal computational organism that can construct its own cognitive organization.

The kernel is physics: signals, spheres, time, persistence, resources, external sockets, and an immutable Module Workbench. Abstraction, logic, memory types, world models, strategy, personality, and goals are not installed as faculties.

See `blueprint.md` for the founding thesis, `docs/BLUEPRINT_UPGRADE.md` for the optional surface-geometry / timescale-band upgrade (flags default off; enable one at a time), and `docs/` for architecture, invariants, and the scientific protocol.

## Setup

```bash
pip install -r requirements.txt
```

CPU is enough. GPU is optional.

## Run

```bash
python main.py run experiments/v2-001.yaml
python main.py validate
python main.py confirm-phase1
python main.py transfer-phase1
python main.py compare-phase2
python main.py compare-phase3
python main.py compare-phase4
python main.py compare-upgrade
python main.py compare-upgrade --seeds 1,2,3 --ticks 5000 --live
python main.py inspect-run experiments/runs/<dir>
pytest
```

`v2-001` is Phase 0 (frozen). Phase 1 is local next-activation prediction:

```bash
python main.py run experiments/v2-002.yaml
python main.py run experiments/protocols/v2-002-frozen.yaml
```

The frozen protocol is the same path with `lr_pred: 0`. Fresh-state transfer (transplant \(W_{\mathrm{pred}}\) only): `python main.py transfer-phase1`. Results: `docs/PHASE1_RESULTS.md`.

Phase 2 is prediction-informed routing on Output (`docs/PHASE2_ROUTING.md`). Three matched arms, `lr_pred` still `0.001`:

```bash
python main.py run experiments/v2-003-F.yaml
python main.py run experiments/v2-003-S.yaml
python main.py run experiments/v2-003-R.yaml
python main.py run experiments/v2-003-P.yaml
python main.py compare-phase2
```

Results: `docs/PHASE2_RESULTS.md`. S is the matched sparse-random control for R. Phase 2 is frozen.

Phase 3 is adaptive per-point retention (`docs/PHASE3_RETENTION.md`). No Memory type. `lr_pred` still `0.001`:

```bash
python main.py run experiments/v2-004-F.yaml
python main.py run experiments/v2-004-L.yaml
python main.py compare-phase3
```

Results: `docs/PHASE3_RESULTS.md`. Phase 3 is a valid negative (one-step
retention credit).

Phase 4 is self-construction (`docs/PHASE4_CONSTRUCTION.md`):

```bash
python main.py run experiments/v2-005-F.yaml
python main.py run experiments/v2-005-W.yaml
python main.py compare-phase4
```

Results: `docs/PHASE4_RESULTS.md`. Developmental-1 did not produce valid
programs (0 graph edits); self-construction is **not tested**. Phase 4A
closes the actuator/consequence loop with Workbench and env facts.

Phase 4B is micro-goal reaching (`docs/PHASE4B_REACH.md`):

```bash
python main.py run experiments/v2-006-F.yaml
python main.py run experiments/v2-006-R.yaml
python main.py run experiments/v2-006-A.yaml
python main.py compare-phase4b
```

F frozen actuator, R exploration only, A goal-relative update. The
claim is A>R. `lr_pred` still `0.001`. No GoalManager. Results:
`docs/PHASE4B_RESULTS.md`. The local rule reaches when H is
`[pos, target]`; the organism still does not (A vs R tied).

The blueprint upgrade (`docs/BLUEPRINT_UPGRADE.md`, `docs/UPGRADE_COMPARE.md`)
is not a numbered phase. Baseline vs radial-only vs geometry-only:

```bash
python main.py compare-upgrade
python main.py compare-upgrade --seeds 1,2,3 --ticks 5000 --checkpoint-every 250 --live --every 50
```

`lr_pred` still `0.001`. Do not enable both flags on one arm.
`--live` is host instrumentation (`docs/LIVE_MONITOR.md`); it does not
enter the organism. `run --ticks N` overrides the YAML horizon and
records `ticks`/`ticks_yaml`. Reports separate capped-trace counts from
kernel cumulative counts and include Output attractor stats. The
period-4 clock is not the next organism test; `cued_mode` is
(`experiments/v2-009-cued-mode.yaml`, `docs/CUED_MODE.md`). Baseline is
prediction-only (`lr_pred=0.001`, `lr_r=0`). `v2-009-cued-mode-R` is
the matched `lr_r=0.01` arm; both 300-step seed-1 runs scored 0%
uncued-ambiguous. Do not add seeds. Reports record per-field \(r\)
change, CORE/MIDDLE/OUTER saturation, and a host-only H→mode decoder
on cue-off ambiguous states. `CuedModeEnv` scores one Output per outer
step. `inspect-run` prints memory, attractor, \(r\), saturation, and
mode-decode keys from a finished `report.json`.

## Phase 0 must pass first

Signals route, spheres stay finite, modules cannot forge provenance or touch each other's state, harmonic fans are exact, the protected seed cannot be removed or rewired, checkpoints restore, and two identical seeds replay identical state and trace hashes.

A run writes tracked artifacts under `experiments/runs/<id>/` (`manifest.json`, `protocol.yaml`, `report.json`, `metrics.csv`, `trace_summary.json`). Checkpoints stay in ignored `live/`. Pre-hardening artifacts live under `experiments/archive/`. Review notes live under `docs/reviews/`.

Dense-sphere physics is frozen at `7b41e648` (`docs/DENSE_SPHERE.md`).
Current runtime is local-sphere-v1 (`docs/LOCAL_SPHERE.md`). Local-P0 is
frozen. Inter-sphere harmonic mapping is unchanged. Do not load dense
checkpoints into this runtime. Restart learning from local prediction.
