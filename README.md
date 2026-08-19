# cognition-v2

A minimal computational organism that can construct its own cognitive organization.

The kernel is physics: signals, spheres, time, persistence, resources, external sockets, and an immutable Module Workbench. Abstraction, logic, memory types, world models, strategy, personality, and goals are not installed as faculties.

See `blueprint.md` for the founding decisions and `docs/` for architecture, invariants, and the scientific protocol.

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
pytest
```

`v2-001` is Phase 0 (frozen). Phase 1 is local next-activation prediction:

```bash
python main.py run experiments/v2-002.yaml
python main.py run experiments/protocols/v2-002-frozen.yaml
```

The frozen protocol is the same path with `lr_pred: 0`. Reports include internal next-activation prediction MSE, per-sphere breakdowns, and external output-vs-pattern MSE. Multi-seed confirmation: `python main.py confirm-phase1`. Results: `docs/PHASE1_RESULTS.md`.

## Phase 0 must pass first

Signals route, spheres stay finite, modules cannot forge provenance or touch each other's state, harmonic fans are exact, the protected seed cannot be removed or rewired, checkpoints restore, and two identical seeds replay identical state and trace hashes.

A run writes tracked artifacts under `experiments/runs/<id>/` (`manifest.json`, `protocol.yaml`, `report.json`, `metrics.csv`, `trace_summary.json`). Checkpoints stay in ignored `live/`. Pre-hardening artifacts live under `experiments/archive/`. Review notes live under `docs/reviews/`.
