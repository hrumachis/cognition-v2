# Scientific protocol

## Thesis

Intelligence may emerge from persistent adaptive computational modules that can exchange signals, modify their internal dynamics, dynamically route computation, and construct reusable new modules from experience, without human-defined cognitive faculties or a universal scalar reward.

## What we do not specify

The organism is not required to have logic, abstraction, goals, strategy, short/long-term memory, a world model, attention, emotion, a self, creativity, or reasoning. Those are observable hypotheses. Alien but useful organization is a success, not a failure.

## Phases

Enable one mechanism at a time. Otherwise a behavior change cannot be attributed.

| Phase | Enabled | Question |
| ----- | ------- | -------- |
| 0 | kernel, signals, spheres, harmonic edges, protected seed, I/O sockets | Is the substrate mechanically correct? |
| 1 | local plasticity | Can dynamics become predictive without a global reward? |
| 2 | learned routing | Do modules specialize across signal regimes? |
| 3 | (no new types) temporal tasks | Does persistence emerge because it is useful? |
| 4 | `CREATE CONNECT CLONE RETIRE` | Can the organism improve by editing its graph? |
| 5 | crystallization | Can a successful computation become a reusable module? |
| 6 | programs over traces | Can cognition learn abstractions over cognition? |
| 7 | mixed module kinds | Do routing and experience assign roles? |

Phase 0 must pass before any later phase is scientifically meaningful.

`experiments/v2-001.yaml` is Phase 0. Phase 0 is frozen.

Phase 1 enables **prediction-only** local plasticity
(`docs/PHASE1_TEMPORAL_CONTRACT.md`). `v2-002` sets `lr_pred=0.001` and
all other rates to 0. `v2-002-frozen` is identical except `lr_pred=0`.
Reports include internal next-activation \( \|P_{t-1}-X_t\|^2 \) and
external output-vs-next-pattern MSE. Those are different quantities.
No global reward. No routing or Workbench yet.

## External measurements (not kernel rewards)

- Capability: task performance reported by the environment
- Adaptation: Δ performance after experience
- Transfer: unseen related tasks
- Efficiency: useful computation / (CPU, memory, signals)
- Structural growth: created / retained / retired modules and edges
- Memory emergence: retention horizon, interference, recall, locality
- Modular specialization: selective activity by regime
- Cumulative intelligence: \(C(T \mid K_{\mathrm{experienced}})\) vs \(C(T \mid K_{\mathrm{fresh}})\)

An efficiency sensor reports “this operation consumed 314 µs”. It does not report “−0.314 badness”.

## Controls

Every architectural claim needs an ablation.

- Dynamic modules vs fixed graph
- Harmonic projections vs random sparse
- Self-routing vs fixed routing
- Persistent state vs reset state
- Module construction vs no construction

Phase 4 in particular compares a Workbench-enabled organism against an identical seed whose topology is frozen.

## Reproducibility

Logical microticks, monotonic signal ids, per-module RNGs derived from `(seed, module_id)`, and cloned payloads. Two organisms built from the same seed and fed the same inputs must produce identical `complete_state_hash` and `complete_trace_hash` values. Checkpoints restore weights, topology, queue, and clock. Wall-clock measurements are excluded from organism-facing telemetry so host timing cannot desynchronize twins.

Each run under `experiments/runs/<id>/` writes tracked `manifest.json`, `protocol.yaml`, `report.json`, `metrics.csv`, and `trace_summary.json`. Tensors live in ignored `live/`. The manifest records source hash and protocol hash frozen at process start (before organism construction), plus seed, PyTorch version, device, dtype, and start/end state hashes.

## Teacher / LLM

Not in v2.0. A later `Teacher` socket may attach an external model. Teacher information is not the Cognition architecture and must not write sphere weights directly.
