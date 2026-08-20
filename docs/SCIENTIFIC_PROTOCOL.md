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
| 1 | local next-activation prediction (`lr_pred` only) | Does local prediction reduce \( \|P-X\|^2 \) without a global reward, and does it transfer? |
| 2 | prediction-informed routing on Output | Can learned predictions improve allocation of computation? |
| 3 | learnable per-point retention \(r\) | Can the organism learn what should persist, and for how long? |
| 4 | `CREATE CONNECT CLONE RETIRE` | Can the organism improve by editing its graph? |
| 5 | crystallization | Can a successful computation become a reusable module? |
| 6 | programs over traces | Can cognition learn abstractions over cognition? |
| 7 | mixed module kinds | Do routing and experience assign roles? |

Phase 0 must pass before any later phase is scientifically meaningful.

Dense internal matrices ended at `7b41e648`. The local-sphere substrate
(`docs/LOCAL_SPHERE.md`) is a new physics. **Local-P0 is frozen.** Do
not treat P1–P4B numbers from the dense lineage as local-sphere results.
Restart learning from local prediction on this substrate.

`experiments/v2-001.yaml` is Phase 0. Phase 0 is frozen.

Phase 1 enables **prediction-only** local plasticity
(`docs/PHASE1_TEMPORAL_CONTRACT.md`). `v2-002` sets `lr_pred=0.001` and
all other rates to 0. `v2-002-frozen` is identical except `lr_pred=0`.
Reports include internal next-activation \( \|P_{t-1}-X_t\|^2 \) and
external output-vs-next-pattern MSE, plus a per-sphere breakdown.
`python main.py confirm-phase1` runs paired seeds
`[1,2,3,4,5,11,21,42,73,101]` at frozen `lr_pred=0.001` vs `0`, then
held-out transfer: train on one period-4 cycle, freeze \(W_{\mathrm{pred}}\),
test on a different cycle from the same family.

No global reward. No Workbench. Phase 1 `lr_pred` stays `0.001`.

Confirmation (10 seeds): mean Δ = 0.243, 10/10 in-distribution. Fresh-state \(W_{\mathrm{pred}}\) transplant (`python main.py transfer-phase1`): T1 same-cycle 10/10 mean Δ 0.387; T2 phase-shift 10/10 mean Δ 0.328; T3 new permutation 10/10 mean Δ 0.284. See `docs/PHASE1_RESULTS.md`.

Phase 2 enables **prediction-informed routing** on the bootstrap Output
sphere (`docs/PHASE2_ROUTING.md`). Scores are \(z=W_r[H;P]+b_r\), not
`H[:n_edges]`. Four matched arms: F flood, S sparse-random at R's
per-decision width, R from \(H\), P from \([H;P]\).
`python main.py compare-phase2` runs seeds
`[1,2,3,4,5,11,21,42,73,101]` on `v2-003-{F,S,R,P}`, then T2 transfer.

Online: S, R, and P beat F 10/10 (mean Δ internal 0.48, ~8% fewer
signals, equal activations). R vs S is 4/10 at identical width and
signal count. P vs R is 5/10. The gated-vs-flood gain is sparsity, not
learned dest choice. See `docs/PHASE2_RESULTS.md`. Phase 2 is frozen.

Phase 3 enables **learnable per-point retention** \(r_i\in[0,1]\)
(`docs/PHASE3_RETENTION.md`). No Memory type. `lr_pred` stays `0.001`.
No Hebbian / reconstruction / homeostasis / learned routing.
`python main.py compare-phase3` runs matched F (frozen \(r=1-\lambda\))
vs L (`lr_r=0.01`) on `multi_timescale` (lags 1/4/16 + noise).

Developmental-1 (periodic env) is frozen: L vs F Δ = −0.245, 0/10.
Developmental-2 is delayed-copy \(A_t=u_t, B_t=u_{t-1}, C_t=u_{t-4},
D_t=u_{t-16}\) with the retention gradient using \(W_{\mathrm{pred},t-1}\).
`lr_r` stays `0.01`. Online L vs F mean Δ = −0.161, **2/10**; external
0/10; T2 0/10. See `docs/PHASE3_RESULTS.md`. **Phase 3 is NEGATIVE,
scientifically valid:** this one-step retention-credit rule does not
learn useful long-timescale persistence. Do not tune `lr_r`.

Phase 4 enables **CREATE CONNECT CLONE RETIRE** on Output
(`docs/PHASE4_CONSTRUCTION.md`). Matched frozen topology vs Workbench.
`python main.py compare-phase4`. Compose/resize stay off. `lr_pred`
stays `0.001`. Developmental-1: W submits ~380 blobs/seed, 0 succeed,
graph unchanged, accuracy identical. Action channel reached; valid
programs no; graph edits 0; self-construction **not tested**. See
`docs/PHASE4_RESULTS.md`.

Phase 4A returns Workbench and environment outcomes as facts
(`kernel.workbench.result`, `env.state` parity target) and gives
external sockets independent identity-init heads. No instruction
transducer. No F/R/A structural comparison until valid edits exist. Do
not force CREATE. The later structural comparison is adaptive vs random
valid edits (A>R), not merely A>F.

Phase 4B is micro-goal reaching (`docs/PHASE4B_REACH.md`). `ReachEnv`
supplies position and target as facts. The last `env.output` of an inner
window is the action. Credit is post-clamp \(\delta a\), not raw
\(\varepsilon\): \(\Delta W_a=\eta s\,\delta a\, H^\top\). Defaults
\(\eta=\sigma=0\). Arms F/R/A; claim is A>R. `lr_pred` stays `0.001`.
No GoalManager. Do not tune \(\eta\) or \(\sigma\).
Developmental-1 (raw \(\varepsilon\)) is a valid negative for that
credit rule. After \(\delta a\) credit, a direct-state sanity control
reaches; organism A>R is still not confirmed (~70% actuator saturation).
The remaining question is Output representation, not \(\eta\)/\(\sigma\).
See `docs/PHASE4B_RESULTS.md`.

The blueprint upgrade (`docs/BLUEPRINT_UPGRADE.md`) is **not** a numbered
phase. `radial_timescales` and `learnable_geometry` default off. Local-P0
is frozen; Local-P1 is the local-sphere learning baseline. Measure
baseline vs radial-only vs geometry-only (`python main.py compare-upgrade`);
report CORE/MIDDLE/OUTER `saturation_frac` and impulse-decay before
interpreting R; report per-rebuild geometry churn/spread before
interpreting G. Do not enable both flags together until each arm is
known. Do not treat an unconfirmed upgrade run as Local-P2. Do not tune
`lr_pred` or leak. No GoalManager. `blueprint.md` is the founding
thesis; `upgrade-blueprint.md` is only a pointer.

A period-4 `signal_prediction` stream is a clock. Local internal
prediction can succeed while Output collapses to a low-period attractor
and external next-pattern error stays high; that mismatch is
measurement only. `cued_mode` requires retaining which of two cycles is
active after a disappearing cue; stretch lengths are seed-jittered so
the organism cannot count modulo 32. Score uncued ambiguous steps
(current 0 or 2, cue off) and error vs distance from the last cue.
One seed that explains a failure beats replicating a clock.
`v2-009-cued-mode` is prediction-only (`lr_pred=0.001`, `lr_r=0`);
`v2-009-cued-mode-R` is the matched `lr_r=0.01` arm. Both 300-step
seed-1 runs scored 0% uncued-ambiguous; do not add seeds.
`CuedModeEnv` scores one Output per outer step. Reports record
per-field \(r\) initial/final/\(\Delta r\), CORE/MIDDLE/OUTER
`saturation_frac`, and a host-only H→mode decoder on cue-off
ambiguous steps (leave-one-stretch-out ridge; input-only control
should be near 50%). That decoder is not fed back into Cognition.
`python main.py inspect-run` prints those keys from a finished report.
Do not retune `lr_r` or enable Hebbian \(W_h\) until decodability is
known.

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
