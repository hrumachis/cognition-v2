# Phase 2 — prediction-informed routing

Phase 0 is frozen. Phase 1 is confirmed (`docs/PHASE1_RESULTS.md`).
`lr_pred` stays at `0.001`. The prediction rule does not change.

## Question

Cognition knows something (local next-activation \(P_t = W_{\mathrm{pred}} H_t\))
but cannot use it: \(W_{\mathrm{pred}}\) does not enter \(H_t = F(H_{t-1}, X_t)\),
so external output was identical in every Phase 1 pair.

Phase 2 asks:

> Can learned predictions improve allocation of computation?

Not merely “can we add routing?”

A useful result is fewer signals or activations at equal capability, or
better capability at equal computational budget. That is learned strategy
in v2 terms, without a StrategyCore.

## Arms

Matched organisms. Same seed, sphere weights, topology, input stream,
inner ticks, and prediction learner. Only routing information differs.

| arm | `routing.mode` | score |
| --- | --- | --- |
| **F** | `fixed` | flood every Output→middle edge |
| **S** | `sparse` | random dests at R's per-decision width; no \(W_r\) |
| **R** | `state` | \(z = W_r [H; 0] + b_r\) |
| **P** | `prediction` | \(z = W_r [H; P] + b_r\) |

Protocols: `experiments/v2-003-F.yaml`, `v2-003-S.yaml`, `v2-003-R.yaml`, `v2-003-P.yaml`.

S is the sparsity control. It is not another learned router. Compare-phase2 runs R first, copies its route-width sequence onto S, then S draws that many middle destinations from a seeded RNG. That holds the signal budget while removing learned selection.

## Mechanism

Do **not** score routes from `H[:n_edges]`. That assigns arbitrary meaning
to state coordinates.

The bootstrap Output sphere owns a learnable routing projection, one score
per outgoing internal edge:

\[
z = W_r [H; P] + b_r
\]

\(W_r\) has shape `(n_routes, 2N)`. The state arm zeros the \(P\) half.
Routes with \(z_i\) above threshold are gated on; if none survive, argmax
keeps at least one. `env.output` is always emitted.

Only Output routes. Middles still emit along their installed edges. Input
still fans out to every middle. Phase 2 allocates the **recurrent**
Output→middle drive, not the feed-forward path.

Timing on an Output activation:

```text
activate          → score previous P against this X_t
credit last route → Output's own ||P_{t-1}-X_t||^2, local EMA baseline
update W_pred     → Phase 1 rule, unchanged
form P_t          → W_pred H_t
score routes      → z = W_r [H_t; P_t] (+ zeros instead of P_t on arm R)
```

The routing update is a local fact on Output, not a kernel reward. The
kernel still has no `utility` / `reward` / `goal`.

## Measurements

- internal next-activation MSE (Phase 1 metric)
- external output-vs-next-pattern MSE
- signal count, activation count, Output→middle fanout
- which middles Output selected (`route` traces on R/P)
- T2 transfer: transplant \(W_{\mathrm{pred}}\) and \(W_r\) into a fresh
  organism (clock 0, empty queue, \(H=0\)), learners off, phase-shifted cycle

## Commands

```bash
python main.py compare-phase2
python main.py run experiments/v2-003-F.yaml
python main.py run experiments/v2-003-S.yaml
python main.py run experiments/v2-003-R.yaml
python main.py run experiments/v2-003-P.yaml
pytest tests/test_phase2_routing.py
```

## What this does not do

- no Workbench, no new modules, no topology edits
- no reconstruction / Hebbian / homeostasis
- no `lr_pred` change
- no StrategyCore, attention, or global router
- routing does not migrate off Output in this phase

## Results

See `docs/PHASE2_RESULTS.md`. Short version: S, R, and P all beat F 10/10. R vs S is a tie (4/10) at identical width and signal budget. P vs R is a tie (5/10). The flood-vs-gated gain is sparsity of recurrent feedback, not learned destination choice, and not \(P\).
