# Cued-mode developmental task

Not a numbered phase. Not a Memory faculty.

Two cycles, cue only at a mode switch, stretch lengths jittered from
the env seed. After the cue vanishes, symbol `0` may be followed by `1`
(mode A) or `3` (mode B).

`CuedModeEnv.one_action_per_step` is true: task scoring uses one Output
per outer step, matching attractor analysis. Kernel `n_outputs` still
counts inner emissions. Reports also record `n_eval`.

## Results so far

Both 300-step seed-1 arms scored **0%** `uncued_ambiguous_acc`. Lag
curves and external MSE matched. Adaptive `lr_r=0.01` did not help;
internal prediction got worse. Do not add seeds or stretch to 1000
steps.

Those runs did not record whether \(r_i\) moved, and they did not ask
whether some sphere already holds the mode. Host-side reports now
include \(r\) change, CORE/MIDDLE/OUTER saturation, and an **H→mode
decoder**.

The decoder is scientific instrumentation only. It never writes into
Cognition. It trains a class-balanced ridge classifier to predict A vs
B from each module's \(H\) on **cue-off ambiguous** steps (symbol 0 or
2). Split is leave-one-stretch-out so adjacent rows of the same stretch
cannot leak. An **input-only** control on those states should sit near
50%. Also reported: accuracy vs time since cue (lags 1/4/8/12).

After a short re-measure of the same 300-step pair:

- Some sphere \(\gg 50\%\) while Output behavior stays 0% → internal
  memory exists; next is readout/routing, not memory formation.
- Every module \(\approx 50\%\) → no persistent mode representation;
  next is not more \(r\).
- R decodable and baseline not → retention preserves information but
  currently wrecks readout (saturation).

Do not retune `lr_r`. Do not enable Hebbian \(W_h\). No GoalManager.

## Baseline `v2-009-cued-mode`

Only `lr_pred=0.001`. Recurrent weights and \(r\) stay frozen.

Question:

> Does the existing recurrent state naturally retain the disappearing cue?

## Matched arm `v2-009-cued-mode-R`

Same env. `lr_r=0.01` (Phase 3 rate, not retuned). `lr_pred` stays
`0.001`. Already run once at 300 steps; a re-run populates \(r\)-change
and mode-decode keys.

```bash
python main.py run experiments/v2-009-cued-mode.yaml --ticks 300 --checkpoint-every 100 --live --every 10
python main.py run experiments/v2-009-cued-mode-R.yaml --ticks 300 --checkpoint-every 100 --live --every 10
python main.py inspect-run experiments/runs/<dir>
```

## What this is not

No GoalManager. No extra seeds. The period-4 clock protocol is retired
as the developmental task.
