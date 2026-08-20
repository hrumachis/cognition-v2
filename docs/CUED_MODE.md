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

Those reports did not record whether \(r_i\) moved. Host-side
instrumentation now writes per-field and per-module `r_initial`,
`r_final`, \(\Delta r\), mean/std/min/max, `frac_changed`
(\(|\Delta r|>10^{-4}\)), bound fractions, and CORE/MIDDLE/OUTER
`saturation_frac`. `inspect-run` prints the field summaries.

Diagnosis after a short re-measure:

- \(r\) barely moved → retention gradient is too weak; diagnose that.
- \(r\) moved and memory stayed 0% → persistence alone cannot form a
  mode-specific recurrent representation. That is not more \(r\).

Do not retune `lr_r`. No GoalManager. No \(W_h\) change until this
split is known.

## Baseline `v2-009-cued-mode`

Only `lr_pred=0.001`. Recurrent weights and \(r\) stay frozen.

Question:

> Does the existing recurrent state naturally retain the disappearing cue?

## Matched arm `v2-009-cued-mode-R`

Same env. `lr_r=0.01` (Phase 3 rate, not retuned). `lr_pred` stays
`0.001`. Already run once at 300 steps; a re-run is only to populate
\(r\)-change keys.

```bash
python main.py run experiments/v2-009-cued-mode.yaml --ticks 300 --checkpoint-every 100 --live --every 10
python main.py run experiments/v2-009-cued-mode-R.yaml --ticks 300 --checkpoint-every 100 --live --every 10
python main.py inspect-run experiments/runs/<dir>
```

## What this is not

No GoalManager. No extra seeds. The period-4 clock protocol is retired
as the developmental task.
