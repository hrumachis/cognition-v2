# Cued-mode developmental task

Not a numbered phase. Not a Memory faculty.

Two cycles, cue only at a mode switch, stretch lengths jittered from
the env seed. After the cue vanishes, symbol `0` may be followed by `1`
(mode A) or `3` (mode B).

## Baseline `v2-009-cued-mode`

Only `lr_pred=0.001`. Recurrent weights and \(r\) stay frozen.

Question:

> Does the existing recurrent state naturally retain the disappearing cue?

Inspect `uncued_ambiguous_acc` (current symbol 0 or 2, cue off). Also
`memory_lag_{1,4,8,12}_acc` and Output attractor stats.

One seed, 300 steps first. Do not add seeds if that is already poor.

```bash
python main.py run experiments/v2-009-cued-mode.yaml --ticks 300 --checkpoint-every 100 --live --every 10
python main.py inspect-run experiments/runs/<dir>
```

## If the baseline forgets: `v2-009-cued-mode-R`

Same env. `lr_r=0.01` (Phase 3 rate, not retuned). `lr_pred` stays
`0.001`. One short adaptive-retention arm against this baseline. Do not
run it until the prediction-only run is understood.

## What this is not

No GoalManager. No extra seeds or arms until one organism is understood.
The period-4 clock protocol is retired as the developmental task.
