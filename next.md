# next.md

Do **not** resume the 3×5000 B/R/G ladder. Seed 1 already showed B≈G
externally, R slightly better but CORE 100% saturated, and a period-4
clock is a poor organism test.

**This patch:**
- compare-upgrade reports actual `ticks` plus `ticks_yaml`
- reports label `trace_n_*` (capped window) vs `cumulative_*` counts
- Output attractor diagnostic (unique patterns, lag 1–16, selectivity)
- `cued_mode` env: A=0→1→2→3, B=0→3→2→1, cue only at mode switch

**Not done:** no training run. Do not continue seeds 2–3 of the clock
protocol.

Next *experiment*, when you choose to run one seed:

```bash
python main.py run experiments/v2-009-cued-mode.yaml --ticks 300 --live --every 10
```
