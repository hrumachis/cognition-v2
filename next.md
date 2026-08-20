# next.md

v2-009 baseline and R both scored 0% uncued-ambiguous at 300 steps.
Do not add seeds or run 1000 steps.

Instrumentation is in: per-field and per-module `r_initial` / `r_final`
/ Δr, frac_changed, bound fractions, CORE/MIDDLE/OUTER saturation.
`CuedModeEnv.one_action_per_step` is true.

**Not done:** no diagnostic re-run, so existing reports lack r-change
keys.

When you choose to re-measure the same short pair:

```bash
python main.py run experiments/v2-009-cued-mode.yaml --ticks 300 --checkpoint-every 100 --live --every 10
python main.py run experiments/v2-009-cued-mode-R.yaml --ticks 300 --checkpoint-every 100 --live --every 10
python main.py inspect-run experiments/runs/<dir>
```

If r barely moved: diagnose the retention gradient. If r moved and
memory stayed 0%: r is insufficient; next is not more r.
