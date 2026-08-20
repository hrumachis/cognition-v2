# Live monitor

Host instrumentation. The monitor observes Cognition; Cognition does not
observe the monitor. `--live` must not change \(S_{t+1}\), RNG, traces,
or `complete_state_hash`.

Canonical experiment artifacts stay machine-readable (`metrics.csv`,
`report.json`, `impulse_decay.json`, …). The terminal view is
presentation only.

The first block is the causal story: what the environment showed, what
the organism emitted, external vs internal error (they are different
objectives), field saturation warnings, and which learning flags are
on. Output block means are **not** a class label; if all blocks are
similar the monitor says so instead of inventing a predicted symbol.
Engineering counters stay under `DETAIL`.

```bash
python main.py run experiments/v2-008-R.yaml
python main.py run experiments/v2-008-R.yaml --live
python main.py run experiments/v2-008-R.yaml --live --every 10 --verbose
python main.py run experiments/v2-008-R.yaml --ticks 1000 --live
python main.py compare-upgrade --seeds 1,2,3 --ticks 5000 --checkpoint-every 250 --live --every 50
python main.py compare-upgrade --resume experiments/runs/upgrade-compare-...
```

Activity deltas use cumulative `signal_count` and per-module
`_activation_count`, not the rolling trace buffer, so the display stays
correct after `TraceLog` capacity is exceeded. `--ticks` on `run`
overrides the YAML horizon and is recorded as `ticks` / `ticks_yaml` in
the report so provenance does not claim the YAML length.

Default confirmation seeds/ticks are unchanged. Development scale is
3 seeds × 5000 steps; 10 × 20k is confirmation-scale and is not the
default next run. Do not treat `--live` as a faculty.
