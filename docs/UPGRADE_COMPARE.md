# Upgrade compare — B / R / G

Local-P0 is frozen. Local-P1 is the local-sphere learning baseline.
This is **not** a numbered phase. Flags stay off on Local-P1.

`lr_pred` stays `0.001`. Enable one upgrade mechanism at a time.

## Arms

| arm | `radial_timescales` | `learnable_geometry` |
| --- | ------------------- | -------------------- |
| **B** | off | off |
| **R** | on | off |
| **G** | off | on |

Same seed, weights family, period-4 stream, inner ticks. No Hebbian,
routing, or Workbench.

Questions (the interesting ones — different \(\tau\) by field is *imposed*):

- R vs B: does the timescale prior produce better useful computation
  **without** CORE sitting on the clip boundary (`saturation_frac`,
  `|H_i|\ge 0.99`)? Impulse-decay curves after training are the
  retention measurement. Later: does information segregate by temporal
  scale without being told what it means?
- G vs B: per-rebuild churn \(T_t\), cumulative \(T_{0,t}\), coordinate
  displacement, and concentration (spread vs collapse) — organizing,
  churning, collapsing, or not moving?

## Commands

```bash
python main.py compare-upgrade
python main.py compare-upgrade --seeds 1,2,3 --ticks 5000 --checkpoint-every 250 --live --every 50
python main.py compare-upgrade --resume experiments/runs/upgrade-compare-...
python main.py run experiments/v2-008-B.yaml
python main.py run experiments/v2-008-R.yaml --live --ticks 1000
python main.py run experiments/v2-008-G.yaml
```

`--ticks` is stored as `ticks` with `ticks_yaml` for the original YAML
horizon. `trace_n_signals` is the capped TraceLog window;
`cumulative_signal_count` is the kernel whole-run counter. Reports also
include Output attractor stats (`n_unique_patterns`, `dominant_period`,
`mean_block_selectivity`, lag similarities).

The period-4 clock (`signal_prediction`) is a substrate test, not an
organism test. Developmental memory work uses `cued_mode`
(`experiments/v2-009-cued-mode.yaml`): two cycles, cue only at a mode
switch, stretch lengths jittered from the env seed (not a period-32
clock). The baseline is prediction-only (`lr_pred=0.001`, `lr_r=0`).
`v2-009-cued-mode-R` is the matched `lr_r=0.01` arm; both 300-step
runs scored 0% uncued-ambiguous. `CuedModeEnv` scores one Output per
outer step. Reports include uncued-ambiguous accuracy, memory-lag
curves, per-field \(r\) change, CORE/MIDDLE/OUTER saturation, and a
host-only H→mode decoder (input control should be near 50%).
`python main.py inspect-run` prints those keys. Do not resume the
3×5000 clock ladder. `--live` does not change hashes
(`docs/LIVE_MONITOR.md`).

Reports include per-field `saturation_frac` (end and mean over outer
steps), an `impulse_decay.json` probe, and geometry rebuild stats
(`churn_mean`, `turnover_cumul`, `geom_concentration`,
`geom_displacement`, `geom_nn_cosine`). Do not tune leak. Do not freeze
a Local-P2 from an unconfirmed or combined-flag run.

## Developmental 3-seed / 200-tick run

`experiments/runs/upgrade-compare-20260820T045112Z` is **not** confirmation.
`not_confirmed: true`. Full protocol is 10 seeds × 20k ticks.

Observed at 200 outer steps (too short to judge the 20k question):

- R vs B internal Δ mean 0.057, 3/3. CORE `|H|` sat near 1 while OUTER
  `|H|` ~0.45 — a timescale-band effect, not yet a prediction claim.
- G vs B Δ ~0. Neighbor identity turnover ~0.002 (B = 0). Surface
  motion has not reorganized topology on this horizon at `lr_geom=1e-4`.
