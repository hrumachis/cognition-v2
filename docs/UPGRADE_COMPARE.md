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

Questions:

- R vs B: different field retention horizons without damaging prediction?
- G vs B: useful stable topology change rather than random neighbor churn?

## Commands

```bash
python main.py compare-upgrade
python main.py run experiments/v2-008-B.yaml
python main.py run experiments/v2-008-R.yaml
python main.py run experiments/v2-008-G.yaml
```

Do not freeze a Local-P2 from an unconfirmed or combined-flag run.

## Developmental 3-seed / 200-tick run

`experiments/runs/upgrade-compare-20260820T045112Z` is **not** confirmation.
`not_confirmed: true`. Full protocol is 10 seeds × 20k ticks.

Observed at 200 outer steps (too short to judge the 20k question):

- R vs B internal Δ mean 0.057, 3/3. CORE `|H|` sat near 1 while OUTER
  `|H|` ~0.45 — a timescale-band effect, not yet a prediction claim.
- G vs B Δ ~0. Neighbor identity turnover ~0.002 (B = 0). Surface
  motion has not reorganized topology on this horizon at `lr_geom=1e-4`.
