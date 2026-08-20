# Local-P1 — local next-activation prediction

Local-P0 is frozen. This is the first learning experiment on
`local-sphere-v1`. Dense-sphere Phase 1 numbers stay on that lineage.

`lr_pred` stays `0.001`. No `lr_r`, Hebbian, reconstruction, routing, or
Workbench.

## Question

> Does local prediction plasticity beat a frozen local predictor?

\[
\Delta = (\mathrm{MSE}_F - \mathrm{MSE}_P)/\mathrm{MSE}_F
\]

Positive means P is better. The claim is P>F on internal
\(\|P_{t-1}-X_t\|^2\), then fresh-state transfer of
\(w_{\mathrm{pred,self}}+W_{\mathrm{pred,local}}\).

## Arms

| arm | `lr_pred` |
| --- | --- |
| **F** | 0 |
| **P** | 0.001 |

Same seed, weights, topology, period-4 stream, inner ticks.

## Commands

```bash
python main.py confirm-local-p1
python main.py run experiments/v2-007-P.yaml
python main.py run experiments/v2-007-F.yaml
```

Windowed internal MSE at outer steps
`100, 500, 1000, 2000, 5000, 10000, 20000`. Transfer: implant learned
local predictors into a fresh organism on `sequence_seed=99` with
learners off.

## Results

See `docs/LOCAL_P1_RESULTS.md`.
