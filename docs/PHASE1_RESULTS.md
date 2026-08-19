# Phase 1 confirmation results

`lr_pred` was left at `0.001`. No other rates. Run:
`experiments/runs/phase1-confirm-20260819T081012Z/`.

Δ = (MSE_frozen − MSE_plastic) / MSE_frozen. Positive means plastic is better.

## In-distribution (same period-4 stream)

Seeds: 1, 2, 3, 4, 5, 11, 21, 42, 73, 101.

| | |
|---|---|
| mean Δ | 0.243 |
| median Δ | 0.250 |
| positive pairs | **10 / 10** |
| mean tail Δ | 0.337 |
| tail positive | **10 / 10** |
| mean MSE plastic | 0.106 |
| mean MSE frozen | 0.141 |

Seed 42 Δ = 0.231, matching the earlier single-run 23.1%. That seed was typical, not a fluke.

External output-vs-pattern MSE is identical within each pair. \(W_{\mathrm{pred}}\) does not enter \(H_t=F(H_{t-1},X_t)\).

## Where it improved (per sphere, mean Δ across 10 seeds)

| module | field | mean Δ | positive |
|---|---|---|---|
| Middle-2 | middle | 0.607 | 10/10 |
| Middle-3 | middle | 0.567 | 10/10 |
| Middle-0 | middle | 0.371 | 10/10 |
| Middle-1 | middle | 0.349 | 10/10 |
| Core-0 | core | 0.263 | 10/10 |
| Core-1 | core | 0.263 | 10/10 |
| Core-2 | core | 0.254 | 10/10 |
| Output | outer | 0.154 | 10/10 |
| Meta-0 | outer | 0.006 | 10/10 |
| Input | outer | 0.003 | 10/10 |

Predictive improvement concentrates in the middle field. Input and Meta barely move. Roles were not assigned.

## Held-out transfer

Train on one period-4 cycle (`sequence_seed=0`), freeze \(W_{\mathrm{pred}}\), test on a different cycle from the same family (`sequence_seed=99`).

| | |
|---|---|
| mean Δ | 0.105 |
| median Δ | 0.155 |
| positive pairs | **6 / 10** |
| mean MSE learned on B | 0.122 |
| mean MSE frozen on B | 0.138 |

There is a modest average transfer, not a clean win. Four seeds get worse on B. The spheres are not only memorizing the train cycle, but they have not learned a reliably reusable period-4 structure either.

## Status

- Phase 0: frozen
- Phase 1 mechanism: complete
- Phase 1 in-distribution: confirmed (10/10)
- Phase 1 transfer: mixed (6/10)
- Phase 2 (prediction-informed routing): not started
