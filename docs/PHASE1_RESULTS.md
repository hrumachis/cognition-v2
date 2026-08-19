# Phase 1 results

`lr_pred` stayed at `0.001`. No other rates. No topology changes.

Δ = (MSE_frozen − MSE_learned) / MSE_frozen. Positive means learned \(W_{\mathrm{pred}}\) is better.

## In-distribution online learning — CONFIRMED

`python main.py confirm-phase1`  
`experiments/runs/phase1-confirm-20260819T081012Z/`

Same period-4 stream, 10 seeds. Plastic vs frozen **while learning**.

| | |
|---|---|
| mean Δ | 0.243 |
| median Δ | 0.250 |
| positive pairs | **10 / 10** |
| mean tail Δ | 0.337 (10/10) |
| mean MSE plastic | 0.106 |
| mean MSE frozen | 0.141 |

Seed 42 Δ = 0.231 was typical (range ~18–29%).

External output MSE is identical in every pair. \(W_{\mathrm{pred}}\) does not enter \(H_t=F(H_{t-1},X_t)\).

Per-sphere mean Δ (10 seeds): Middle-2/3 ~0.61/0.57, other middles ~0.35–0.37, cores ~0.26, Output 0.15, Input/Meta ~0. Call this **differential predictive adaptation**, not specialization: those spheres already differ in size and traffic.

## Fresh-state transfer — CONFIRMED

`python main.py transfer-phase1`  
`experiments/runs/phase1-transfer-20260819T082409Z/`

Train on identity cycle A. Copy **only** \(W_{\mathrm{pred}}\) into a brand-new organism (clock 0, empty queue, \(H=0\), plasticity off). Compare to a fresh unlearned twin on the same test stream. Clocks matched at 385 for every pair.

| level | question | mean Δ | median Δ | positive |
|---|---|---|---|---|
| **T1** | same cycle A, fresh state | **0.387** | 0.401 | **10 / 10** |
| **T2** | phase shift `2,3,0,1` | **0.328** | 0.382 | **10 / 10** |
| **T3** | different permutation | **0.284** | 0.311 | **10 / 10** |

T1 is stronger than online learning (0.387 vs 0.243) because the test starts with already-learned weights, not a cold \(W_{\mathrm{pred}}\). Frozen T1 MSE = 0.141, the same as in-distribution frozen — starting conditions are matched.

The earlier 6/10 “transfer” number was invalid: learned-B continued from train clock 769 with residual \(H\) and queue; frozen-B started at 385.

## What this locks

1. Online prediction: confirmed.  
2. Persistent knowledge after state reset (T1): confirmed. Experience became \(W_{\mathrm{pred}}\), independent of transient activity.  
3. Structural generalization (T2/T3): confirmed on this family, weaker than T1 as expected.

Internal knowledge improves. Behavior does not. Phase 2 is: can those predictions influence computation? Not started.
