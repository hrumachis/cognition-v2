# Phase 3 results

`lr_pred` stayed at `0.001`. No Hebbian / reconstruction / homeostasis /
learned routing. Topology unchanged.

Two matched arms, 10 seeds `[1,2,3,4,5,11,21,42,73,101]`, clocks 769=769.

- **F** — \(r_i\) frozen at \(1-\lambda=0.6\)
- **L** — \(r_i\) adapted from local \(\|P_{t-1}-X_t\|^2\) at `lr_r=0.01`

Δ = (MSE_F − MSE_L) / MSE_F. Positive means learnable retention is better.

`python main.py compare-phase3`  
`experiments/runs/phase3-compare-20260819T101742Z/`

## Online — L vs F NOT CONFIRMED (L is worse)

Same four-channel stream (lags 1 / 4 / 16 + noise), learners on.

| | F | L |
|---|---|---|
| mean internal MSE | 0.099 | 0.123 |
| mean external MSE | 0.904 | 1.028 |
| positive internal pairs | | **0 / 10** |
| mean Δ internal | | **−0.245** |
| mean Δ external | | −0.138 (0/10) |

Input-sphere channel MSE is essentially identical (A/B/C/D Δ < 5e-5).
The damage is in recurrent dynamics, not in Input's own predictor.

## Learned \(r\) — moved, not organized as hoped

F stays at \(r=0.6\) exactly, every sphere, every seed.

L means across 10 seeds:

| sphere | mean \(r\) | std | frac \(r>0.8\) | frac \(r<0.2\) |
|---|---|---|---|---|
| Input, Meta-0 | 0.600 | ~0 | 0 | 0 |
| Middle-0..3 | 0.61–0.66 | 0.02–0.08 | ≤0.05 | 0 |
| Cores | 0.64–0.66 | 0.05–0.07 | ≤0.03 | 0 |
| **Output** | **0.861** | 0.21 | **0.72** | 0.02 |

Output polarized toward retain-almost-everything. Middles did **not**
split into a fast sphere and a slow sphere. No unit-wise bimodal
`0.05 … 0.97` pattern on the middles.

## T2 transfer — harmful \(r\) persists

Transplant \(W_{\mathrm{pred}}\) and \(r\) into a fresh organism, learners
off, periodic channels phase-shifted (`rotate=1`). Clocks 769=769.

| | F | L |
|---|---|---|
| mean internal MSE | 0.081 | 0.181 |
| mean Δ | | **−1.40** (0/10) |
| mean external MSE | 0.897 | 1.107 |

The transferred \(r\) is worse than the online L run. Persistence of a
bad timescale map is still persistence.

## What this locks

1. Adaptive retention is implemented: \(r\) is a real parameter, local,
   checkpointed, and it moves under prediction error.  
2. **This update does not beat a fixed leak on this family.** 0/10.  
3. Differential timescales did not appear as a middle-sphere
   specialization. Output became mostly sticky, which is a plausible
   reason the recurrent mix got worse.  
4. Do not tune `lr_r` or the \(r\)-gradient in a hunt for a sign flip.
   The next question is whether a different local credit (route-specific
   future, uncertainty, or gating Input→middle) is needed — that is a
   new hypothesis, not a Phase-3 hyperparameter.

Phase 2 remains frozen. Phase 3's *mechanism* is in; the *claim*
“learnable persistence helps” is not confirmed here.
