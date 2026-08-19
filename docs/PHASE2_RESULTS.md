# Phase 2 results

`lr_pred` stayed at `0.001`. Prediction rule unchanged. Topology unchanged.

Four matched arms, 10 seeds `[1,2,3,4,5,11,21,42,73,101]`, clocks 385=385.

- **F** — fixed flood of every Output→middle edge
- **S** — random dests at R's per-decision width; no \(W_r\)
- **R** — \(z = W_r[H;0]+b_r\)
- **P** — \(z = W_r[H;P]+b_r\)

S is paired to R: compare-phase2 copies R's route-width sequence, then S draws that many middles from a seeded RNG. Per seed, S and R have identical width, identical Output→middle count, and identical total signal count.

Δ vs F = (MSE_F − MSE_arm) / MSE_F.  
Δ R vs S = (MSE_S − MSE_R) / MSE_S. Positive means R is better than S.

`python main.py compare-phase2`  
`experiments/runs/phase2-compare-20260819T094427Z/`

The earlier F/R/P-only run is `phase2-compare-20260819T091521Z`. F, R, and P numbers match this run seed-for-seed.

## Online

| | F | S | R | P |
|---|---|---|---|---|
| mean internal MSE | 0.106 | 0.056 | 0.056 | 0.056 |
| mean external MSE | 0.723 | 0.531 | 0.531 | 0.526 |
| mean signals | 12112 | 11194 | 11194 | 11183 |
| mean activations | 3171 | 3171 | 3171 | 3171 |
| Output→middle signals | 1528 | 610 | 610 | 599 |
| mean route width | 4 (flood) | 1.60 | 1.60 | 1.57 |

| contrast | mean Δ internal | positive | mean Δ external | signal ratio |
|---|---|---|---|---|
| **S vs F** | **0.477** | **10 / 10** | 0.265 (10/10) | 0.924 (10/10 fewer) |
| **R vs F** | **0.477** | **10 / 10** | 0.265 (10/10) | 0.924 (10/10 fewer) |
| **P vs F** | **0.480** | **10 / 10** | 0.271 (10/10) | 0.923 (10/10 fewer) |
| **R vs S** | 0.002 | **4 / 10** | 0.000 (3/10) | 1.000 |
| **P vs R** | 0.007 | 5 / 10 | 0.009 (8/10) | 0.999 |

Gating Output's recurrent drive beats flooding it. Random sparse (S) is enough. \(W_r\) does not beat equally sparse arbitrary dests. \(P\) does not beat \(H\).

Activations are identical. Input still fans out to every middle. This is signal/routing allocation, not module-compute allocation.

## T2 transfer

Train on identity cycle A. Copy \(W_{\mathrm{pred}}\) (and \(W_r\) for R/P) into a brand-new organism, learners off, phase-shifted cycle `2,3,0,1`. S again uses R's T2 widths. Clocks 385=385.

| | F | S | R | P |
|---|---|---|---|---|
| mean internal MSE | 0.095 | 0.044 | 0.043 | 0.043 |
| mean external MSE | 0.736 | 0.509 | 0.509 | 0.501 |
| mean signals | 12112 | 11099 | 11099 | 11089 |

| contrast | mean Δ internal | positive |
|---|---|---|
| **S vs F** | **0.537** | **10 / 10** |
| **R vs F** | **0.541** | **10 / 10** |
| **P vs F** | **0.542** | **10 / 10** |
| **R vs S** | 0.010 | 5 / 10 |
| **P vs R** | 0.010 | 5 / 10 |

Sparsity transfers. Learned dest selection does not separate from S.

## What this locks

1. **Selective recurrent routing vs flood: confirmed.** ~48% lower internal MSE, ~27% lower external MSE, ~8% fewer signals, equal activations. First v2 mechanism that changes external behavior.  
2. **Learned dest selection vs matched sparse random: not confirmed.** R vs S is 4/10 online, 5/10 on T2. Width and signal budget match exactly. The gain is sparsity of Output→middle feedback, not \(W_r\).  
3. **Prediction-informed vs state scores: not confirmed.** P vs R remains 5/10. \(P=W_{\mathrm{pred}}H\) is a linear map of \(H\), so R can absorb the same function class.  
4. **Module activations: unchanged.** A later stage can gate Input→middle if the question is conditional neural compute.

Phase 2 can freeze on those four statements. Do not tune `lr_pred`. Do not start Phase 3 until the next question is specified.
