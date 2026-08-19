# Phase 2 results

`lr_pred` stayed at `0.001`. Prediction rule unchanged. Topology unchanged.

Three matched arms, 10 seeds `[1,2,3,4,5,11,21,42,73,101]`, clocks 385=385.

- **F** — fixed flood of every Output→middle edge
- **R** — \(z = W_r[H;0]+b_r\)
- **P** — \(z = W_r[H;P]+b_r\)

Δ = (MSE_F − MSE_arm) / MSE_F. Positive means the arm is better than flood.

`python main.py compare-phase2`  
`experiments/runs/phase2-compare-20260819T091521Z/`

## Online — learned routing vs flood CONFIRMED; P vs R NOT

Same period-4 stream, learners on.

| | F | R | P |
|---|---|---|---|
| mean internal MSE | 0.106 | 0.056 | 0.056 |
| mean external MSE | 0.723 | 0.531 | 0.526 |
| mean signals | 12112 | 11194 | 11183 |
| mean activations | 3171 | 3171 | 3171 |
| Output→middle signals | 1528 | 610 | 599 |
| mean route width | 4 (flood) | 1.60 | 1.57 |

| contrast | mean Δ internal | positive | mean Δ external | signal ratio | fewer-signal pairs |
|---|---|---|---|---|---|
| **P vs F** | **0.480** | **10 / 10** | 0.271 (10/10) | 0.923 | **10 / 10** |
| **R vs F** | **0.477** | **10 / 10** | 0.265 (10/10) | 0.924 | **10 / 10** |
| **P vs R** | 0.007 | 5 / 10 | 0.009 (8/10) | 0.999 | 7 / 10 |

Gating Output's recurrent drive beats flooding it: lower internal error, lower external error, ~8% fewer signals. Module **activation** counts are identical — Input still fans out to every middle, so spheres do not turn off. Allocation here is Output→middle fanout, not module on/off.

Using \(P\) instead of \(H\) does not add a detectable increment on this family.

External output **moved**. In Phase 1, \(W_{\mathrm{pred}}\) is not in \(F(H,X)\), so external MSE was identical across pairs. Routing is in the signal graph, so \(H_t\) and `env.output` change.

Selection is not uniform. Example seed 42: F sends 382 to each middle; R sends 0, 0, 52, 382; P sends 11, 0, 50, 371. Preferences are seed-specific.

There is no random-sparse control, so “learned preference” is not fully separated from “sparser feedback.” The policy lives in \(W_r\) and is seed-stable under transplant (below).

## T2 transfer — routing policy persists CONFIRMED

Train on identity cycle A. Copy \(W_{\mathrm{pred}}\) and \(W_r\) into a brand-new organism (clock 0, empty queue, \(H=0\), learners off). Test on phase-shifted cycle `2,3,0,1`. Clocks 385=385.

| | F | R | P |
|---|---|---|---|
| mean internal MSE | 0.095 | 0.043 | 0.043 |
| mean external MSE | 0.736 | 0.509 | 0.501 |
| mean signals | 12112 | 11099 | 11089 |

| contrast | mean Δ internal | positive | signal ratio |
|---|---|---|---|
| **P vs F** | **0.542** | **10 / 10** | 0.916 (10/10 fewer) |
| **R vs F** | **0.541** | **10 / 10** | 0.916 (10/10 fewer) |
| **P vs R** | 0.010 | 5 / 10 | 0.999 |

T2 is stronger than online against F because the test starts with already-learned \(W_{\mathrm{pred}}\) and \(W_r\). P vs R remains a tie.

## What this locks

1. Learned Output routing vs fixed flood: confirmed on this family. Better prediction, better external output, fewer signals, equal activations.  
2. Prediction-informed scores vs state-only scores: **not** confirmed. \(P\) is available and used in the feature, but it does not win.  
3. The routing map persists in \(W_r\) after a fresh-state transplant.  
4. Phase 2 is the first v2 mechanism that changes external behavior.

The Phase 2 question was “can learned predictions improve allocation of computation?” The supported claim is narrower: **learned routing** improves allocation versus flood. **Prediction-informed** routing is not yet better than state-informed routing.