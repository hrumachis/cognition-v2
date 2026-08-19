# Phase 4B results

`lr_pred` stayed at `0.001`. No `lr_r`, no learned routing, no
Workbench encoding change, no GoalManager. \(\eta\) and \(\sigma\) were
not tuned.

## Ledger

| item | status |
| --- | --- |
| Phase 4B implementation | GOOD |
| action/consequence loop | CONFIRMED |
| \(W_{\mathrm{act}}\) actually adapts | CONFIRMED |
| local rule on direct `[pos, target]` | CONFIRMED |
| organism A > R | NOT CONFIRMED |
| micro-goal learning overall | NOT YET DECIDED |
| remaining organism blocker | Output representation; ~70% actuator saturation |

## Developmental-1 — raw \(\varepsilon\) credit — FROZEN

`experiments/runs/phase4b-compare-20260819T134120Z/`

10 seeds. Mean distance F/R/A = 1.320 / 1.318 / 1.319. Δ A vs R
\(+3.5\times10^{-5}\) (5/10). Zero online reaches.

The learner credited raw \(\varepsilon\) even when `clamp` discarded it.
That is a valid negative for **that** credit rule.

## Credit correction

\(\delta a = \mathrm{clamp}(a_{\mathrm{base}}+\varepsilon)-\mathrm{clamp}(a_{\mathrm{base}})\).
Saturated outward noise is not credited.

### Direct-state sanity (not the organism)

`tests/test_phase4b_reach.py::test_direct_state_actuator_learns_to_reach`

H is exactly `[pos_x, pos_y, target_x, target_y]`. Silent unsaturated
`W_a=0`. Same \(\eta=0.001\), \(\sigma=0.05\). Adaptive closes distance
and/or reaches; random exploration does not. Saturation fraction is low.
The local rule can learn reaching when the facts are on the actuator.

### Developmental-2 — organism F/R/A with \(\delta a\) credit

`python main.py compare-phase4b`  
`experiments/runs/phase4b-compare-20260819T140609Z/`

10 seeds `[1,2,3,4,5,11,21,42,73,101]`.

| | F | R | A |
|---|---|---|---|
| mean distance | 1.320 | 1.318 | 1.319 |
| Δ dist A vs R | | | **+3.5e-5** (6/10) |
| targets reached | 0 | 0 | 0 |
| sat. fraction | — | 0.736 | 0.660 |
| mean \(\|\varepsilon\|\) | — | 0.040 | 0.040 |
| mean \(\|\delta a\|\) | — | 0.030 | 0.030 |
| zero-change fraction | — | 0.029 | 0.020 |

Transfer (`target_seed=99`, learners off): A vs R still tied; 0.1 mean
reaches on every arm.

F has no explore traces (\(\sigma=0\)). R/A keep ~70% of last actions
on the clamp rails, but \(\delta a\) is usually nonzero (inward noise).
Fixing false credit did not produce A>R.

## What this locks

1. The 4B loop is live. \(W_a\) updates. Defaults stay 0.
2. Raw-\(\varepsilon\) credit was a real bug. It is fixed. Dev-1 stays
   on record.
3. **The corrected rule works when H carries position and target.**
4. **cognition-v2 Output does not.** A>R remains not confirmed. Do not
   tune \(\eta\) or \(\sigma\). The next question is representation /
   credit assignment through the graph, not learning-rate search.
