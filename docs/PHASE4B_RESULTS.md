# Phase 4B results

`lr_pred` stayed at `0.001`. No `lr_r`, no learned routing, no
Workbench encoding change, no GoalManager.

Matched arms, 10 seeds `[1,2,3,4,5,11,21,42,73,101]`.

- **F** — frozen actuator
- **R** — exploration only (\(\sigma=0.05\))
- **A** — adaptive actuator (\(\eta=0.001\), \(\sigma=0.05\))

`python main.py compare-phase4b`  
`experiments/runs/phase4b-compare-20260819T134120Z/`

The claim is **A>R** (mean distance lower, or more targets reached).

## Online

| | F | R | A |
|---|---|---|---|
| mean distance | 1.320 | 1.318 | 1.319 |
| Δ dist A vs R | | | **+3.5e-5** (5/10) |
| targets reached | 0 | 0 | 0 |
| mean progress \(s\) (A) | | | **−0.010** |

No arm reached a target. A and R are indistinguishable. Several seeds
have identical F/R/A finals: `env.output` is \(Y=\mathrm{clamp}(H+\sigma\varepsilon,[-1,1])\)
on the first two coordinates, so a saturated \(H_{0,1}\) is not moved by
\(\sigma=0.05\).

## Transfer (unseen `target_seed=99`, actuator frozen)

| | F | R | A |
|---|---|---|---|
| mean distance | 1.688 | 1.688 | 1.688 |
| Δ dist A vs R | | | **+1.3e-4** (5/10) |
| mean targets reached | 0.1 | 0.1 | 0.1 |

The 0.1 is one seed in ten, on every arm equally. Implanted \(W_a\) did
not produce a reusable reach skill.

## What this locks

1. The 4B loop is live: last `env.output` is the action, `ReachEnv`
   returns progress \(s\), only the `env.output` head updates, defaults
   stay 0.
2. **This one-step goal-relative rule, on identity Output heads, did not
   learn to pursue a 2D target.** A>R is **not confirmed**.
3. Do not tune \(\eta\) or \(\sigma\). Do not add a GoalManager or a
   dedicated motor faculty.

Phase 3 remains a valid negative. Phase 4 self-construction remains
**not tested**. Phase 4B is a valid negative on this actuator rule.
