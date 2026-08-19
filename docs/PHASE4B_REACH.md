# Phase 4B — micro-goal action learning

Phase 4A closed the actuator/consequence loop. Heads \(W_s\) still did
not learn from those consequences. Phase 4B asks whether a local
goal-relative update can produce a reusable reaching skill.

`lr_pred` stays `0.001`. No `lr_r`, no learned routing, no Workbench
encoding change, no GoalManager, no planner, no self-generated goals.

## Question

> Can the organism pursue a local target by acting and learning from
> whether the action moved it closer?

## Environment

`ReachEnv`: position \((x,y)\), target \((t_x,t_y)\), both in \([-1,1]^2\).
Observation encodes those four values as facts. The last `env.output` of
an inner window is the action \((dx,dy)\). The environment applies a
bounded step and returns the new state on `env.state`.

Progress for the **active** target is

\[
s_t = \|e_t\|^2 - \|e_{t+1}\|^2,\quad e = g - x
\]

\(s>0\): closer. \(s<0\): farther. This is not a kernel reward.

## Mechanism

\[
a_{\mathrm{base}} = \mathrm{clamp}(W_a H + b_a),\quad
a = \mathrm{clamp}(a_{\mathrm{base}}+\varepsilon),\quad
\delta a = a - a_{\mathrm{base}}
\]

Cache \(H_t\) and \(\delta a\). After the consequence,

\[
\Delta W_a = \eta s_t\,\delta a\, H_t^\top
\]

and likewise for \(b_a\). Saturated outward noise has \(\delta a=0\) and
is not credited. Only the `env.output` head is updated. Exploration is
restricted to the two action coordinates. Defaults: \(\eta=0\),
\(\sigma=0\) (P0–P4A unchanged). Do not tune \(\eta\) or \(\sigma\).

Diagnostics (experimenter, not a kernel reward): fraction saturated,
mean \(|\varepsilon|\), mean \(|\delta a|\), fraction of actions where
exploration changed nothing.

## Arms

| arm | `lr_goal_actuator` | `actuator_exploration` |
| --- | --- | --- |
| **F** | 0 | 0 |
| **R** | 0 | 0.05 |
| **A** | 0.001 | 0.05 |

The claim is **A>R**, not merely A>F.

## Commands

```bash
python main.py compare-phase4b
python main.py run experiments/v2-006-F.yaml
python main.py run experiments/v2-006-R.yaml
python main.py run experiments/v2-006-A.yaml
```

Transfer implants \(W_a,b_a\) into a fresh organism with learners off,
on unseen `target_seed=99`.

## Results

See `docs/PHASE4B_RESULTS.md`. Direct-state sanity: the corrected rule
**can** reach. Organism F/R/A with \(\delta a\) credit: A>R still **not
confirmed** (~70% last-action saturation). Next question is Output's
representation, not \(\eta\)/\(\sigma\).
