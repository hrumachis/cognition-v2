# Blueprint upgrade

`blueprint.md` is the frozen 40-section scientific premise of `cognition-v2`.
This file is the authoritative specification of the implemented upgrade.

The upgrade is substrate physics, not a Memory, Strategy, or Goal faculty.
It is not represented in the original 40 sections.

## What this version is

A minimal, testable hypothesis:

1. **Surface reorganization.** Point coordinates may move on the unit
   sphere. Angular/surface position changes. Every point is re-projected
   onto the sphere. This is **not** learnable radial depth, concentric
   sublayers, or inner clusters inside a sphere.
2. **Three timescale bands.** `CORE`, `MIDDLE`, and `OUTER` are discrete
   module fields with different leak and learning rates. The prior is
   only \(\tau_{\mathrm{core}}>\tau_{\mathrm{middle}}>\tau_{\mathrm{outer}}\).
   The implementation does not label CORE as identity or MIDDLE as
   knowledge.

## Flags (default off)

| flag | effect |
| ---- | ------ |
| `radial_timescales` | Field-dependent leak and plasticity *learning* rates |
| `learnable_geometry` | Surface coordinates may move; KNN is rebuilt on a schedule |

Both default **off**. Local-P0 and Local-P1 stay the local-sphere
baseline. Enable **one** mechanism at a time. Do not tune `lr_pred`
(it stays `0.001` on the config; field scales multiply a copy).

Do not run both flags together until each arm has been measured alone.

## Radial timescales

When the flag is on:

- CORE: smaller leak (state persists), slower weight change
- MIDDLE: configured leak and `lr_pred` (durable)
- OUTER: larger leak (current context), faster weight change
- PROGRAM uses MIDDLE scales

Scales (frozen for this upgrade, not a search):

```text
core_leak_scale   = 0.25
middle_leak_scale = 1.0
outer_leak_scale  = 2.0
core_lr_scale     = 0.1
middle_lr_scale   = 1.0
outer_lr_scale    = 4.0
```

`hebb_decay` is **not** field-scaled. The Hebbian update is
\(\Delta W=\eta(H_{\mathrm{post}}H_{\mathrm{pre}}-\lambda W)\). Scaling
both \(\eta\) and \(\lambda\) by \(s\) would make the decay term \(\sim s^2\).

## Learnable geometry (surface only)

Default geometry remains construction physics (`fibonacci-v1`, K=8).
When the flag is on:

- coordinates start on that Fibonacci set
- a local Hebbian step moves each point using only its current neighbors
  (co-active neighbors attract; anti-correlated neighbors repel)
- points are re-projected onto the unit sphere
- K nearest neighbors are recomputed by **`exact_knn_v1`**
- local weight slots remap onto surviving neighbor identities; a new
  neighbor starts at 0

`exact_knn_v1` builds a **temporary** \(N\times N\) cosine matrix. That
allocation is not a trainable tensor. Topology is rebuilt every
`knn_recompute_every` geometry steps (default 8), not after every
activation. Coordinate motion still happens every geometry step.

There is still no trainable \(N\times N\) matrix. Plasticity still cannot
invent a non-neighbor edge. `lr_geom` defaults to `1e-4`. If both flags
were on, `lr_geom` would also be scaled by field — do not enable both
until the exclusive arms are measured.

Coordinates are parameters and neighbor indices are state only when the
flag is on.

## Checkpoints and hashes

`substrate_fingerprint` and `complete_state_hash` add upgrade keys
**only when a flag is on**. Default-off Local-P0 checkpoints and
default-off complete-state hashes stay compatible. A flag-on checkpoint
is `SubstrateMismatch` on a default runtime. Changing unused radial or
geometry constants while the flag is off does not change the state hash.

## Experiment

Paired seeds, one mechanism at a time, same `lr_pred=0.001` prediction
protocol as Local-P1:

| arm | flags |
| --- | ----- |
| **B** | both off (Local-P1 P baseline) |
| **R** | `radial_timescales` only |
| **G** | `learnable_geometry` only |

`python main.py compare-upgrade`

Questions: does a heterogeneous timescale prior produce better useful
computation without CORE saturation? Does surface geometry reorganize
(per-rebuild churn, spread/collapse) rather than sit still? Different
\(\tau\) by field is imposed, not a discovery. Do not interpret an R
advantage while CORE `saturation_frac` is unreported.

## What this is not

No GoalManager, Planner, StrategyCore, or Memory type. No Workbench
change. No forced CREATE. No rerun of dense P1–P4B. No Local-P2 freeze
until an exclusive-arm confirmation exists.
