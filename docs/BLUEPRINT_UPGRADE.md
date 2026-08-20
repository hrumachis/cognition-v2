# Blueprint upgrade

`blueprint.md` is the frozen 40-section scientific premise of `cognition-v2`.
`upgrade-blueprint.md` is that same document plus one later distinction:

> actual learnable spherical geometry and a radial/depth hierarchy where
> deep core structure changes slowly, middle layers encode durable
> skills/knowledge, and outer layers adapt rapidly to current context

That upgrade is substrate physics, not a Memory, Strategy, or Goal
faculty. It is **not** represented in the original 40 sections.

## Flags (default off)

| flag | effect |
| ---- | ------ |
| `radial_timescales` | Field-dependent leak and plasticity rates |
| `learnable_geometry` | Coordinates may move on the unit sphere; KNN is recomputed |

Both default **off**. Local-P0 and Local-P1 stay the local-sphere
baseline. Do not treat this as a confirmed Local-P2. Enable one
mechanism at a time. Do not tune `lr_pred` (it stays `0.001` on the
config; field scales multiply a copy).

## Radial timescales

The organism already has fields `CORE`, `MIDDLE`, `OUTER`. When the flag
is on, those fields are different timescales, not different types.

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

`OrganismConfig.leak` and `PlasticityConfig.lr_pred` are unchanged. Spawn
copies are scaled per field.

## Learnable geometry

Default geometry remains construction physics (`fibonacci-v1`, K=8).
When the flag is on:

- coordinates start on that Fibonacci set
- a local Hebbian step moves each point using only its current neighbors
  (co-active neighbors attract; anti-correlated neighbors repel)
- points are re-projected onto the unit sphere
- K nearest neighbors are recomputed
- local weight slots remap onto surviving neighbor identities; a new
  neighbor starts at 0

There is still no trainable \(N\times N\) matrix. Plasticity still cannot
invent a non-neighbor edge. `lr_geom` defaults to `1e-4`. If both flags
are on, `lr_geom` is also scaled by field.

Coordinates are parameters and neighbor indices are state only when the
flag is on, so default hashes and Local-P0 checkpoints stay compatible.

## Checkpoints

`substrate_fingerprint` adds upgrade keys **only when a flag is on**.
A default-off Local-P0 checkpoint still loads. A flag-on checkpoint is
`SubstrateMismatch` on a default runtime.

## What this is not

No GoalManager, Planner, StrategyCore, or Memory type. No Workbench
change. No forced CREATE. No rerun of dense P1–P4B.
