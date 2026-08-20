# next.md

The six engineering items from the prior review are done (`4e99ff6`).
This file is no longer that review.

**This patch:** measurement only. Architecture stays frozen.

- `saturation_frac` per CORE/MIDDLE/OUTER (`|H_i| ≥ 0.99`)
- impulse-decay probe after a run (plasticity/geometry frozen during the probe)
- per-rebuild geometry churn \(T_t\), cumulative \(T_{0,t}\), concentration, displacement, neighbor cosine
- B / R / G stay exclusive
- leak and `lr_pred` are not tuned

**Scientific questions** (see `docs/UPGRADE_COMPARE.md`):

- Does a heterogeneous timescale prior produce better useful computation *without* CORE saturation?
- Does information later segregate by temporal scale? (not claimed yet)
- Does surface geometry reorganize, churn, collapse, or simply not move?

Different \(\tau\) by field is imposed by construction, not a discovery.

**Not done in this patch:** the full 10-seed × 20k `compare-upgrade` run.
Do not freeze Local-P2. Do not combine flags.
