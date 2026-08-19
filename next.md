Two things I would fix before freezing Local-P0
1. Checkpoint must validate K/geometry, not only substrate revision

Currently a checkpoint stores/checks:

substrate_revision = local-sphere-v1

but OrganismState does not store sphere_neighbors or sphere_geometry.

So theoretically:

checkpoint: K=8
runtime:    K=4
revision:   local-sphere-v1

passes the revision check.

Then checkpoint tensors like:

W_h_local[N,8]

could be loaded into a sphere whose neighbor table is:

neighbors[N,4]

That is invalid future-causal state.

Fix by checkpointing and validating at least:

substrate_revision
sphere_geometry
sphere_neighbors

Better yet, save a substrate_config_hash.

Add test:

save K=8
restore into K=4
→ SubstrateMismatch
2. The recurrent gain bound is only enforced at initialization

Initialization correctly normalizes:

∣w
self
	​

∣+
k
∑
	​

∣w
k
	​

∣≤0.9

per point.

But Hebbian and homeostatic plasticity can later modify w_h_self / W_h_local without reapplying that bound.

If this is supposed to be substrate physics, make a helper like:

normalize_local_recurrence()

and run it after any recurrent-weight plasticity.

Test aggressively updating Hebbian weights and require:

abs(w_h_self[i]) + abs(W_h_local[i]).sum() <= spectral_radius

for every point.

After those two fixes, I would run:

python -m pytest tests/test_local_sphere.py tests/test_phase0_determinism.py tests/test_phase0_persistence.py

and preferably the entire Phase-0 suite once.

Then:

Local-P0 can be frozen
	​


After that we restart scientifically from local prediction, not from Phase 4B. The old P1–P4B results remain valid for the dense lineage, but this is effectively a new neural substrate and needs its own learning baseline.

So my verdict right now:

Local geometry          GOOD
Local recurrence        GOOD
Pointwise input         GOOD
Local prediction        GOOD
Local plasticity        GOOD
Pointwise actuators     GOOD
Propagation tests       GOOD


checkpoint K/geometry   FIX
gain bound under learn  FIX


Local-P0 freeze         ALMOST READY

No GitHub CI status is attached to this commit.