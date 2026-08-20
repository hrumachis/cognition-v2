What I would fix before the next experiment
The biggest engineering issue is hidden O(N
2
) geometry computation. The architecture correctly avoids a trainable N×N recurrent matrix, but nearest_neighbors() currently computes coords @ coords.T, which allocates an N×N similarity matrix every time geometry changes. Your test only verifies that no persistent/trainable tensor has shape N×N; it does not detect this temporary dense computation. For N=1000 it is survivable, but if geometry is recomputed after every activation it can become the dominant cost and contaminate future efficiency comparisons. Either explicitly accept this as exact_knn_v1, recompute topology only periodically, or eventually replace it with a genuinely local/spatial neighbor-search mechanism.
The current "learnable geometry" is not yet the full geometry idea. Every point is projected back onto the unit sphere; only its angular/surface position changes. Likewise, CORE/MIDDLE/OUTER are discrete module fields with different learning/leak rates. So this version implements a very sensible minimal hypothesis—surface reorganization plus three timescale bands—but it does not yet implement learnable radial depth, concentric sublayers, or inner clusters inside a sphere. That is fine for the next experiment; I actually prefer testing the minimal version first. Just do not confuse it with the eventual richer geometry.

I would change how hebb_decay is scaled. resolved_plasticity_for() multiplies both lr_hebb and hebb_decay by the field multiplier. But the actual update is roughly

ΔW=η
hebb
	​

(H
post
	​

H
pre
	​

−λ
decay
	​

W).

Therefore scaling both by s makes the decay contribution scale approximately as s
2
, not s. With outer scale 4, the decay component can become effectively 16× the middle-field decay contribution. I would keep hebb_decay unchanged and scale lr_hebb, or introduce an independently named hebb_decay_scale if you intentionally want decay timescales to vary.

Clean up scientific provenance. Root upgrade-blueprint.md currently ends by saying radial hierarchy and learnable geometry are “not yet represented,” even though the newest commit implements exactly those features. Meanwhile docs/BLUEPRINT_UPGRADE.md correctly describes the implemented version. I would make blueprint.md the immutable founding thesis, keep docs/BLUEPRINT_UPGRADE.md as the authoritative current upgrade specification, and either delete upgrade-blueprint.md or turn it into a short pointer. Otherwise six months from now it will be unclear which document defined an experiment.
The frozen baseline is dynamically preserved, but its full-state hash continuity is not quite preserved. substrate_fingerprint() deliberately omits radial/geometry keys while their flags are off, which is excellent for old checkpoint compatibility. But complete_state_hash() always includes the new radial and geometry configuration dictionaries. Thus an otherwise identical old Local-P0 state and new default-off Local-P0 state will not necessarily produce the same complete state hash. I would either version the complete-state hash or omit inactive upgrade configuration there as well.
Add integration tests around the boundaries you just introduced. The current upgrade unit tests are good. What is missing is long-run deterministic geometry evolution, anti-correlated-neighbor repulsion, geometry neighbor-turnover measurement, protocol parsing of custom radial constants, Workbench clone/resize with radial+geometry enabled, and a regression proving default-off Local-P1 behavior remains unchanged. GitHub currently shows no status checks attached to the latest commit, so I would also put the test suite into CI rather than relying only on local execution.
Scientific verdict

I would not redesign the project again. The fundamental architecture is coherent:

immutable physics+local adaptive modules+persistent state+dynamic routing+eventual self-construction

is still a strong research program. The decision not to create Memory, Logic, GoalManager, Strategy, etc. remains one of the best properties of the design.

The radial hierarchy is also compatible with that philosophy provided we describe it correctly. You are not saying “CORE = identity” and “MIDDLE = knowledge” in the implementation. You are imposing only a timescale prior:

τ
core
	​

>τ
middle
	​

>τ
outer
	​

,

and asking whether long-lived information naturally settles deeper while short-lived contextual information stays toward the outside. That is scientifically testable rather than semantically hard-coded.

The geometry mechanism is similarly interesting:

U
i
	​

(t)→U
i
	​

(t+1)→N
i
	​

(t+1)→different future local computation.

That is qualitatively more interesting than simply changing weights because experience can modify who is locally able to interact with whom.

But the empirical status is still early:

local prediction learning: YES
	​


while

better external behavior from that learning: NOT YET
	​


and certainly not yet:

emergent memory→transfer→self-construction→cumulative intelligence.

So I would freeze feature development now. Fix the six issues above, especially the KNN cost, hebb_decay, documentation, and regression tests. Then run a paired-seed experiment with baseline vs radial-only vs geometry-only. Do not run both new mechanisms together until each individually shows what it does. If radial-only produces measurably different retention horizons across fields without damaging prediction, and geometry-only produces useful stable topology changes rather than random neighbor churn, then we will have a scientifically justified next layer rather than merely a more complicated architecture.

Overall: yes, keep the project. The direction is good. The latest commit is mostly good. Do not add another big feature yet. Make this upgrade experimentally clean and prove what each part does.