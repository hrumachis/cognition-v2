# Local sphere substrate

`substrate_revision = local-sphere-v1`. Geometry version `fibonacci-v1`.
Default \(K=8\) neighbors.

Dense-sphere results through `7b41e648` stay on record. This revision
does **not** rerun P1–P4B.

## Physics

Each sphere places \(N\) points on a unit sphere (deterministic Fibonacci
set). Point \(i\) has a self-weight and \(K\) nearest neighbors, never
including itself. Coordinates stay construction physics unless
`learnable_geometry` is on (`docs/BLUEPRINT_UPGRADE.md`). That flag
defaults off. Learned geometry is surface motion plus periodic
`exact_knn_v1` (temporary \(N\times N\) similarity, default every 8
geometry steps). It is not radial depth.

\[
H_i(t+1) = f\bigl(H_i(t),\; H_{\mathcal N(i)}(t),\; x_i(t)\bigr)
\]

No distant point appears in that equation. Inter-sphere harmonic mapping
is unchanged (linear-sized Topology A).

Recurrent weights: \(w_{h,\mathrm{self}}[N]\), \(W_{h,\mathrm{local}}[N,K]\).
Incoming \(x\) is pointwise: \(w_x[N]\). Prediction is local:
\(w_{\mathrm{pred,self}}[N]\), \(W_{\mathrm{pred,local}}[N,K]\). External
actuators are pointwise: \(Y = \mathrm{clamp}(g\odot H + b)\).

Plasticity may modify an existing local edge. It may not invent a
non-neighbor edge. Retention credit uses `scatter_add` over local
prediction edges, not \(W_{\mathrm{pred}}^\top\).

Incoming recurrent absolute weight per destination is bounded by
`spectral_radius` (local gain bound, not a dense spectral radius). The
bound is re-applied after Hebbian or homeostatic updates.

Checkpoints store `substrate_revision`, `sphere_geometry`,
`sphere_neighbors`, and `substrate_config_hash`. A K or geometry
mismatch is `SubstrateMismatch`.

Upgrade flags (`radial_timescales`, `learnable_geometry`) default off and
are omitted from the fingerprint until enabled, so Local-P0 checkpoints
remain loadable. Enabling either is a substrate mismatch against a
default runtime.

## Local-P0 — FROZEN

```text
determinism
numerical stability
one-hop locality
multi-hop propagation
harmonic inter-sphere transport (unchanged)
checkpoint equivalence
parameter count (no N×N trainable tensors)
substrate revision / K / geometry mismatch refused
recurrent gain bound after plasticity
```

`python -m pytest tests/test_local_sphere.py tests/test_phase0_determinism.py tests/test_phase0_persistence.py`

Learning experiments restart from local prediction. Do not treat
dense-sphere Phase-1 Δ as a local-sphere result.
