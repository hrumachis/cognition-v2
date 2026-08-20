# Hard invariants

The organism can never modify:

- the kernel executable
- the Workbench implementation
- the permission system
- the resource meter
- the source-provenance mechanism
- protected-seed existence
- external-socket enforcement

The organism can modify:

- weights
- transient states
- routing (when that phase flag is on)
- self-created topology
- self-created modules
- self-created programs
- later: plasticity programs

Duplicate `(source, dest, source_socket, dest_socket)` edges are refused.
Malformed Workbench blobs must not raise into the scheduler.
`CREATE`/`RESIZE` may not allocate above `max_module_points`.

Sphere recurrence, input coupling, prediction, and external actuators are local or pointwise. A trainable sphere tensor may not be dense \(N\times N\). After one activation, a point at graph distance \(\ge 2\) cannot change from an impulse at \(A\). Plasticity may modify a neighbor edge; it may not invent a non-neighbor edge. Per-point recurrent gain \(\lvert w_{\mathrm{self}}\rvert+\sum_k\lvert w_k\rvert\le\) `spectral_radius` is substrate physics and is re-applied after recurrent-weight plasticity. Checkpoints carry `substrate_revision`, `sphere_geometry`, `sphere_neighbors`, and `substrate_config_hash`; a mismatch is refused. Dense-sphere-v1 and local-sphere-v1 are incompatible. `radial_timescales` and `learnable_geometry` default off; when geometry learns, coordinates stay on the unit sphere and KNN remains \(K\)-local. Upgrade keys enter the substrate fingerprint only when a flag is on.

## Protected seed

Protected seed spheres:

- cannot be deleted
- cannot be resized
- cannot gain arbitrary direct connections
- cannot have frozen gateway edges disconnected

Their internal weights remain learnable. Their topology and protected interfaces cannot be replaced.

Self-created modules cannot attach directly to protected cores. Interaction goes through the predefined gateways installed at seed construction (`initial=True`).

## Provenance

`EmissionRequest` has no `source_module`, `id`, `timestamp`, or causal field. The kernel stamps those from the activating module, the scheduler clock, and the kernel-owned `Activation` that collected every incoming signal id. Modules cannot forge source, time, or cause.

## Deterministic telemetry

Only logical facts may enter the organism through `kernel.telemetry` / `kernel.resources`:

tick, signal count, queue depth, module count, parameter count, connection count, structural ops, logical latency, dropped signals.

Wall-clock CPU, wall latency, OS memory and machine load are external diagnostics. They are written into experiment reports and never injected as signals. The `--live` monitor is the same kind of host view: it must not inject, consume RNG, write traces, or change `complete_state_hash`. Experiment resume (`docs/RESUME.md`) is host-side: it must restore traces and environment so a checkpointed run matches continuous execution, and it must refuse if `source_hash` / protocol / substrate hashes disagree.

`complete_state_hash` covers every deterministic field that can change future evolution: tensors, queue, connector weights, undrained external outputs \(X_t\), resource counters including logical latency ticks, socket subscribe/emit sets, module protection/origin/frozen bits, connection topology flags, registry id counters, feature flags, construction config, sphere neighbor count, geometry version, and substrate revision. Inactive upgrade flags and unused radial/geometry constants are omitted so default-off Local-P0 hashes stay continuous. When a flag is on, its constants are hashed. When `learnable_geometry` is on, sphere coordinates, neighbor indices, and the geometry-step counter are hashed. It does not cover CPU seconds or OS memory. Equal hashes imply equal future evolution under equal future inputs.

Undrained `env.output` payloads (`kernel._last_outputs`) are part of external-interface state. They are checkpointed and hashed. A restored organism must still owe the environment the same outputs.

Open next-activation predictions (`_open_prediction`, `_open_prediction_state`) live on the sphere, not in the kernel. They are checkpointed and hashed. The kernel must not invent a prediction target from the current incoming payload.

Per-point retention \(r\) is a sphere parameter, checkpointed and hashed. Open retention credit (`_open_hprev`, `_open_hhat`) is checkpointed when present.

Routing config (`mode`, `lr_route`, `threshold`) is part of construction state. Sparse-control width schedules and their cursor (`_sparse_widths`, `_sparse_index`, `_sparse_choice_seq`) are checkpointed and hashed when present. On a router, \(W_r\), \(b_r\), the last routing decision (`_route_feat`, `_route_logits`, `_route_chosen`), and the local EMA baseline are checkpointed and hashed. Scores are \(W_r[H;P]+b_r\), never `H[:n_edges]`.

Per-socket actuator heads \(W_s, b_s\) (identity at grant) are sphere parameters, checkpointed and hashed. Internal emissions remain \(H\).

Logical latency ticks (`last_input_tick`, `last_output_tick`) are part of checkpoint state. A restored organism must emit the same telemetry as a continuous twin.

Experiment manifests freeze `source_hash` and `protocol_hash` at run start, before the organism is constructed.

## Isolation

Modules never receive another module object. Incoming payloads are detached-and-cloned at emission and again at delivery. A receiver that mutates its payload cannot corrupt the sender or the queue.

## No global reward currency

The kernel has no `utility`, `reward`, or `goal` accumulator. Environments and modules emit fact channels (`prediction_mismatch`, `task_outcome`, queue depth, `kernel.workbench.result`, `env.state`, …). Local plasticity may use locally available signals. Nothing in the kernel maximises a scalar. Wall-clock CPU seconds are a host diagnostic, not a fact the organism observes.

`WorkbenchResult` and `kernel.workbench.result` report what occurred (decode, opcode, execution_ok, failure stage, ids, graph deltas). They do not carry reward, utility, good, or bad. Construction `env.state` payload is the parity target, not hit.

Reach progress \(s=\|e_t\|^2-\|e_{t+1}\|^2\) is a fact about the active target. It updates only the `env.output` actuator head, using post-clamp \(\delta a\), not raw exploration noise. The kernel still has no utility accumulator. `lr_goal_actuator` and `actuator_exploration` default to 0.

## Phase flags

Structural Workbench operations other than `INSPECT` are implemented but rejected with `FeatureDisabled` until the corresponding flag is enabled. This is deliberate: Phase 0 must not silently self-construct.

## Numerical safety

Non-finite or oversized payloads are dropped. Delay must be ≥ 1 so a tick cannot re-enter itself. Queue depth, module count, and emissions per activation are bounded. Sphere state is clamped to \([-1, 1]\).

## Workbench

There is no module whose weights *are* the Workbench. Submitting a program is a capability on an external socket. The implementation lives in `kernel/workbench.py` and is not addressable as an organism module. Socket submissions receive a `kernel.workbench.result` fact on the next tick. There is no instruction transducer and no kernel-forced CREATE opcode.
