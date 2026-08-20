# Architecture

`cognition-v2` is a minimal computational organism. The kernel is physics, not intelligence. Faculties such as logic, memory types, strategy, world models, personality, or goals are not built in. They are hypotheses about what might be observed later.

An organism at time \(t\) is

\[
O_t = (M_t, E_t, Q_t, X_t)
\]

modules, connections, the pending signal queue, and external socket state.

A module is

\[
M_i = (N_i, H_i, \Theta_i, P_i, F_i, U_i)
\]

If \(H_i\) or \(\Theta_i\) preserves information that changes future computation, that module functions as memory. There is no `ShortTermMemory` type.

## Layout

```
kernel/         immutable physics
substrate/      spheres, connections, plasticity, program VM
organism/       seed topology, organism handle, telemetry view
environments/   fact-producing interaction loops
experiments/    YAML protocols and run artifacts
storage/        traces and checkpoints
tests/          Phase 0/1/2 mechanical checks
```

There is no `logic/`, `memory/`, `strategy/`, or `world_model/` package.

## Kernel

The kernel owns:

- deterministic microtick scheduler
- signal transport
- timestamps and causal activation ids
- authentic provenance (source/time/cause are stamped, not supplied)
- module identity (monotonic, never reused)
- external socket permissions
- module isolation (payloads are cloned at emission and at delivery)
- resource accounting (facts, not a reward)
- persistence / checkpoints
- protected-module enforcement
- numerical safety
- Module Workbench execution

It does not contain `reason`, `plan`, `remember`, `abstract`, `decide_strategy`, `world_model`, `goal`, or `emotion`.

## Signals

A signal is `{id, source_module, source_socket, destination_module, destination_socket, payload, timestamp, causal_activation_id}`.

The emitting module owns payload, destination, whether to emit, and delay (≥ 1 tick). The kernel owns id, source, timestamp, and cause. Cause is the kernel `Activation` that produced the emission (`activation_id` plus the full list of incoming signal ids), not a parent the module may name.

Computation is not strictly feed-forward: a module may emit 0..n signals after an activation.

## Sockets

Internal sockets carry module↔module traffic. External sockets are directional:

- subscribe only: `env.input`, `env.state`, `kernel.telemetry`, `kernel.resources`, `kernel.timing`, `kernel.workbench.result`
- emit only: `env.output`, `kernel.workbench`

A sphere may propose `emit → env.output`; the socket layer decides whether that write capability exists. Kernel delivery to an explicit destination still requires a subscription.

`kernel.workbench.result` carries Workbench occurrence facts to the requester on the next tick. `env.state` may carry optional environmental facts (for parity, the actual target after an answer). Neither is a reward.

## Neural spheres

A sphere places \(N\) points on a unit sphere (`fibonacci-v1`). Each point has a self-weight and \(K=8\) nearest neighbors. Next state depends only on self, those neighbors, and that point's own incoming \(x\). Dense \(N\times N\) \(W_h,W_x,W_{pred}\) ended at commit `7b41e648` (`docs/DENSE_SPHERE.md`). Current revision is `local-sphere-v1` (`docs/LOCAL_SPHERE.md`). \(r_i=1-\lambda\) still recovers the scalar leak mix. Phase 3 may adapt \(r\) from local prediction error; that is not a Memory type.

Two optional upgrade flags default **off** (`docs/BLUEPRINT_UPGRADE.md`). `radial_timescales` makes CORE leak/learn slowly, MIDDLE use the configured rates, and OUTER adapt faster (`hebb_decay` is not field-scaled). `learnable_geometry` moves *surface* coordinates on the unit sphere and rebuilds KNN with `exact_knn_v1` every `knn_recompute_every` steps (temporary \(N\times N\) similarity, not a trainable matrix). This is not learnable radial depth. Neither flag is a faculty. Local-P0/P1 keep the flags off. Enable one at a time. Compare reports measure `saturation_frac` (\(|H_i|\ge 0.99\)), impulse decay, and per-rebuild geometry churn; they do not tune leak.

External emit sockets are pointwise: \(Y=\mathrm{clamp}(g\odot H+b)\), identity-initialized. Far-side information must propagate through the sphere. Internal destinations still emit \(H\). Phase 4B may add exploration on `env.output` only. Credit is \(\delta a=\mathrm{clamp}(a_{\mathrm{base}}+\varepsilon)-\mathrm{clamp}(a_{\mathrm{base}})\). Defaults are off. There is no GoalManager.

Output, when learned routing is on, also has \(W_r, b_r\): one score per outgoing internal edge from \([H;P]\), not from \(H[:k]\). Phase 0/1 keep fixed flood. Only Output routes in Phase 2.

## Topology A (harmonic)

For connected sizes \(N_A, N_B\),

\[
r = \max(N_A, N_B) / \min(N_A, N_B) \in \{1,\ldots,10\}
\]

must be an integer. Direction, per-line signed weights \(w_i \in [-1,1]\), and fan ratio are stored separately. There is one weight per physical harmonic line (`max(N_A, N_B)` lines). \(A \to B\) and \(B \to A\) are independent edges. Phase 0 keeps those line weights frozen.

## Initial organism

- Protected cores `Core-0..2` (100, or smaller in tests). Learnable weights; immutable topology and protection. No direct new attachments.
- Bootstrap middles `Middle-0..3` (200, 200, 500, 500). 200↔500 is not Topology A, so those pairs meet only through cores.
- Outer `Input`, `Output`, `Meta-0`. Output is a bootstrap router, not a permanent executive. Meta-0 listens to telemetry; it is not a `Self`.

## Workbench

Immutable. The organism may submit a small binary program (`CREATE CONNECT DISCONNECT CLONE RESIZE COMPOSE RETIRE FREEZE UNFREEZE INSPECT`). Each op is permission-checked and phase-flagged. Neural payloads are affine-mapped to bytes; malformed blobs stop at the first undecodable boundary. Duplicate `(source, dest, sockets)` edges are refused. Program modules checkpoint `pc`, call stack, and delay. `COMPOSE` installs an emitting pipeline wrapper. Socket submissions return a `kernel.workbench.result` fact on the next tick. See `docs/WORKBENCH.md`. Program modules execute a second, computational ISA (`READ WRITE ADD … EMIT CALL RETURN`). There is no instruction transducer yet.

## Plasticity

Local, multi-signal, optional. Prediction, per-point retention, reconstruction, Hebbian covariance, and homeostasis. No kernel utility scalar. Phase 3 enables retention on top of prediction only. Field-dependent rate copies exist only when `radial_timescales` is on; `lr_pred` on the config is not retuned.

## Runtime

Event-driven on deterministic logical microticks. Pending signals are ordered by `(timestamp, id)`. New emissions are stamped at `current_tick + delay`. GPU is optional; CPU is the default. A host live monitor (`docs/LIVE_MONITOR.md`) may print status; the organism does not see it.
