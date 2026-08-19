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

Wall-clock CPU, wall latency, OS memory and machine load are external diagnostics. They are written into experiment reports and never injected as signals.

## Isolation

Modules never receive another module object. Incoming payloads are detached-and-cloned at emission and again at delivery. A receiver that mutates its payload cannot corrupt the sender or the queue.

## No global reward currency

The kernel has no `utility`, `reward`, or `goal` accumulator. Environments and modules emit fact channels (`prediction_mismatch`, `task_outcome`, queue depth, …). Local plasticity may use locally available signals. Nothing in the kernel maximises a scalar. Wall-clock CPU seconds are a host diagnostic, not a fact the organism observes.

## Phase flags

Structural Workbench operations other than `INSPECT` are implemented but rejected with `FeatureDisabled` until the corresponding flag is enabled. This is deliberate: Phase 0 must not silently self-construct.

## Numerical safety

Non-finite or oversized payloads are dropped. Delay must be ≥ 1 so a tick cannot re-enter itself. Queue depth, module count, and emissions per activation are bounded. Sphere state is clamped to \([-1, 1]\).

## Workbench

There is no module whose weights *are* the Workbench. Submitting a program is a capability on an external socket. The implementation lives in `kernel/workbench.py` and is not addressable as an organism module.
