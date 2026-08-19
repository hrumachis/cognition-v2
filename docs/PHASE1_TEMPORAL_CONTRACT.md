# Phase 1 — temporal prediction contract

Phase 0 is frozen. This contract is implemented in `NeuralSphere`
(`_open_prediction`, `_open_prediction_state`). The kernel does not invent
a next-signal target. `v2-002` is the plastic run; `v2-002-frozen` is the
frozen control on the same stream.

The Phase 1 question remains:

> Can the organism's internal dynamics become predictive without a global reward?

That question is meaningless if the thing called “next-signal prediction”
is scored against the current input.

## What is wrong today

On each activation the kernel does:

```text
actual = _pending_actuals.pop(module.id, incoming[0].payload)
sphere.apply_plasticity(actual_next=actual)
```

Nothing ever writes `_pending_actuals`.

The fallback is therefore the **current** incoming payload \(X_t\).

The sphere also computes `W_pred @ H` from the **pre-update** state \(H_{t-1}\).

So the live rule is closer to

\[
H_{t-1} \rightarrow X_t
\]

than to next-signal prediction. Reconstruction of \(X_t\) from \(H_{t-1}\)
is a legitimate local mechanism (and already exists separately). It is not
a prediction of the future.

## Contract

Per module, one open prediction at a time.

### Activation \(t\)

1. Receive projected input \(X_t\).
2. If a stored prediction \(P_{t-1}\) exists, apply the predictive update
   against **this** \(X_t\):

   \[
   e_t = P_{t-1} - X_t
   \]

   Then clear the stored prediction. No fallback to “use \(X_t\) as if it
   were \(X_{t+1}\)”.
3. Update recurrent state to \(H_t\).
4. Form the new prediction from the **post-update** state:

   \[
   P_t = f(H_t) = W_{\mathrm{pred}} H_t
   \]

   Store \((P_t, H_t)\) as the open prediction context. Do not score \(P_t\)
   on this activation.

### Activation \(t+1\)

Repeat. \(P_t\) is scored only when \(X_{t+1}\) actually arrives.

If the module is never activated again, the open prediction is not scored.
That is correct: there was no next signal.

## What “next” means

Next is **the next activation of this module**, not:

- the next environment observation
- the next kernel tick
- `incoming[0]` on the same activation
- a globally aligned time index

Modules activate only when they receive signals. A core that is quiet for
five ticks and then receives \(X\) must score its last stored \(P\) against
that \(X\), not against something invented in between.

The stored context is part of deterministic state. It must be hashed and
checkpointed (open prediction tensor + the \(H\) it was produced from).

## What stays local

No kernel reward scalar.

The kernel may hold the open-prediction slot (or the sphere may). Either
way the kernel must not invent a target. If there is no stored \(P\), skip
the predictive term. Reconstruction, Hebbian covariance and homeostasis
may still run on locally available \(H_t, X_t\).

External prediction MSE (environment `prediction_mismatch`) remains an
**experiment measurement**, not the plasticity target, unless we later
choose to inject it as a fact signal through an external socket.

## Implementation notes

Implemented locally on `NeuralSphere`. `_open_prediction` and
`_open_prediction_state` are checkpointed and hashed via `state_tensors`.
The kernel no longer supplies `incoming[0].payload` as a fake next target.

Unit tests in `tests/test_phase1_plasticity.py` cover: first activation does
not update \(W_{\mathrm{pred}}\); second activation uses \(P_0-X_1\) with
\(P_0=W_{\mathrm{pred}}H_0\); checkpoint between activations matches a
continuous twin.

## What Phase 1 is not

- Not learned routing (Phase 2).
- Not Workbench construction (Phase 4).
- Not a change to Topology A, provenance, sockets, or telemetry.
- Not installing a `Predictor` faculty. \(W_{\mathrm{pred}}\) is a local
  map on a sphere, the same way \(W_h\) is.
