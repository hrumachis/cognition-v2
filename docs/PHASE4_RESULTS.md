# Phase 4 results

`lr_pred` stayed at `0.001`. No `lr_r`, no learned routing, no
compose/resize.

## Ledger

| item | status |
| --- | --- |
| P0 substrate | CONFIRMED |
| P1 predictive learning | CONFIRMED |
| P2 sparse communication | CONFIRMED |
| P2 learned destination choice | NOT CONFIRMED |
| P3 adaptive retention | VALID NEGATIVE |
| Workbench substrate | COMPLETE |
| P4 developmental-1 action channel reached | YES |
| P4 developmental-1 valid programs | NO |
| P4 developmental-1 graph edits | 0 |
| P4 self-construction claim | NOT TESTED YET |
| P4B micro-goal reaching | rule CONFIRMED on direct state; organism A>R NOT CONFIRMED |

Do not record “self-construction failed.” No structural action was
executed, so graph editing was not tested.

## Developmental-1 (W vs F)

Matched arms, 10 seeds `[1,2,3,4,5,11,21,42,73,101]`.

- **F** — topology frozen
- **W** — `CREATE CONNECT CLONE RETIRE` on; Output submits neural-quantized
  blobs to `kernel.workbench`

`python main.py compare-phase4`  
`experiments/runs/phase4-compare-20260819T115627Z/`

| | F | W |
|---|---|---|
| mean parity accuracy | 0.488 | 0.488 |
| Δ accuracy | | **0** (0/10) |
| mean internal MSE | 0.12217 | 0.12217 |
| modules | 10 | 10 |
| successful Workbench ops | 0 | **0** |
| failed DECODE | 0 | **~380 / seed** |

The graph never changed. Task performance is identical. W submits a
blob on almost every Output activation; every blob fails DECODE
(`empty or malformed program`). Affine-mapped \(H\in[-1,1]\) almost
never begins with a valid opcode.

A ~1e-5 internal MSE difference is telemetry/signal-count into Meta-0
from the extra Workbench-bound signals, not a task effect.

That run also discarded `WorkbenchResult` and ignored `EnvEvent`s from
`simulate()`. Even a lucky CREATE would have been invisible to the
organism. Having an actuator is not the same as having an
action-learning loop.

## Phase 4A — actuator / consequence loop

Implemented. Not a new comparison experiment.

1. `kernel.workbench.result` is subscribe-only. A Workbench submission
   enqueues an 8-d fact vector to the requester on the next logical
   tick: decode_valid, recognized_opcode/32, execution_ok,
   failure_stage/4, created_module_id/64, connection_id/64,
   module_delta, connection_delta. No reward, utility, good, or bad.
2. `simulate()` injects `EnvEvent.payload` on `env.state`. Construction
   payload is the actual parity target after the answer, not hit.
3. External sockets have independent identity-init heads
   \(Y_s=W_s H+b_s\). Internal destinations still emit \(H\).

Do not force CREATE. Do not add an instruction transducer yet. Do not
run F/R/A until valid edits occur.

The later comparison, once edits exist, is **A>R** (adaptive vs random
valid edits at matched structural-op budget), not merely A>F.

## What this locks

1. Workbench hardening is complete: oversize `n_points` is rejected
   before allocation, `HALT` restarts procedures, a 65-instruction blob
   fails DECODE with zero ops executed.
2. **Enabling CREATE/CONNECT/CLONE/RETIRE is not enough.** Neural Output
   did not emit well-formed structural programs on this family.
3. Do not patch the encoder to force a CREATE opcode. That would install
   a construction faculty.
4. Developmental-1 exposed a missing consequence loop. Phase 4A closes
   that loop with facts, not a global reward.

Phase 3 remains a valid negative. The claim “the organism improves by
editing its graph” remains **not tested**.
