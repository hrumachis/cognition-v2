# Phase 4 results

`lr_pred` stayed at `0.001`. No `lr_r`, no learned routing, no
compose/resize.

Matched arms, 10 seeds `[1,2,3,4,5,11,21,42,73,101]`.

- **F** — topology frozen
- **W** — `CREATE CONNECT CLONE RETIRE` on; Output submits neural-quantized
  blobs to `kernel.workbench`

`python main.py compare-phase4`  
`experiments/runs/phase4-compare-20260819T115627Z/`

## Online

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

## What this locks

1. Workbench hardening is complete: oversize `n_points` is rejected
   before allocation, `HALT` restarts procedures, a 65-instruction blob
   fails DECODE with zero ops executed.  
2. **Enabling CREATE/CONNECT/CLONE/RETIRE is not enough.** Neural Output
   does not emit well-formed structural programs on this family.  
3. Do not patch the encoder to force a CREATE opcode. That would install
   a construction faculty. The next hypothesis is a different channel
   from dynamics to well-formed Workbench programs, not a Phase-4
   hyperparameter.

Phase 3 remains a valid negative. Phase 4's mechanism is live; the claim
“the organism improves by editing its graph” is **not confirmed** here
because no edits occurred.
