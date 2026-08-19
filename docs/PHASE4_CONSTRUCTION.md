# Phase 4 — self-construction

Phase 0–3 are frozen. `lr_pred` stays `0.001`. No learnable routing, no
`lr_r`, no compose/resize.

## Question

> Can the organism improve by editing its own computational graph?

Workbench-enabled Output may submit neural-quantized blobs to
`kernel.workbench`. The frozen control is identical except those flags
are off.

| arm | flags |
| --- | --- |
| **F** | topology frozen |
| **W** | `CREATE CONNECT CLONE RETIRE` |

Same seed, weights, construction stream, inner ticks.

## Commands

```bash
python main.py compare-phase4
python main.py run experiments/v2-005-F.yaml
python main.py run experiments/v2-005-W.yaml
```

## Results

See `docs/PHASE4_RESULTS.md`. Developmental-1: W submits ~380 blobs per
seed and all fail DECODE. Graph unchanged. Accuracy identical to F.
Action channel reached; valid programs produced: no; graph edits: 0;
self-construction **not tested**. Enabling Workbench is not sufficient
for self-construction.

## Phase 4A

Establish an actuator/consequence loop before asking whether graph
edits help.

- `kernel.workbench.result` (subscribe-only) returns a fact vector on
  the next tick to the requester.
- `env.state` may carry the parity target after an answer.
- External sockets use independent heads \(Y_s = W_s H + b_s\),
  identity-initialized.

No instruction transducer. No F/R/A three-arm run until valid edits
exist. Do not force CREATE. `lr_pred` stays `0.001`.
