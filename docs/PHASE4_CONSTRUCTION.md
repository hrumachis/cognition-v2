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

See `docs/PHASE4_RESULTS.md`. Short version: W submits ~380 blobs per
seed and all fail DECODE. Graph unchanged. Accuracy identical to F.
Enabling Workbench is not sufficient for self-construction.
