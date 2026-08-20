# next.md

v2-009 baseline is prediction-only: existing recurrent state vs a
disappearing cue. `v2-009-cued-mode-R` (`lr_r=0.01`) is ready if that
fails. `inspect-run` prints the memory/attractor keys. CI uses CPU
torch and `workflow_dispatch`.

**Not done:** no 300-step training run.

When you choose to run one seed:

```bash
python main.py run experiments/v2-009-cued-mode.yaml --ticks 300 --checkpoint-every 100 --live --every 10
python main.py inspect-run experiments/runs/<dir>
```

If `uncued_ambiguous_acc` is poor, do not add seeds. Next is one short
R arm against this baseline, not more clocks.
