# next.md

`cued_mode` now uses seed-jittered stretch lengths (not a period-32
clock). `run` collects Output attractor stats. Memory metrics:
uncued-ambiguous accuracy and lags 1/4/8/12 after the cue.

**Not done:** no training run.

When you choose to run one seed, one organism, 300 steps:

```bash
python main.py run experiments/v2-009-cued-mode.yaml --ticks 300 --checkpoint-every 100 --live --every 10
```

Question: after the cue disappears, does state retain the mode?
