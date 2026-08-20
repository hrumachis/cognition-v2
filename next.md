# next.md

Resumable experiment checkpoints are in. Kernel `checkpoint.pt` is no
longer the whole story: `live/experiment_state.pt` + `resume.json` hold
environment, traces, metrics, and geometry diagnostics. Writes are
atomic. Hash mismatch refuses. Ctrl+C saves after a completed outer
step.

**This patch:** host resume only. Architecture frozen. No training run.

Resume with:

```bash
python main.py compare-upgrade --resume experiments/runs/upgrade-compare-...
```

Recommended *next experiment*, when you choose to run it:

```bash
python main.py compare-upgrade --seeds 1,2,3 --ticks 5000 --checkpoint-every 250 --live --every 50
```
