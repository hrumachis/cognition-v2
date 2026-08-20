# next.md

Live monitor + CLI (`aad2281`) are in. This file is no longer that review.

**This patch:** host-only fix. Architecture stays frozen.

- Live activity uses cumulative `signal_count` and `_activation_count`,
  not the `TraceLog` cursor (which rolls over at 100k events).
- `python main.py run … --ticks 1000` is allowed; actual ticks are
  recorded (`ticks` / `ticks_yaml`).
- `--live` still must not change hashes.

**Not done in this patch:** no `compare-upgrade` run.

Recommended *next experiment*, when you choose to run it:

```bash
python main.py compare-upgrade --seeds 1,2,3 --ticks 5000 --live --every 50
```

3×5000 is development confirmation, not 10×20k. Do not combine flags.
Do not tune leak or `lr_pred`.
