# next.md

The measurement patch (`53a3774`) is in. This file is no longer the
old six-item review.

**This patch:** observability only. Architecture stays frozen.

- `python main.py compare-upgrade --seeds 1,2,3 --ticks 5000`
- `python main.py run … --live --every 50 --verbose`
- Live monitor is host-only. `--live` must not change hashes.
- Recommended *next experiment* is 3 × 5000 × (B,R,G), not 10 × 20k.

**Not done in this patch:** no training or compare-upgrade run.

Inspect R only with `saturation_frac` and impulse decay. Inspect G
with per-rebuild churn/spread. Do not combine flags. Do not tune leak
or `lr_pred`.
