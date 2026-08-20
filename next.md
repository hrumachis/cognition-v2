# next.md

The live view now leads with the causal story (`WHAT JUST HAPPENED`),
then engineering detail. Output block-argmax is not treated as a class
label. Architecture is unchanged.

**This patch:** host UI only. `--live` still must not change hashes.

**Not done:** no training or `compare-upgrade` run.

Recommended next experiment, when you choose to run it:

```bash
python main.py compare-upgrade --seeds 1,2,3 --ticks 5000 --live --every 50
```

Watch CORE saturation on **B** as well as R. Do not combine flags.
Do not tune leak or `lr_pred`.
