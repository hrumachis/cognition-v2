# Dense sphere lineage (frozen)

Through commit `7b41e648`.

Internal sphere physics used dense \(N\times N\) matrices \(W_h\), \(W_x\),
\(W_{pred}\). Any point could influence any other point in one activation.
Prediction, retention, and Hebbian updates were all-to-all. Results from
Phase 0–4B remain valid **for that architecture**.

```text
Dense sphere substrate:  through 7b41e648
Local sphere substrate:  starts after 7b41e648
```

Do not load dense checkpoints into a local-sphere runtime. There is no
dense→local conversion.
