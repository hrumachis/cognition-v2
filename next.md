# next.md

Host-only H→mode decoder is in: cue-off ambiguous states, leave-one-
stretch-out class-balanced ridge, input control, lags 1/4/8/12.
`inspect-run` prints the table. Do not change `lr_r`, enable Hebbian
\(W_h\), add seeds, or run 1000 steps.

**Not done:** no 300-step re-run of baseline or R, so existing reports
lack mode-decode keys.

When you choose to re-measure the same short pair:

```bash
python main.py run experiments/v2-009-cued-mode.yaml --ticks 300 --checkpoint-every 100 --live --every 10
python main.py run experiments/v2-009-cued-mode-R.yaml --ticks 300 --checkpoint-every 100 --live --every 10
python main.py inspect-run experiments/runs/<dir>
```

If some sphere ≫ 50% and Output behavior stays 0%: readout, not memory
formation. If every module ≈ 50%: no persistent mode representation.
If R is decodable and baseline is not: retention preserves information
but wrecks readout.
