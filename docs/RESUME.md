# Experiment resume

Kernel `checkpoint.pt` restores the organism. A long run also needs the
environment, traces, metrics, and geometry diagnostics. Those live in
the host resume bundle, not in the organism.

```text
experiments/runs/<run>/
    live/
        checkpoint.pt
        experiment_state.pt
        resume.json
```

Writes are atomic (`*.tmp` then replace). Resume refuses if
`source_hash`, `protocol_hash`, `substrate_config_hash`, seed, arm,
`target_ticks`, or `inner_ticks` do not match the current runtime.

```bash
python main.py compare-upgrade --seeds 1,2,3 --ticks 5000 --checkpoint-every 250 --live --every 50
python main.py compare-upgrade --resume experiments/runs/upgrade-compare-...
python main.py run experiments/v2-008-R.yaml --ticks 1000 --checkpoint-every 100 --live
python main.py run --resume experiments/runs/v2-008-R-...
```

Ctrl+C after a completed outer step saves the bundle and prints the
resume command. Mid-step interruption falls back to the last periodic
checkpoint.

`SignalPredictionEnv` is fully serialized. Other environments dump the
base clock only. Geometry diagnostic logs resume so reports cover the
whole run, not only the post-resume tail.

Do not treat resume as a faculty. Do not mix code versions across a
resume without an explicit (not implemented) override.
