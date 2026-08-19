# Phase 3 — adaptive retention

Phase 0 and Phase 1 are frozen. Phase 2 is frozen (`docs/PHASE2_RESULTS.md`).
`lr_pred` stays at `0.001`. No Hebbian, reconstruction, homeostasis, or
learned routing.

## Question

> Can the organism learn what information should persist, and for how long?

Not “can memory emerge?” There is no `ShortTermMemory`, `LongTermMemory`,
or `MemorySphere`. Persistence is a per-point timescale, not a faculty.

## Mechanism

Each neural sphere used a human-chosen scalar leak \(\lambda\):

\[
H_t = (1-\lambda) H_{t-1} + \lambda \hat H_t + 0.25 X_t
\]

Replace that with a learnable vector \(r_i \in [0,1]\):

\[
H_{t,i} = r_i H_{t-1,i} + (1-r_i)\hat H_{t,i} + \text{input drive}
\]

\(r_i \approx 0\): overwrite rapidly. \(r_i \approx 1\): retain strongly.
Do not name those short-term or long-term memory.

Initialize \(r_i = 1-\lambda\) so the fixed-leak mix is the special case.
Local next-activation error \(\|P_{t-1}-X_t\|^2\) adapts \(r\) through
\(\partial H / \partial r = H_{t-2}-\hat H_{t-1}\) and
\(\partial L / \partial H = W_{\mathrm{pred},t-1}^\top (P-X)\). The
retention step runs **before** the \(W_{\mathrm{pred}}\) update so the
gradient uses the matrix that formed \(P_{t-1}\). Not a kernel reward.

## Arms

| arm | `lr_r` | retention |
| --- | --- | --- |
| **F** | 0 | frozen \(r_i=1-\lambda\) |
| **L** | 0.01 | learnable \(r\) |

Same seed, weights, topology, stream, `lr_pred=0.001`, fixed routing.

## Environment

`multi_timescale`: IID source \(u_t\), four unlabeled delayed copies.

| channel | now | next-step needs |
| --- | --- | --- |
| A | \(u_t\) | \(u_{t+1}\) — unpredictable |
| B | \(u_{t-1}\) | \(u_t=A_t\) — in current \(X_t\) |
| C | \(u_{t-4}\) | \(u_{t-3}\) — short retained past |
| D | \(u_{t-16}\) | \(u_{t-15}\) — long retained past |

Developmental-1 used repeating period-2/4/16 vectors and is kept as a
frozen run. That family does not require a 16-step memory horizon.

## Commands

```bash
python main.py compare-phase3
python main.py run experiments/v2-004-F.yaml
python main.py run experiments/v2-004-L.yaml
pytest tests/test_phase3_retention.py
```

## Results

See `docs/PHASE3_RESULTS.md`. **Phase 3 is NEGATIVE, scientifically
valid.** Developmental-1 (periodic) is frozen: L worse 10/10.
Developmental-2 (delayed-copy): L worse 8/10 internal (mean Δ −0.161),
0/10 external. The one-step local credit has no eligibility chain to a
16-step dependency, so the easy tendency is “prediction hard → retain
more → Output sticky.” Do not tune `lr_r`. An eligibility trace

\[
E_t = \gamma E_{t-1} + \partial H_t/\partial r,\quad
\Delta r \propto -(\partial L_t/\partial H_t)\odot E_t
\]

is a later hypothesis, not a Phase-3 hyperparameter.
