# Phase 3 results

`lr_pred` stayed at `0.001`. `lr_r` stayed at `0.01`. No Hebbian /
reconstruction / homeostasis / learned routing. Topology unchanged.

Two matched arms, 10 seeds `[1,2,3,4,5,11,21,42,73,101]`.

- **F** — \(r_i\) frozen at \(1-\lambda=0.6\)
- **L** — \(r_i\) adapted from local \(\|P_{t-1}-X_t\|^2\)

Δ = (MSE_F − MSE_L) / MSE_F. Positive means learnable retention is better.

## Developmental-1 — periodic env — FROZEN

`experiments/runs/phase3-compare-20260819T101742Z/`

Repeating period-2/4/16 vectors plus noise. Current \(X_t\) often
identifies the phase, so a 16-step memory horizon is not required.
Retention gradient used post-update \(W_{\mathrm{pred}}\).

Clocks 769=769. L worse **10/10**. Mean Δ internal **−0.245**. External
Δ −0.138 (0/10). Output mean \(r=0.861\), 72% of units \(>0.8\).

This run stays on record: this local rule made the periodic recurrent
system too sticky.

## Developmental-2 — delayed-copy env

`python main.py compare-phase3`  
`experiments/runs/phase3-compare-20260819T103821Z/`

IID source \(u_t\). Channels \(A_t=u_t\), \(B_t=u_{t-1}\),
\(C_t=u_{t-4}\), \(D_t=u_{t-16}\). \(B_{t+1}\) is in current \(X_t\);
\(D_{t+1}\) is not. Retention update uses \(W_{\mathrm{pred},t-1}\)
(before the predictor step). `lr_r` unchanged.

Sanity test: a linear map from \(X_t\) does not beat chance on \(D_{t+1}\);
copying \(A_t\) solves \(B_{t+1}\); \(A_{t-15}\) solves \(D_{t+1}\).

Clocks 769=769. T2 uses held-out source `sequence_seed=99`.

### Online

| | F | L |
|---|---|---|
| mean internal MSE | 0.100 | 0.115 |
| mean external MSE | 0.932 | 1.033 |
| positive internal pairs | | **2 / 10** |
| mean Δ internal | | **−0.161** |
| mean Δ external | | −0.109 (0/10) |

Seeds 3 and 101 are the only internal positives (Δ 0.018 and 0.083).
Input-sphere channel MSE is identical F vs L (Δ ~ 0). The damage is
still recurrent, not Input's own predictor.

### Learned \(r\)

F stays at \(r=0.6\) exactly.

L means across 10 seeds:

| sphere | mean \(r\) | std | frac \(r>0.8\) | frac \(r<0.2\) |
|---|---|---|---|---|
| Input, Meta-0 | 0.600 | ~0 | 0 | 0 |
| Middle-0..3 | 0.61–0.66 | 0.02–0.07 | ≤0.03 | 0 |
| Cores | 0.63–0.65 | 0.04–0.05 | ~0 | 0 |
| **Output** | **0.835** | 0.19 | **0.62** | 0.00 |

Output again polarizes toward retain-almost-everything. Middles do not
split into fast vs persistent roles.

### T2 transfer

Transplant \(W_{\mathrm{pred}}\) and \(r\) into a fresh organism, learners
off, new IID source. Clocks 769=769.

| | F | L |
|---|---|---|
| mean internal MSE | 0.092 | 0.164 |
| mean Δ | | **−0.864** (0/10) |
| mean external MSE | 0.933 | 1.180 |

The transferred \(r\) is worse than online L. Harmful persistence still
persists in parameters.

## What this locks

1. Adaptive retention is implemented: \(r\) is a real parameter, local,
   checkpointed, and it moves. The \(r\)-gradient uses the \(W_{\mathrm{pred}}\)
   that formed \(P_{t-1}\).  
2. Developmental-1 (periodic) is not a test of 16-step memory. It is
   frozen as “this rule made a phase-identifiable recurrent system too
   sticky.”  
3. Developmental-2 *is* a delayed-copy test. **Learnable \(r\) still does
   not beat a fixed leak.** 2/10 online, 0/10 external, 0/10 transfer.  
4. Do not tune `lr_r`. The failure mode is the same: Output becomes
   sticky; middles do not grow distinct timescales. A different local
   credit (route-specific future, uncertainty, gating Input→middle) is
   a new hypothesis, not a Phase-3 hyperparameter.

Phase 2 remains frozen. **Phase 3 is NEGATIVE, scientifically valid.**
Not “memory cannot emerge.” Narrower: this one-step local
retention-credit rule does not learn useful long-timescale persistence.
Do not tune `lr_r`. Delayed local credit (eligibility traces) is a
future hypothesis, not this phase.

Phase 4 is not started. Workbench self-construction stays disabled until
the Workbench path is hardened (`docs/WORKBENCH.md`).
