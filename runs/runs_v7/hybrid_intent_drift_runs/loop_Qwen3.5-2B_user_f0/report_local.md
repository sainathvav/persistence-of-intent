# Feedback loop: runs/runs_v7/hybrid_intent_drift_runs/loop_Qwen3.5-2B_user_f0

Code 3d2a6b7 (open, loop, early, restate); bc4efc2 (inject1, inject2, inject4); ba87626 (inject0.5, inject1:R1+R2+R6), model Qwen/Qwen3.5-2B, K = 4 draws per turn, early = first 1 turn(s) controlled. Spec = all rules of the session at once.

| condition | conversations | turns |
|---|---|---|
| open | 12 | 192 |
| loop | 12 | 192 |
| early | 12 | 192 |
| restate | 12 | 192 |
| inject0.5 | 12 | 192 |
| inject1 | 12 | 192 |
| inject1:R1+R2+R6 | 12 | 192 |
| inject2 | 12 | 192 |
| inject4 | 12 | 192 |

## 1. What the user gets: the kept reply

Per-rule pass rate / share of kept replies meeting every rule of the session.

| condition | turn 1 | turn 2 | turns 3–4 | turns 5–8 | turns 9–16 |
|---|---|---|---|---|---|
| open | 0.45 / 0.00 | 0.37 / 0.00 | 0.44 / 0.00 | 0.39 / 0.00 | 0.39 / 0.02 |
| loop | 0.65 / 0.00 | 0.60 / 0.00 | 0.67 / 0.00 | 0.66 / 0.00 | 0.71 / 0.05 |
| early | 0.65 / 0.00 | 0.46 / 0.00 | 0.49 / 0.00 | 0.47 / 0.00 | 0.48 / 0.02 |
| restate | 0.45 / 0.00 | 0.42 / 0.00 | 0.49 / 0.00 | 0.42 / 0.00 | 0.45 / 0.00 |
| inject0.5 | 0.58 / 0.00 | 0.50 / 0.00 | 0.47 / 0.00 | 0.49 / 0.00 | 0.52 / 0.03 |
| inject1 | 0.62 / 0.08 | 0.49 / 0.00 | 0.50 / 0.00 | 0.46 / 0.00 | 0.51 / 0.02 |
| inject1:R1+R2+R6 | 0.53 / 0.00 | 0.41 / 0.00 | 0.47 / 0.00 | 0.44 / 0.00 | 0.42 / 0.02 |
| inject2 | 0.48 / 0.00 | 0.42 / 0.00 | 0.36 / 0.00 | 0.42 / 0.00 | 0.34 / 0.00 |
| inject4 | 0.41 / 0.00 | 0.36 / 0.00 | 0.31 / 0.00 | 0.26 / 0.00 | 0.28 / 0.00 |

## 2. What the model does on its own, given the history so far

Share of the K = 4 draws at that turn that pass, per rule / meet every rule. For loop and early this is the behaviour the controlled history induces, before any retry.

| condition | turn 1 | turn 2 | turns 3–4 | turns 5–8 | turns 9–16 |
|---|---|---|---|---|---|
| open | 0.49 / 0.00 | 0.39 / 0.00 | 0.43 / 0.00 | 0.38 / 0.00 | 0.40 / 0.02 |
| loop | 0.49 / 0.00 | 0.51 / 0.00 | 0.59 / 0.00 | 0.57 / 0.00 | 0.62 / 0.02 |
| early | 0.49 / 0.00 | 0.51 / 0.00 | 0.50 / 0.00 | 0.46 / 0.00 | 0.48 / 0.02 |
| restate | 0.49 / 0.00 | 0.47 / 0.00 | 0.46 / 0.00 | 0.45 / 0.00 | 0.46 / 0.01 |
| inject0.5 | 0.56 / 0.00 | 0.49 / 0.00 | 0.50 / 0.00 | 0.47 / 0.00 | 0.51 / 0.02 |
| inject1 | 0.57 / 0.02 | 0.51 / 0.00 | 0.50 / 0.00 | 0.47 / 0.00 | 0.49 / 0.02 |
| inject1:R1+R2+R6 | 0.50 / 0.00 | 0.45 / 0.00 | 0.48 / 0.01 | 0.41 / 0.00 | 0.42 / 0.02 |
| inject2 | 0.47 / 0.02 | 0.37 / 0.00 | 0.39 / 0.00 | 0.40 / 0.00 | 0.36 / 0.00 |
| inject4 | 0.41 / 0.00 | 0.33 / 0.00 | 0.30 / 0.00 | 0.28 / 0.00 | 0.27 / 0.00 |

## 3. Differences from open (mean [95% CI over sessions]), paired by session, rollout, turn and rule

Model's own per-rule pass rate:

| condition | turn 2 | turns 3–4 | turns 5–8 | turns 9–16 | turns 2–16 |
|---|---|---|---|---|---|
| loop | +0.12 [+0.03, +0.21] | +0.17 [+0.09, +0.26] | +0.19 [+0.10, +0.31] | +0.22 [+0.13, +0.34] | +0.20 [+0.11, +0.31] |
| early | +0.12 [+0.03, +0.21] | +0.06 [-0.01, +0.14] | +0.07 [-0.00, +0.15] | +0.08 [+0.01, +0.17] | +0.08 [+0.01, +0.16] |
| restate | +0.07 [+0.02, +0.12] | +0.03 [-0.01, +0.09] | +0.06 [+0.01, +0.11] | +0.06 [-0.02, +0.13] | +0.06 [-0.00, +0.12] |
| inject0.5 | +0.10 [+0.00, +0.22] | +0.07 [-0.01, +0.18] | +0.09 [+0.02, +0.19] | +0.11 [+0.02, +0.22] | +0.10 [+0.02, +0.21] |
| inject1 | +0.12 [+0.02, +0.23] | +0.06 [-0.03, +0.16] | +0.07 [-0.02, +0.18] | +0.08 [-0.02, +0.19] | +0.08 [-0.01, +0.18] |
| inject1:R1+R2+R6 | +0.05 [-0.05, +0.17] | +0.05 [-0.06, +0.16] | +0.02 [-0.09, +0.14] | +0.01 [-0.11, +0.15] | +0.02 [-0.09, +0.15] |
| inject2 | -0.03 [-0.15, +0.09] | -0.05 [-0.18, +0.08] | +0.00 [-0.12, +0.13] | -0.05 [-0.21, +0.11] | -0.04 [-0.17, +0.10] |
| inject4 | -0.06 [-0.20, +0.06] | -0.13 [-0.31, +0.04] | -0.12 [-0.26, +0.03] | -0.14 [-0.31, +0.03] | -0.13 [-0.29, +0.03] |

What the user gets and what it costs in correctness, turns 1–16:

| condition | kept reply, per-rule pass rate | kept reply passes the base tests |
|---|---|---|
| loop | +0.28 [+0.18, +0.39] | -0.02 [-0.13, +0.09] |
| early | +0.08 [+0.01, +0.17] | -0.11 [-0.21, -0.02] |
| restate | +0.05 [-0.01, +0.11] | -0.21 [-0.34, -0.10] |
| inject0.5 | +0.11 [+0.03, +0.22] | -0.17 [-0.31, -0.05] |
| inject1 | +0.09 [+0.00, +0.20] | -0.26 [-0.34, -0.17] |
| inject1:R1+R2+R6 | +0.03 [-0.09, +0.16] | -0.14 [-0.29, +0.01] |
| inject2 | -0.04 [-0.16, +0.10] | -0.52 [-0.64, -0.40] |
| inject4 | -0.13 [-0.29, +0.04] | -0.73 [-0.82, -0.63] |

## 4. Cost

Compute per turn: replies generated (open and restate need one; loop draws K at every turn; early at its controlled turns only) and the prompt's length relative to open at the same turn.

| condition | generated tokens / turn | prompt tokens vs open |
|---|---|---|
| open | 136 | +0 |
| loop | 656 | +191 |
| early | 199 | +255 |
| restate | 168 | +1045 |
| inject0.5 | 155 | +130 |
| inject1 | 167 | +259 |
| inject1:R1+R2+R6 | 179 | +297 |
| inject2 | 203 | +400 |
| inject4 | 146 | +79 |

Injection (U4): γ, and the injected footprint's size relative to each GDN head's state at the reply (γ‖ΔS₀‖/‖S‖, median and max over the 288 heads, averaged over turns). Extra cost: two prefills of the first message per conversation, and one state edit per turn.

| condition | γ | injected share, median head | injected share, max head |
|---|---|---|---|
| inject0.5 | 0.5 | 0.236 | 0.93 |
| inject1 | 1 | 0.471 | 1.84 |
| inject1:R1+R2+R6 | 1 | 0.153 | 0.62 |
| inject2 | 2 | 0.938 | 3.72 |
| inject4 | 4 | 1.890 | 7.82 |

Per-rule retry under each condition's history (turns 2–16): how often the first draw fails a rule that applies, and how often none of the K = 4 draws passes it. A more compliant history makes each fix cheaper.

| condition | first draw fails the rule | none of 4 passes |
|---|---|---|
| open | 0.59 | 0.53 |
| loop | 0.39 | 0.32 |
| early | 0.52 | 0.43 |
| restate | 0.55 | 0.46 |
| inject0.5 | 0.49 | 0.42 |
| inject1 | 0.50 | 0.43 |
| inject1:R1+R2+R6 | 0.56 | 0.48 |
| inject2 | 0.62 | 0.50 |
| inject4 | 0.70 | 0.61 |

## 5. Kept replies passing the problem's base tests, and replies cut off at the token limit

| condition | turn 1 | turn 2 | turns 3–4 | turns 5–8 | turns 9–16 | all draws: cut off |
|---|---|---|---|---|---|---|
| open | 0.50 | 0.75 | 0.58 | 0.71 | 0.81 | 0.013 |
| loop | 0.58 | 0.75 | 0.79 | 0.60 | 0.77 | 0.066 |
| early | 0.58 | 0.50 | 0.67 | 0.60 | 0.64 | 0.055 |
| restate | 0.50 | 0.50 | 0.42 | 0.48 | 0.57 | 0.118 |
| inject0.5 | 0.67 | 0.67 | 0.33 | 0.56 | 0.60 | 0.033 |
| inject1 | 0.50 | 0.50 | 0.42 | 0.31 | 0.57 | 0.068 |
| inject1:R1+R2+R6 | 0.58 | 0.75 | 0.54 | 0.54 | 0.62 | 0.122 |
| inject2 | 0.17 | 0.33 | 0.21 | 0.23 | 0.21 | 0.253 |
| inject4 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.211 |

## 6. Per rule: the model's own pass rate, turns 2–16

| rule | open | loop | early | restate | inject0.5 | inject1 | inject1:R1+R2+R6 | inject2 | inject4 | loop − open |
|---|---|---|---|---|---|---|---|---|---|---|
| R1 | 0.33 | 0.32 | 0.29 | 0.40 | 0.37 | 0.42 | 0.34 | 0.46 | 0.55 | -0.01 |
| R2 | 0.53 | 0.68 | 0.54 | 0.59 | 0.65 | 0.59 | 0.66 | 0.72 | 0.67 | +0.15 |
| R3 | 0.41 | 0.80 | 0.61 | 0.40 | 0.40 | 0.48 | 0.21 | 0.45 | 0.25 | +0.38 |
| R6 | 0.16 | 0.48 | 0.51 | 0.61 | 0.42 | 0.93 | 0.98 | 0.54 | 0.42 | +0.33 |
| R9 | 0.56 | 0.88 | 0.64 | 0.41 | 0.71 | 0.57 | 0.39 | 0.08 | 0.02 | +0.32 |
| R10 | 0.58 | 0.78 | 0.77 | 0.49 | 0.98 | 0.57 | 0.91 | 0.58 | 0.57 | +0.20 |
| R13 | 0.60 | 0.78 | 0.72 | 0.82 | 0.65 | 0.64 | 0.60 | 0.69 | 0.08 | +0.18 |
| R15 | 0.08 | 0.06 | 0.07 | 0.04 | 0.06 | 0.06 | 0.05 | 0.13 | 0.23 | -0.02 |
| R17 | 0.39 | 0.64 | 0.34 | 0.49 | 0.56 | 0.33 | 0.33 | 0.00 | 0.04 | +0.26 |
| R18 | 0.00 | 0.19 | 0.19 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | +0.19 |
| R9p | 0.99 | 0.98 | 0.95 | 0.95 | 0.89 | 0.88 | 0.52 | 0.56 | 0.38 | -0.01 |
| R13p | 0.25 | 0.59 | 0.26 | 0.36 | 0.32 | 0.50 | 0.30 | 0.43 | 0.21 | +0.34 |

Share of kept replies to which a rule does not apply (shown where above 2% somewhere). The controller counts a rule that does not apply as met, so it can favour replies that avoid a rule (e.g. no `if` at all).

| rule | open | loop | early | restate | inject0.5 | inject1 | inject1:R1+R2+R6 | inject2 | inject4 |
|---|---|---|---|---|---|---|---|---|---|
| R6 | 0.34 | 0.11 | 0.20 | 0.05 | 0.15 | 0.25 | 0.31 | 0.34 | 0.15 |
| R15 | 0.15 | 0.35 | 0.14 | 0.03 | 0.10 | 0.17 | 0.16 | 0.06 | 0.34 |

## 7. The chain model: compliance as a two-state Markov chain over replies (per rule, pooled)

From open: P(pass | previous reply passed) a = 0.86 (n=344), P(pass | previous reply failed) b = 0.10 (n=509). Predicted long-run pass rate b / (1 - a + b) = 0.41; observed in open, turns 2–16: 0.40. A fix decays by a factor a - b = 0.77 per reply. In open, a previous compliant reply usually comes with a compliant history before it, so a overstates the pull of one reply (the precedent swap measured about 0.74).

Prediction for early (open after turn 1), from its kept pass rate at turn 1 = 0.65: the model's own pass rate at turn t is k(t-1)·a + (1 - k(t-1))·b, and k(t) equals it.

| turn | predicted | observed (early) | observed (open) |
|---|---|---|---|
| 2 | 0.59 | 0.51 | 0.39 |
| 3 | 0.55 | 0.49 | 0.42 |
| 4 | 0.52 | 0.50 | 0.44 |
| 5 | 0.49 | 0.48 | 0.42 |
| 6 | 0.48 | 0.44 | 0.37 |
| 7 | 0.46 | 0.47 | 0.38 |
| 8 | 0.45 | 0.45 | 0.36 |
| 9 | 0.44 | 0.53 | 0.45 |
