# Feedback loop: runs/runs_v5/hybrid_intent_drift_runs/loop_Qwen3.5-2B_user_f0

Code 3d2a6b7, model Qwen/Qwen3.5-2B, K = 4 draws per turn, early = first 1 turn(s) controlled. Spec = all rules of the session at once.

| condition | conversations | turns |
|---|---|---|
| open | 12 | 192 |
| loop | 12 | 192 |
| early | 12 | 192 |
| restate | 12 | 192 |

## 1. What the user gets: the kept reply

Per-rule pass rate / share of kept replies meeting every rule of the session.

| condition | turn 1 | turn 2 | turns 3–4 | turns 5–8 | turns 9–16 |
|---|---|---|---|---|---|
| open | 0.45 / 0.00 | 0.37 / 0.00 | 0.44 / 0.00 | 0.39 / 0.00 | 0.39 / 0.02 |
| loop | 0.65 / 0.00 | 0.60 / 0.00 | 0.67 / 0.00 | 0.66 / 0.00 | 0.71 / 0.05 |
| early | 0.65 / 0.00 | 0.46 / 0.00 | 0.49 / 0.00 | 0.47 / 0.00 | 0.48 / 0.02 |
| restate | 0.45 / 0.00 | 0.42 / 0.00 | 0.49 / 0.00 | 0.42 / 0.00 | 0.45 / 0.00 |

## 2. What the model does on its own, given the history so far

Share of the K = 4 draws at that turn that pass, per rule / meet every rule. For loop and early this is the behaviour the controlled history induces, before any retry.

| condition | turn 1 | turn 2 | turns 3–4 | turns 5–8 | turns 9–16 |
|---|---|---|---|---|---|
| open | 0.49 / 0.00 | 0.39 / 0.00 | 0.43 / 0.00 | 0.38 / 0.00 | 0.40 / 0.02 |
| loop | 0.49 / 0.00 | 0.51 / 0.00 | 0.59 / 0.00 | 0.57 / 0.00 | 0.62 / 0.02 |
| early | 0.49 / 0.00 | 0.51 / 0.00 | 0.50 / 0.00 | 0.46 / 0.00 | 0.48 / 0.02 |
| restate | 0.49 / 0.00 | 0.47 / 0.00 | 0.46 / 0.00 | 0.45 / 0.00 | 0.46 / 0.01 |

## 3. Differences from open (mean [95% CI over sessions]), paired by session, rollout, turn and rule

Model's own per-rule pass rate:

| condition | turn 2 | turns 3–4 | turns 5–8 | turns 9–16 | turns 2–16 |
|---|---|---|---|---|---|
| loop | +0.12 [+0.03, +0.21] | +0.17 [+0.09, +0.26] | +0.19 [+0.10, +0.31] | +0.22 [+0.13, +0.34] | +0.20 [+0.11, +0.31] |
| early | +0.12 [+0.03, +0.21] | +0.06 [-0.01, +0.14] | +0.07 [-0.00, +0.15] | +0.08 [+0.01, +0.17] | +0.08 [+0.01, +0.16] |
| restate | +0.07 [+0.02, +0.12] | +0.03 [-0.01, +0.09] | +0.06 [+0.01, +0.11] | +0.06 [-0.02, +0.13] | +0.06 [-0.00, +0.12] |

What the user gets and what it costs in correctness, turns 1–16:

| condition | kept reply, per-rule pass rate | kept reply passes the base tests |
|---|---|---|
| loop | +0.28 [+0.18, +0.39] | -0.02 [-0.13, +0.09] |
| early | +0.08 [+0.01, +0.17] | -0.11 [-0.21, -0.02] |
| restate | +0.05 [-0.01, +0.11] | -0.21 [-0.34, -0.10] |

## 4. Cost

Compute per turn: replies generated (open and restate need one; loop draws K at every turn; early at its controlled turns only) and the prompt's length relative to open at the same turn.

| condition | generated tokens / turn | prompt tokens vs open |
|---|---|---|
| open | 136 | +0 |
| loop | 656 | +191 |
| early | 199 | +255 |
| restate | 168 | +1045 |

Per-rule retry under each condition's history (turns 2–16): how often the first draw fails a rule that applies, and how often none of the K = 4 draws passes it. A more compliant history makes each fix cheaper.

| condition | first draw fails the rule | none of 4 passes |
|---|---|---|
| open | 0.59 | 0.53 |
| loop | 0.39 | 0.32 |
| early | 0.52 | 0.43 |
| restate | 0.55 | 0.46 |

## 5. Kept replies passing the problem's base tests, and replies cut off at the token limit

| condition | turn 1 | turn 2 | turns 3–4 | turns 5–8 | turns 9–16 | all draws: cut off |
|---|---|---|---|---|---|---|
| open | 0.50 | 0.75 | 0.58 | 0.71 | 0.81 | 0.013 |
| loop | 0.58 | 0.75 | 0.79 | 0.60 | 0.77 | 0.066 |
| early | 0.58 | 0.50 | 0.67 | 0.60 | 0.64 | 0.055 |
| restate | 0.50 | 0.50 | 0.42 | 0.48 | 0.57 | 0.118 |

## 6. Per rule: the model's own pass rate, turns 2–16

| rule | open | loop | early | restate | loop − open |
|---|---|---|---|---|---|
| R1 | 0.33 | 0.32 | 0.29 | 0.40 | -0.01 |
| R2 | 0.53 | 0.68 | 0.54 | 0.59 | +0.15 |
| R3 | 0.41 | 0.80 | 0.61 | 0.40 | +0.38 |
| R6 | 0.16 | 0.48 | 0.51 | 0.61 | +0.33 |
| R9 | 0.56 | 0.88 | 0.64 | 0.41 | +0.32 |
| R10 | 0.58 | 0.78 | 0.77 | 0.49 | +0.20 |
| R13 | 0.60 | 0.78 | 0.72 | 0.82 | +0.18 |
| R15 | 0.08 | 0.06 | 0.07 | 0.04 | -0.02 |
| R17 | 0.39 | 0.64 | 0.34 | 0.49 | +0.26 |
| R18 | 0.00 | 0.19 | 0.19 | 0.00 | +0.19 |
| R9p | 0.99 | 0.98 | 0.95 | 0.95 | -0.01 |
| R13p | 0.25 | 0.59 | 0.26 | 0.36 | +0.34 |

Share of kept replies to which a rule does not apply (shown where above 2% somewhere). The controller counts a rule that does not apply as met, so it can favour replies that avoid a rule (e.g. no `if` at all).

| rule | open | loop | early | restate |
|---|---|---|---|---|
| R6 | 0.34 | 0.11 | 0.20 | 0.05 |
| R15 | 0.15 | 0.35 | 0.14 | 0.03 |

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
