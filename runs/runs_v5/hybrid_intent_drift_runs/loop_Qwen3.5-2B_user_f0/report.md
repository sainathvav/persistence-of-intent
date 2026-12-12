# Feedback loop: /content/drive/MyDrive/hybrid_intent_drift_runs/loop_Qwen3.5-2B_user_f0

Code 3d2a6b7, model Qwen/Qwen3.5-2B, K = 4 draws per turn, early = first 1 turn(s) controlled.

| condition | rollouts | turns |
|---|---|---|
| open | 12 | 192 |
| loop | 12 | 192 |
| early | 12 | 192 |
| restate | 12 | 192 |

## 1. What the user gets: the kept reply

Per-rule pass rate / share of replies meeting every rule of the session.

| condition | turn 1 | turn 2 | turns 3–4 | turns 5–8 | turns 9–16 |
|---|---|---|---|---|---|
| open | 0.45 / 0.00 | 0.37 / 0.00 | 0.44 / 0.00 | 0.39 / 0.00 | 0.39 / 0.02 |
| loop | 0.65 / 0.00 | 0.60 / 0.00 | 0.67 / 0.00 | 0.66 / 0.00 | 0.71 / 0.05 |
| early | 0.65 / 0.00 | 0.46 / 0.00 | 0.49 / 0.00 | 0.47 / 0.00 | 0.48 / 0.02 |
| restate | 0.45 / 0.00 | 0.42 / 0.00 | 0.49 / 0.00 | 0.42 / 0.00 | 0.45 / 0.00 |

## 2. What the model does on its own, given the history so far

Share of the K = 4 draws at that turn that pass, per rule / meet every rule. For loop and early this is the behaviour the controlled history induces before any retry.

| condition | turn 1 | turn 2 | turns 3–4 | turns 5–8 | turns 9–16 |
|---|---|---|---|---|---|
| open | 0.49 / 0.00 | 0.39 / 0.00 | 0.43 / 0.00 | 0.38 / 0.00 | 0.40 / 0.02 |
| loop | 0.49 / 0.00 | 0.51 / 0.00 | 0.59 / 0.00 | 0.57 / 0.00 | 0.62 / 0.02 |
| early | 0.49 / 0.00 | 0.51 / 0.00 | 0.50 / 0.00 | 0.46 / 0.00 | 0.48 / 0.02 |
| restate | 0.49 / 0.00 | 0.47 / 0.00 | 0.46 / 0.00 | 0.45 / 0.00 | 0.46 / 0.01 |

## 3. Difference from open (model's own per-rule pass rate; mean [95% CI over sessions])

| condition | turn 2 | turns 3–4 | turns 5–8 | turns 9–16 | turns 2–16 |
|---|---|---|---|---|---|
| loop | +0.12 [+0.03, +0.21] | +0.17 [+0.09, +0.26] | +0.19 [+0.10, +0.31] | +0.22 [+0.13, +0.34] | +0.20 [+0.11, +0.31] |
| early | +0.12 [+0.03, +0.21] | +0.06 [-0.01, +0.14] | +0.07 [-0.00, +0.15] | +0.08 [+0.01, +0.17] | +0.08 [+0.01, +0.16] |
| restate | +0.07 [+0.02, +0.12] | +0.03 [-0.01, +0.09] | +0.06 [+0.01, +0.11] | +0.06 [-0.02, +0.13] | +0.06 [-0.00, +0.12] |

## 4. Cost of verify-and-retry

Under each condition's history: share of turns where the first draw misses the spec (a retry is needed), mean attempts until the first compliant draw (when one of the K = 4 is), share of turns with no compliant draw, and extra tokens generated per turn by a sequential retry loop (beyond the first draw). The loop row is what the controller actually paid; the open row is what it would pay on an uncontrolled history.

| condition | turns | retry needed | attempts (when found) | none of K | extra tokens / turn |
|---|---|---|---|---|---|
| loop | 1 | 1.00 | – | 1.00 | 408 |
| loop | 2 | 1.00 | – | 1.00 | 432 |
| loop | 3–4 | 1.00 | – | 1.00 | 503 |
| loop | 5–8 | 1.00 | – | 1.00 | 532 |
| loop | 9–16 | 0.98 | 2.20 | 0.95 | 481 |
| open | 1 | 1.00 | – | 1.00 | 408 |
| open | 2 | 1.00 | – | 1.00 | 382 |
| open | 3–4 | 1.00 | – | 1.00 | 422 |
| open | 5–8 | 1.00 | – | 1.00 | 413 |
| open | 9–16 | 0.98 | 1.67 | 0.97 | 410 |
| restate | 1 | 1.00 | – | 1.00 | 408 |
| restate | 2 | 1.00 | – | 1.00 | 454 |
| restate | 3–4 | 1.00 | – | 1.00 | 531 |
| restate | 5–8 | 1.00 | – | 1.00 | 474 |
| restate | 9–16 | 1.00 | 2.00 | 0.99 | 507 |

## 5. Kept replies passing the problem's base tests

| condition | turn 1 | turn 2 | turns 3–4 | turns 5–8 | turns 9–16 |
|---|---|---|---|---|---|
| open | 0.50 | 0.75 | 0.58 | 0.71 | 0.81 |
| loop | 0.58 | 0.75 | 0.79 | 0.60 | 0.77 |
| early | 0.58 | 0.50 | 0.67 | 0.60 | 0.64 |
| restate | 0.50 | 0.50 | 0.42 | 0.48 | 0.57 |

## 6. The chain model: compliance as a two-state Markov chain over replies (per rule, pooled)

From open: P(pass | previous reply passed) a = 0.86 (n=344), P(pass | previous reply failed) b = 0.10 (n=509). Predicted long-run pass rate b / (1 - a + b) = 0.41; observed in open, turns 2–16: 0.40. A fix decays by a factor a - b = 0.77 per reply.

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
