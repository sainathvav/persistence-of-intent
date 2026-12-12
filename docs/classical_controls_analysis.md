# Classical-control analysis of rule compliance

Data: `runs/runs_v5/hybrid_intent_drift_runs/loop_Qwen3.5-2B_user_f0` (768 turns) and `runs/runs_v5/hybrid_intent_drift_runs/tx_Qwen3.5-2B_user_f0`. Per rule, pooled; own = share of the K draws that pass given the history.

## 1. System identification (open condition)

- First-order chain: a = P(pass | previous passed) = 0.864 (n=344), b = P(pass | previous failed) = 0.095 (n=509); turn-1 rate p1 = 0.487.
- Long-run rate b/(1−a+b) = 0.412; mixing factor a−b = 0.769 per reply (a one-time fix halves in 2.6 replies).
- Second order (reply before last | last): (F,F) 0.07 (n=431), (F,P) 0.43 (n=32), (P,F) 0.47 (n=37), (P,P) 0.92 (n=283)
- Whole record (last reply | earlier replies mostly): F | mostly fail 0.06 (n=392), F | mostly pass 0.41 (n=47), P | mostly fail 0.41 (n=29), P | mostly pass 0.91 (n=266)
- Same chain on the E2 transcripts (one reply per turn): a = 0.860 (n=378), b = 0.118 (n=476).
- Per rule (a, b, n): R1 0.56/0.24 (22/53); R2 0.59/0.47 (37/38); R3 0.97/0.04 (30/45); R6 1.00/0.00 (3/43); R9 0.90/0.10 (43/32); R10 0.97/0.00 (45/30); R13 0.90/0.12 (46/29); R15 0.00/0.07 (3/56); R17 0.98/0.01 (35/55); R18 nan/0.00 (0/75); R9p 0.99/nan (60/0); R13p 0.70/0.08 (20/53)

## 2. Validation: does the open-fitted chain predict the model's own compliance elsewhere?

Prediction for turn t: own(t) = kept(t−1)·a + (1 − kept(t−1))·b, using each condition's observed kept pass rate at t−1 (pooled over sessions and rules), averaged over turns 2–16.

| condition | observed own | predicted (open fit) | predicted (swap a=0.74, b=0.19) |
|---|---|---|---|
| early | 0.482 | 0.468 | 0.457 |
| loop | 0.599 | 0.618 | 0.564 |
| open | 0.402 | 0.404 | 0.411 |
| restate | 0.456 | 0.438 | 0.435 |

## 3. Policies on the identified chain (one target rule, T = 16, sequential draws)

Parameters: a = 0.86, b = 0.10, p1 = 0.49. 'Draws' = expected replies generated per turn (1 = no retry). Kept = what the user gets; own = the model's pass rate before any retry (turns 2–T).

| policy | kept | own | draws / turn |
|---|---|---|---|
| open loop (U0) | 0.432 | 0.428 | 1.00 |
| early fix: up to 4 draws at turn 1 only | 0.550 | 0.525 | 1.06 |
| static retry, up to 2 draws every turn | 0.856 | 0.751 | 1.27 |
| static retry, up to 4 draws every turn | 0.986 | 0.853 | 1.24 |
| event-triggered: up to 4 draws only after a failed reply (and at turn 1) | 0.738 | 0.664 | 1.66 |
| repair only, success q = 0.9 (no retry) | 0.983 | 0.851 | 1.00 |
| repair only, success q = 0.5 | 0.875 | 0.767 | 1.00 |
| event-triggered retry (up to 2) + repair q = 0.5 | 0.894 | 0.783 | 1.12 |
| integral control: target 0.8, gain 1.0, budget ≤ 8 | 0.697 | 0.625 | 1.46 |
| integral control: target 0.9, gain 2.0, budget ≤ 8 | 0.800 | 0.705 | 1.55 |

Optimal state feedback (dynamic programming over turns, budget ≤ 8; λ = price of one extra draw in units of one compliant reply). The policy column shows the budget after a pass / after a failure at turns 2, 8 and 16.

| λ | kept | own | draws / turn | budget after pass / after fail (t = 2, 8, 16) |
|---|---|---|---|---|
| 0.05 | 0.999 | 0.864 | 1.22 | 8/8, 8/8, 8/8 |
| 0.2 | 0.999 | 0.864 | 1.22 | 8/8, 8/8, 8/1 |
| 0.5 | 0.999 | 0.864 | 1.22 | 8/8, 8/8, 8/1 |
| 1.0 | 0.989 | 0.862 | 1.20 | 8/1, 8/1, 1/1 |
| 2.0 | 0.974 | 0.855 | 1.19 | 8/1, 8/1, 1/1 |

### Per-rule chains (the pooled numbers above overstate what retries can do)

Each rule gets its own a, b, p1 (shrunk toward the pooled values with 2 pseudo-observations), the policy is evaluated per rule and the results are averaged over the 12 rules. `repairable` uses the per-rule repair success rates in REPAIR_Q (currently: measured with scripts/repair_eval.py; R2 and R6 have no repair).

| policy | kept | own | draws / turn |
|---|---|---|---|
| open loop (U0) | 0.406 | 0.401 | 1.00 |
| early fix: up to 4 draws at turn 1 only | 0.559 | 0.539 | 1.06 |
| static retry, up to 4 draws every turn | 0.894 | 0.742 | 1.56 |
| event-triggered: up to 4 draws only after a failure | 0.668 | 0.599 | 1.84 |
| repair only (per-rule success q) | 0.891 | 0.743 | 1.00 |
| static retry up to 4 + repair | 0.991 | 0.804 | 1.36 |

Per rule: kept compliance under open loop / static retry ≤ 4 / repair only, and the draws retry costs.

| rule | a | b | p1 | open | retry ≤ 4 (draws) | repair (q) |
|---|---|---|---|---|---|---|
| R1 | 0.58 | 0.24 | 0.42 | 0.37 | 0.95 (1.75) | 1.00 (q=0.99) |
| R2 | 0.60 | 0.45 | 0.67 | 0.54 | 0.97 (1.62) | 0.54 (q=0.00) |
| R3 | 0.96 | 0.05 | 0.53 | 0.54 | 0.98 (1.13) | 1.00 (q=0.97) |
| R6 | 0.95 | 0.00 | 0.46 | 0.33 | 0.93 (1.32) | 0.33 (q=0.00) |
| R9 | 0.89 | 0.10 | 0.64 | 0.53 | 1.00 (1.15) | 0.97 (q=0.82) |
| R10 | 0.96 | 0.01 | 0.42 | 0.35 | 0.91 (1.36) | 1.00 (q=1.00) |
| R13 | 0.90 | 0.12 | 0.67 | 0.58 | 1.00 (1.14) | 0.99 (q=0.94) |
| R15 | 0.35 | 0.07 | 0.16 | 0.10 | 0.57 (2.91) | 0.98 (q=0.97) |
| R17 | 0.97 | 0.02 | 0.34 | 0.35 | 0.88 (1.45) | 1.00 (q=1.00) |
| R18 | 0.86 | 0.00 | 0.17 | 0.08 | 0.57 (2.43) | 0.99 (q=0.97) |
| R9p | 0.99 | 0.10 | 0.75 | 0.82 | 1.00 (1.03) | 0.96 (q=0.33) |
| R13p | 0.71 | 0.09 | 0.60 | 0.29 | 0.98 (1.45) | 0.93 (q=0.80) |

Optimal state feedback per rule (DP), averaged over rules, as the price of a draw λ rises:

| λ | kept | own | draws / turn |
|---|---|---|---|
| 0.05 | 0.972 | 0.791 | 1.44 |
| 0.2 | 0.970 | 0.790 | 1.42 |
| 0.5 | 0.903 | 0.771 | 1.25 |
| 1.0 | 0.808 | 0.747 | 1.12 |
| 2.0 | 0.697 | 0.665 | 1.06 |

### Correlated draws: the same policies on the observed contexts

- After a reply that passed: own rate 0.871; contexts with 0/4 passing 0.06, 4/4 0.77; P(none of 4) observed 0.056 vs 0.000 if draws were independent.
- After a reply that failed: own rate 0.095; contexts with 0/4 passing 0.83, 4/4 0.05; P(none of 4) observed 0.833 vs 0.671 if draws were independent.

Draws within a context are strongly correlated: the model is usually locked (it can't produce the rule, or can't avoid it). Retries only help in the mixed contexts, so the independent-draw numbers above overstate retry. Per-rule policies with each state's observed contexts (budget ≤ 4, the draws we have):

| policy | kept | own | draws / turn |
|---|---|---|---|
| open loop (U0) | 0.401 | 0.395 | 1.00 |
| early fix: up to 4 draws at turn 1 only | 0.533 | 0.517 | 1.07 |
| static retry, up to 4 draws every turn | 0.715 | 0.641 | 1.99 |
| event-triggered: up to 4 draws only after a failure | 0.591 | 0.554 | 2.08 |
| defend the good state: up to 4 draws at turn 1 and after a pass | 0.670 | 0.613 | 1.25 |
| repair only (per-rule success q) | 0.882 | 0.774 | 1.00 |
| static retry up to 4 + repair | 0.954 | 0.819 | 1.48 |
| defend the good state + repair | 0.950 | 0.818 | 1.37 |

(Rules with contexts in every state: 8 of 12; a missing state uses the pooled contexts.)

## 4. Sensing: how early a violation is visible (prefix-refutable rules)

For draws that fail the rule (all conditions): the share of the reply's characters generated when the violation becomes certain from the prefix. A monitor that aborts there pays this share of a full draw for each rejected attempt.

| rule | property type | failing draws located | median share generated | mean share |
|---|---|---|---|---|
| R1 | safety (a line > 60 chars) | 725/846 | 0.30 | 0.33 |
| R2 | safety (a for/while statement) | 431/520 | 0.63 | 0.62 |
| R3 | safety (an unannotated def line) | 320/569 | 0.08 | 0.08 |
| R9 | safety (docstring's first word) | 133/478 | 0.39 | 0.39 |
| R9p | safety (no docstring as first statement) | 4/39 | 0.49 | 0.49 |
| R17 | safety (the first code line) | 832/836 | 0.08 | 0.10 |

Not prefix-refutable here: R10 (`# end` last: liveness, decided only at the end), R13/R13p (behaviour on empty input: needs execution), R6 (French comments: needs language identification per comment), R15 (an `if` without `else`: visible at the block's end), R18 (tag in docstrings: per docstring).
