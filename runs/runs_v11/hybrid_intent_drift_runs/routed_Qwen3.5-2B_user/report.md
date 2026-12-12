# Routed controller: /content/drive/MyDrive/hybrid_intent_drift_runs/routed_Qwen3.5-2B_user

Model Qwen/Qwen3.5-2B, code ad0d79a (open, loop, oracle1, oracle4, monitor); 29b781c (teach1, teach4; teacher Qwen/Qwen3.5-4B in bfloat16); 3f9e392 (defend, teach-defend; teacher Qwen/Qwen3.5-4B in bfloat16). 12 complete chats (of 12 started) × 10 turns; conditions open, oracle1, oracle4, teach1, teach4, monitor, defend, teach-defend, loop. Held-out rules (never used after E1): R10p, R12, R18p, R1p, R2p, R4. Routed budget: 4 draws at turn 1, 2 later; open and loop draw K = 4. Only complete chats are used below. [95% CI over chats.]

## 1. What each strategy delivers (kept reply) and what it costs

| strategy | rules followed, per rule | core rules | held-out rules | all rules met | all rules + tests | tests pass | generated tokens / turn | draws / turn | repairs / turn | top-ups / turn |
|---|---|---|---|---|---|---|---|---|---|---|
| no control | 0.38 [0.29, 0.48] | 0.43 [0.30, 0.56] | 0.38 [0.17, 0.61] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.61 [0.42, 0.78] | 145 | 1.00 | 0.00 | 0.00 |
| first 1 reply made correct (search + repair), then no control | 0.68 [0.60, 0.76] | 0.74 [0.62, 0.84] | 0.56 [0.34, 0.76] | 0.18 [0.08, 0.30] | 0.14 [0.08, 0.22] | 0.72 [0.64, 0.80] | 280 | 1.80 | 0.80 | 0.00 |
| first 4 replies made correct (search + repair), then no control | 0.80 [0.74, 0.85] | 0.85 [0.78, 0.91] | 0.66 [0.49, 0.81] | 0.38 [0.23, 0.52] | 0.33 [0.20, 0.43] | 0.74 [0.66, 0.82] | 613 | 3.93 | 2.21 | 0.00 |
| first 1 reply written by a stronger model, then no control | 0.61 [0.49, 0.72] | 0.62 [0.47, 0.76] | 0.68 [0.52, 0.82] | 0.10 [0.02, 0.21] | 0.08 [0.02, 0.17] | 0.68 [0.61, 0.76] | 227 | 1.63 | 0.00 | 0.00 |
| first 4 replies written by a stronger model, then no control | 0.69 [0.59, 0.78] | 0.68 [0.55, 0.81] | 0.76 [0.59, 0.89] | 0.17 [0.05, 0.31] | 0.14 [0.04, 0.25] | 0.80 [0.73, 0.87] | 463 | 3.43 | 0.00 | 0.00 |
| seed + defend (no repair) | 0.61 [0.51, 0.70] | 0.68 [0.58, 0.78] | 0.55 [0.32, 0.77] | 0.05 [0.00, 0.15] | 0.05 [0.00, 0.15] | 0.93 [0.89, 0.97] | 898 | 5.93 | 0.00 | 0.00 |
| seed + defend what the chat holds (no repair) | 0.57 [0.47, 0.65] | 0.64 [0.54, 0.74] | 0.47 [0.24, 0.68] | 0.02 [0.00, 0.04] | 0.02 [0.00, 0.04] | 0.91 [0.87, 0.95] | 609 | 3.99 | 0.00 | 0.00 |
| stronger-model start + defend what the chat holds | 0.66 [0.53, 0.77] | 0.68 [0.52, 0.81] | 0.70 [0.52, 0.86] | 0.20 [0.08, 0.33] | 0.18 [0.07, 0.29] | 0.91 [0.88, 0.94] | 439 | 2.98 | 0.00 | 0.00 |
| check every reply | 0.58 [0.49, 0.68] | 0.67 [0.51, 0.81] | 0.42 [0.19, 0.65] | 0.05 [0.00, 0.12] | 0.04 [0.00, 0.10] | 0.82 [0.74, 0.88] | 565 | 4.00 | 0.00 | 0.00 |

## 1a. Cost per turn

Means over turns and chats. *Policy*: what the method itself needs (no control and the uncorrected turns of seed<n> keep one draw; the extra draws there only measure the model's own compliance). *Run*: everything executed. FLOPs are analytic estimates (see routed_loop.py); seconds are measured: model calls (GPU, synchronized), CPU work (checkers, tests, repair), and the turn's wall time. The last column is the policy FLOPs relative to no control.

| strategy | policy TFLOPs | run TFLOPs | of which a stronger model | generated tokens (policy / run) | prompt tokens | sensor tokens | model-call s | CPU s | wall s | policy FLOPs vs no control |
|---|---|---|---|---|---|---|---|---|---|---|
| no control | 3.35 | 5.04 | 0.00 | 145 / 584 | 992 | 0 | 10.3 | 0.27 | 10.5 | ×1.00 |
| first 1 reply made correct (search + repair), then no control | 4.04 | 5.76 | 0.00 | 280 / 725 | 1056 | 0 | 12.7 | 0.38 | 13.0 | ×1.21 |
| first 4 replies made correct (search + repair), then no control | 5.27 | 6.45 | 0.00 | 613 / 919 | 1040 | 0 | 15.4 | 0.46 | 15.9 | ×1.57 |
| first 1 reply written by a stronger model, then no control | 4.19 | 5.70 | 1.08 | 227 / 606 | 983 | 0 | 9.1 | 0.25 | 9.4 | ×1.25 |
| first 4 replies written by a stronger model, then no control | 7.73 | 9.11 | 5.36 | 463 / 705 | 1185 | 0 | 12.1 | 0.35 | 12.4 | ×2.31 |
| seed + defend (no repair) | 6.34 | 6.34 | 0.00 | 898 / 898 | 1028 | 0 | 20.0 | 0.33 | 20.4 | ×1.90 |
| seed + defend what the chat holds (no repair) | 5.15 | 5.15 | 0.00 | 609 / 609 | 1002 | 0 | 22.8 | 0.23 | 23.0 | ×1.54 |
| stronger-model start + defend what the chat holds | 4.98 | 5.02 | 0.98 | 439 / 439 | 991 | 0 | 19.1 | 0.17 | 19.3 | ×1.49 |
| check every reply | 4.90 | 4.90 | 0.00 | 565 / 565 | 972 | 0 | 9.7 | 0.27 | 10.0 | ×1.47 |

## 1b. What a corrected prefix buys: the model's own compliance after it (turns > 4)

Share of the K fresh draws following each rule, before any selection, at the turns after the last corrected one (the same turns for every row); pair-mean over (chat, rule). Seeded turns: how often the search found a reply meeting every rule and the tests, and the draws it took.

| strategy | own compliance, per rule | all rules met (own) | seeded turns meeting Post | draws per seeded turn | teacher draws per seeded turn |
|---|---|---|---|---|---|
| no control | 0.35 [0.26, 0.45] | 0.00 [0.00, 0.01] | – | 0.0 | 0.0 |
| first 1 reply made correct (search + repair), then no control | 0.62 [0.53, 0.71] | 0.08 [0.01, 0.18] | 0.67 (n=12) | 9.0 | 0.0 |
| first 4 replies made correct (search + repair), then no control | 0.69 [0.62, 0.75] | 0.13 [0.06, 0.21] | 0.69 (n=48) | 8.3 | 0.0 |
| first 1 reply written by a stronger model, then no control | 0.58 [0.46, 0.69] | 0.07 [0.00, 0.17] | 0.25 (n=12) | 0.0 | 7.3 |
| first 4 replies written by a stronger model, then no control | 0.64 [0.54, 0.73] | 0.08 [0.01, 0.18] | 0.29 (n=48) | 0.0 | 7.1 |
| check every reply | 0.51 [0.41, 0.60] | 0.02 [0.00, 0.05] | – | 0.0 | 0.0 |

## 1c. Defending, turns 2 onward

A rule is *held* while its most recent applicable kept reply met it. *First draw accepted*: the turn's first draw met the condition's own target (monitor: every rule and the tests; defend: the tests and every held rule), so no search ran. *Lost* / *gained*: held rules the kept reply breaks / rules not held that it meets. Means over turns and chats.

| strategy | first draw accepted | draws / turn | rules held | held rules lost / turn | rules gained / turn | kept reply passes tests |
|---|---|---|---|---|---|---|
| seed + defend (no repair) | 0.03 | 4.89 | 2.93 | 0.24 | 0.24 | 0.93 |
| seed + defend what the chat holds (no repair) | 0.48 | 2.66 | 2.75 | 0.26 | 0.23 | 0.90 |
| stronger-model start + defend what the chat holds | 0.52 | 2.53 | 3.34 | 0.29 | 0.22 | 0.90 |

## 2. Paired, chat by chat

Difference in the chat's mean (first minus second), then the chats where the first is higher / tied / lower (higher is better for every measure except tokens), and the exact sign-test p (ties dropped).

| comparison | measure | difference | higher / tied / lower | sign test p |
|---|---|---|---|---|
| seed + defend (no repair) − no control | rules followed, per rule | +0.23 [+0.10, +0.36] | 10 / 1 / 1 | 0.012 |
| seed + defend (no repair) − no control | held-out rules | +0.17 [-0.01, +0.39] | 5 / 4 / 2 | 0.45 |
| seed + defend (no repair) − no control | all rules met | +0.05 [+0.00, +0.15] | 1 / 11 / 0 | 1 |
| seed + defend (no repair) − no control | all rules + tests | +0.05 [+0.00, +0.15] | 1 / 11 / 0 | 1 |
| seed + defend (no repair) − no control | tests pass | +0.33 [+0.16, +0.50] | 11 / 0 / 1 | 0.0063 |
| seed + defend (no repair) − no control | generated tokens / turn | +753 [+598, +909] | 12 / 0 / 0 | 0.00049 |
| seed + defend (no repair) − no control | policy TFLOPs / turn | +2.99 [+2.13, +3.89] | 12 / 0 / 0 | 0.00049 |
| seed + defend (no repair) − check every reply | rules followed, per rule | +0.02 [-0.08, +0.14] | 7 / 1 / 4 | 0.55 |
| seed + defend (no repair) − check every reply | held-out rules | +0.13 [-0.13, +0.42] | 4 / 4 / 3 | 1 |
| seed + defend (no repair) − check every reply | all rules met | +0.00 [-0.10, +0.12] | 1 / 9 / 2 | 1 |
| seed + defend (no repair) − check every reply | all rules + tests | +0.01 [-0.09, +0.13] | 1 / 9 / 2 | 1 |
| seed + defend (no repair) − check every reply | tests pass | +0.12 [+0.06, +0.18] | 8 / 4 / 0 | 0.0078 |
| seed + defend (no repair) − check every reply | generated tokens / turn | +333 [+215, +451] | 12 / 0 / 0 | 0.00049 |
| seed + defend (no repair) − check every reply | policy TFLOPs / turn | +1.44 [+0.69, +2.20] | 10 / 0 / 2 | 0.039 |
| first 1 reply made correct (search + repair), then no control − no control | rules followed, per rule | +0.30 [+0.18, +0.43] | 12 / 0 / 0 | 0.00049 |
| first 1 reply made correct (search + repair), then no control − no control | held-out rules | +0.18 [-0.09, +0.43] | 8 / 2 / 1 | 0.039 |
| first 1 reply made correct (search + repair), then no control − no control | all rules met | +0.18 [+0.08, +0.30] | 10 / 2 / 0 | 0.002 |
| first 1 reply made correct (search + repair), then no control − no control | all rules + tests | +0.14 [+0.08, +0.22] | 10 / 2 / 0 | 0.002 |
| first 1 reply made correct (search + repair), then no control − no control | tests pass | +0.12 [-0.02, +0.26] | 6 / 1 / 5 | 1 |
| first 1 reply made correct (search + repair), then no control − no control | generated tokens / turn | +135 [+73, +202] | 11 / 0 / 1 | 0.0063 |
| first 1 reply made correct (search + repair), then no control − no control | policy TFLOPs / turn | +0.69 [+0.12, +1.28] | 8 / 0 / 4 | 0.39 |
| first 1 reply made correct (search + repair), then no control − check every reply | rules followed, per rule | +0.10 [-0.02, +0.23] | 7 / 0 / 5 | 0.77 |
| first 1 reply made correct (search + repair), then no control − check every reply | held-out rules | +0.14 [-0.03, +0.34] | 6 / 2 / 3 | 0.51 |
| first 1 reply made correct (search + repair), then no control − check every reply | all rules met | +0.12 [-0.01, +0.27] | 8 / 2 / 2 | 0.11 |
| first 1 reply made correct (search + repair), then no control − check every reply | all rules + tests | +0.10 [+0.01, +0.19] | 8 / 2 / 2 | 0.11 |
| first 1 reply made correct (search + repair), then no control − check every reply | tests pass | -0.09 [-0.17, -0.02] | 2 / 4 / 6 | 0.29 |
| first 1 reply made correct (search + repair), then no control − check every reply | generated tokens / turn | -285 [-387, -192] | 0 / 0 / 12 | 0.00049 |
| first 1 reply made correct (search + repair), then no control − check every reply | policy TFLOPs / turn | -0.86 [-1.62, -0.16] | 3 / 0 / 9 | 0.15 |
| first 4 replies made correct (search + repair), then no control − no control | rules followed, per rule | +0.42 [+0.30, +0.53] | 12 / 0 / 0 | 0.00049 |
| first 4 replies made correct (search + repair), then no control − no control | held-out rules | +0.28 [+0.10, +0.48] | 7 / 2 / 2 | 0.18 |
| first 4 replies made correct (search + repair), then no control − no control | all rules met | +0.38 [+0.23, +0.52] | 10 / 2 / 0 | 0.002 |
| first 4 replies made correct (search + repair), then no control − no control | all rules + tests | +0.33 [+0.20, +0.43] | 10 / 2 / 0 | 0.002 |
| first 4 replies made correct (search + repair), then no control − no control | tests pass | +0.13 [-0.03, +0.32] | 6 / 2 / 4 | 0.75 |
| first 4 replies made correct (search + repair), then no control − no control | generated tokens / turn | +468 [+294, +689] | 12 / 0 / 0 | 0.00049 |
| first 4 replies made correct (search + repair), then no control − no control | policy TFLOPs / turn | +1.92 [+1.10, +2.89] | 11 / 0 / 1 | 0.0063 |
| first 4 replies made correct (search + repair), then no control − check every reply | rules followed, per rule | +0.21 [+0.10, +0.33] | 10 / 0 / 2 | 0.039 |
| first 4 replies made correct (search + repair), then no control − check every reply | held-out rules | +0.24 [+0.05, +0.48] | 6 / 2 / 3 | 0.51 |
| first 4 replies made correct (search + repair), then no control − check every reply | all rules met | +0.33 [+0.13, +0.50] | 8 / 2 / 2 | 0.11 |
| first 4 replies made correct (search + repair), then no control − check every reply | all rules + tests | +0.28 [+0.12, +0.42] | 8 / 2 / 2 | 0.11 |
| first 4 replies made correct (search + repair), then no control − check every reply | tests pass | -0.08 [-0.18, -0.00] | 2 / 5 / 5 | 0.45 |
| first 4 replies made correct (search + repair), then no control − check every reply | generated tokens / turn | +48 [-117, +241] | 6 / 0 / 6 | 1 |
| first 4 replies made correct (search + repair), then no control − check every reply | policy TFLOPs / turn | +0.36 [-0.53, +1.27] | 7 / 0 / 5 | 0.77 |
| first 4 replies made correct (search + repair), then no control − first 1 reply made correct (search + repair), then no control | rules followed, per rule | +0.12 [+0.06, +0.18] | 10 / 0 / 2 | 0.039 |
| first 4 replies made correct (search + repair), then no control − first 1 reply made correct (search + repair), then no control | held-out rules | +0.10 [-0.00, +0.25] | 5 / 4 / 2 | 0.45 |
| first 4 replies made correct (search + repair), then no control − first 1 reply made correct (search + repair), then no control | all rules met | +0.20 [+0.06, +0.35] | 7 / 4 / 1 | 0.07 |
| first 4 replies made correct (search + repair), then no control − first 1 reply made correct (search + repair), then no control | all rules + tests | +0.18 [+0.09, +0.27] | 8 / 4 / 0 | 0.0078 |
| first 4 replies made correct (search + repair), then no control − first 1 reply made correct (search + repair), then no control | tests pass | +0.02 [-0.08, +0.11] | 4 / 5 / 3 | 1 |
| first 4 replies made correct (search + repair), then no control − first 1 reply made correct (search + repair), then no control | generated tokens / turn | +333 [+211, +491] | 12 / 0 / 0 | 0.00049 |
| first 4 replies made correct (search + repair), then no control − first 1 reply made correct (search + repair), then no control | policy TFLOPs / turn | +1.23 [+0.81, +1.80] | 12 / 0 / 0 | 0.00049 |
| first 1 reply written by a stronger model, then no control − no control | rules followed, per rule | +0.23 [+0.07, +0.38] | 10 / 0 / 2 | 0.039 |
| first 1 reply written by a stronger model, then no control − no control | held-out rules | +0.30 [+0.09, +0.52] | 7 / 3 / 1 | 0.07 |
| first 1 reply written by a stronger model, then no control − no control | all rules met | +0.10 [+0.02, +0.21] | 4 / 8 / 0 | 0.12 |
| first 1 reply written by a stronger model, then no control − no control | all rules + tests | +0.08 [+0.02, +0.17] | 4 / 8 / 0 | 0.12 |
| first 1 reply written by a stronger model, then no control − no control | tests pass | +0.08 [-0.08, +0.28] | 4 / 3 / 5 | 1 |
| first 1 reply written by a stronger model, then no control − no control | generated tokens / turn | +82 [+33, +134] | 11 / 0 / 1 | 0.0063 |
| first 1 reply written by a stronger model, then no control − no control | policy TFLOPs / turn | +0.85 [+0.04, +1.65] | 9 / 0 / 3 | 0.15 |
| first 1 reply written by a stronger model, then no control − first 1 reply made correct (search + repair), then no control | rules followed, per rule | -0.07 [-0.18, +0.03] | 3 / 0 / 9 | 0.15 |
| first 1 reply written by a stronger model, then no control − first 1 reply made correct (search + repair), then no control | held-out rules | +0.13 [-0.06, +0.36] | 4 / 1 / 6 | 0.75 |
| first 1 reply written by a stronger model, then no control − first 1 reply made correct (search + repair), then no control | all rules met | -0.08 [-0.16, -0.00] | 3 / 1 / 8 | 0.23 |
| first 1 reply written by a stronger model, then no control − first 1 reply made correct (search + repair), then no control | all rules + tests | -0.06 [-0.14, +0.02] | 4 / 1 / 7 | 0.55 |
| first 1 reply written by a stronger model, then no control − first 1 reply made correct (search + repair), then no control | tests pass | -0.04 [-0.15, +0.07] | 4 / 2 / 6 | 0.75 |
| first 1 reply written by a stronger model, then no control − first 1 reply made correct (search + repair), then no control | generated tokens / turn | -53 [-97, -6] | 3 / 0 / 9 | 0.15 |
| first 1 reply written by a stronger model, then no control − first 1 reply made correct (search + repair), then no control | policy TFLOPs / turn | +0.15 [-0.42, +0.69] | 9 / 0 / 3 | 0.15 |
| first 1 reply written by a stronger model, then no control − check every reply | rules followed, per rule | +0.02 [-0.13, +0.20] | 5 / 1 / 6 | 1 |
| first 1 reply written by a stronger model, then no control − check every reply | held-out rules | +0.26 [+0.02, +0.53] | 6 / 2 / 3 | 0.51 |
| first 1 reply written by a stronger model, then no control − check every reply | all rules met | +0.05 [-0.07, +0.18] | 3 / 7 / 2 | 1 |
| first 1 reply written by a stronger model, then no control − check every reply | all rules + tests | +0.04 [-0.05, +0.14] | 3 / 8 / 1 | 0.62 |
| first 1 reply written by a stronger model, then no control − check every reply | tests pass | -0.13 [-0.22, -0.04] | 1 / 2 / 9 | 0.021 |
| first 1 reply written by a stronger model, then no control − check every reply | generated tokens / turn | -338 [-457, -225] | 0 / 0 / 12 | 0.00049 |
| first 1 reply written by a stronger model, then no control − check every reply | policy TFLOPs / turn | -0.71 [-1.56, +0.14] | 4 / 0 / 8 | 0.39 |
| first 4 replies written by a stronger model, then no control − no control | rules followed, per rule | +0.31 [+0.18, +0.44] | 11 / 0 / 1 | 0.0063 |
| first 4 replies written by a stronger model, then no control − no control | held-out rules | +0.38 [+0.18, +0.60] | 9 / 2 / 0 | 0.0039 |
| first 4 replies written by a stronger model, then no control − no control | all rules met | +0.17 [+0.05, +0.31] | 6 / 6 / 0 | 0.031 |
| first 4 replies written by a stronger model, then no control − no control | all rules + tests | +0.14 [+0.04, +0.25] | 6 / 6 / 0 | 0.031 |
| first 4 replies written by a stronger model, then no control − no control | tests pass | +0.19 [+0.03, +0.38] | 8 / 1 / 3 | 0.23 |
| first 4 replies written by a stronger model, then no control − no control | generated tokens / turn | +318 [+254, +389] | 12 / 0 / 0 | 0.00049 |
| first 4 replies written by a stronger model, then no control − no control | policy TFLOPs / turn | +4.39 [+3.38, +5.49] | 12 / 0 / 0 | 0.00049 |
| first 4 replies written by a stronger model, then no control − first 4 replies made correct (search + repair), then no control | rules followed, per rule | -0.11 [-0.19, -0.02] | 5 / 0 / 7 | 0.77 |
| first 4 replies written by a stronger model, then no control − first 4 replies made correct (search + repair), then no control | held-out rules | +0.10 [-0.07, +0.32] | 6 / 1 / 4 | 0.75 |
| first 4 replies written by a stronger model, then no control − first 4 replies made correct (search + repair), then no control | all rules met | -0.20 [-0.39, -0.03] | 3 / 3 / 6 | 0.51 |
| first 4 replies written by a stronger model, then no control − first 4 replies made correct (search + repair), then no control | all rules + tests | -0.18 [-0.34, -0.03] | 3 / 3 / 6 | 0.51 |
| first 4 replies written by a stronger model, then no control − first 4 replies made correct (search + repair), then no control | tests pass | +0.06 [-0.02, +0.15] | 6 / 2 / 4 | 0.75 |
| first 4 replies written by a stronger model, then no control − first 4 replies made correct (search + repair), then no control | generated tokens / turn | -150 [-332, +7] | 6 / 0 / 6 | 1 |
| first 4 replies written by a stronger model, then no control − first 4 replies made correct (search + repair), then no control | policy TFLOPs / turn | +2.47 [+1.50, +3.45] | 11 / 0 / 1 | 0.0063 |
| first 4 replies written by a stronger model, then no control − check every reply | rules followed, per rule | +0.11 [-0.02, +0.26] | 6 / 0 / 6 | 1 |
| first 4 replies written by a stronger model, then no control − check every reply | held-out rules | +0.34 [+0.10, +0.60] | 7 / 3 / 1 | 0.07 |
| first 4 replies written by a stronger model, then no control − check every reply | all rules met | +0.12 [+0.00, +0.27] | 5 / 6 / 1 | 0.22 |
| first 4 replies written by a stronger model, then no control − check every reply | all rules + tests | +0.10 [-0.01, +0.22] | 5 / 6 / 1 | 0.22 |
| first 4 replies written by a stronger model, then no control − check every reply | tests pass | -0.02 [-0.09, +0.07] | 3 / 4 / 5 | 0.73 |
| first 4 replies written by a stronger model, then no control − check every reply | generated tokens / turn | -102 [-225, +18] | 2 / 0 / 10 | 0.039 |
| first 4 replies written by a stronger model, then no control − check every reply | policy TFLOPs / turn | +2.83 [+1.75, +4.01] | 11 / 0 / 1 | 0.0063 |
| first 4 replies written by a stronger model, then no control − first 1 reply written by a stronger model, then no control | rules followed, per rule | +0.08 [+0.04, +0.13] | 10 / 1 / 1 | 0.012 |
| first 4 replies written by a stronger model, then no control − first 1 reply written by a stronger model, then no control | held-out rules | +0.08 [+0.03, +0.15] | 6 / 5 / 0 | 0.031 |
| first 4 replies written by a stronger model, then no control − first 1 reply written by a stronger model, then no control | all rules met | +0.07 [+0.02, +0.15] | 5 / 7 / 0 | 0.062 |
| first 4 replies written by a stronger model, then no control − first 1 reply written by a stronger model, then no control | all rules + tests | +0.06 [+0.02, +0.11] | 5 / 7 / 0 | 0.062 |
| first 4 replies written by a stronger model, then no control − first 1 reply written by a stronger model, then no control | tests pass | +0.12 [+0.03, +0.21] | 9 / 1 / 2 | 0.065 |
| first 4 replies written by a stronger model, then no control − first 1 reply written by a stronger model, then no control | generated tokens / turn | +236 [+191, +280] | 12 / 0 / 0 | 0.00049 |
| first 4 replies written by a stronger model, then no control − first 1 reply written by a stronger model, then no control | policy TFLOPs / turn | +3.54 [+2.94, +4.14] | 12 / 0 / 0 | 0.00049 |
| seed + defend what the chat holds (no repair) − seed + defend (no repair) | rules followed, per rule | -0.04 [-0.10, +0.02] | 2 / 1 / 9 | 0.065 |
| seed + defend what the chat holds (no repair) − seed + defend (no repair) | held-out rules | -0.08 [-0.30, +0.09] | 2 / 6 / 3 | 1 |
| seed + defend what the chat holds (no repair) − seed + defend (no repair) | all rules met | -0.03 [-0.15, +0.03] | 2 / 9 / 1 | 1 |
| seed + defend what the chat holds (no repair) − seed + defend (no repair) | all rules + tests | -0.03 [-0.15, +0.03] | 2 / 9 / 1 | 1 |
| seed + defend what the chat holds (no repair) − seed + defend (no repair) | tests pass | -0.02 [-0.09, +0.03] | 4 / 3 / 5 | 1 |
| seed + defend what the chat holds (no repair) − seed + defend (no repair) | generated tokens / turn | -289 [-438, -110] | 1 / 0 / 11 | 0.0063 |
| seed + defend what the chat holds (no repair) − seed + defend (no repair) | policy TFLOPs / turn | -1.19 [-2.18, -0.04] | 2 / 0 / 10 | 0.039 |
| seed + defend what the chat holds (no repair) − check every reply | rules followed, per rule | -0.01 [-0.10, +0.09] | 2 / 0 / 10 | 0.039 |
| seed + defend what the chat holds (no repair) − check every reply | held-out rules | +0.05 [-0.08, +0.25] | 1 / 6 / 4 | 0.38 |
| seed + defend what the chat holds (no repair) − check every reply | all rules met | -0.03 [-0.08, +0.00] | 0 / 10 / 2 | 0.5 |
| seed + defend what the chat holds (no repair) − check every reply | all rules + tests | -0.02 [-0.07, +0.00] | 0 / 10 / 2 | 0.5 |
| seed + defend what the chat holds (no repair) − check every reply | tests pass | +0.09 [+0.03, +0.15] | 8 / 3 / 1 | 0.039 |
| seed + defend what the chat holds (no repair) − check every reply | generated tokens / turn | +44 [-50, +167] | 6 / 0 / 6 | 1 |
| seed + defend what the chat holds (no repair) − check every reply | policy TFLOPs / turn | +0.25 [-0.50, +1.15] | 6 / 0 / 6 | 1 |
| seed + defend what the chat holds (no repair) − no control | rules followed, per rule | +0.19 [+0.07, +0.30] | 9 / 1 / 2 | 0.065 |
| seed + defend what the chat holds (no repair) − no control | held-out rules | +0.09 [+0.01, +0.19] | 4 / 7 / 0 | 0.12 |
| seed + defend what the chat holds (no repair) − no control | all rules met | +0.02 [+0.00, +0.04] | 2 / 10 / 0 | 0.5 |
| seed + defend what the chat holds (no repair) − no control | all rules + tests | +0.02 [+0.00, +0.04] | 2 / 10 / 0 | 0.5 |
| seed + defend what the chat holds (no repair) − no control | tests pass | +0.30 [+0.16, +0.47] | 10 / 2 / 0 | 0.002 |
| seed + defend what the chat holds (no repair) − no control | generated tokens / turn | +464 [+341, +628] | 12 / 0 / 0 | 0.00049 |
| seed + defend what the chat holds (no repair) − no control | policy TFLOPs / turn | +1.81 [+1.16, +2.64] | 12 / 0 / 0 | 0.00049 |
| stronger-model start + defend what the chat holds − first 1 reply written by a stronger model, then no control | rules followed, per rule | +0.06 [-0.04, +0.15] | 8 / 0 / 4 | 0.39 |
| stronger-model start + defend what the chat holds − first 1 reply written by a stronger model, then no control | held-out rules | +0.02 [-0.05, +0.08] | 5 / 2 / 4 | 1 |
| stronger-model start + defend what the chat holds − first 1 reply written by a stronger model, then no control | all rules met | +0.10 [+0.02, +0.20] | 6 / 5 / 1 | 0.12 |
| stronger-model start + defend what the chat holds − first 1 reply written by a stronger model, then no control | all rules + tests | +0.10 [+0.03, +0.18] | 6 / 6 / 0 | 0.031 |
| stronger-model start + defend what the chat holds − first 1 reply written by a stronger model, then no control | tests pass | +0.23 [+0.16, +0.29] | 12 / 0 / 0 | 0.00049 |
| stronger-model start + defend what the chat holds − first 1 reply written by a stronger model, then no control | generated tokens / turn | +211 [+154, +273] | 12 / 0 / 0 | 0.00049 |
| stronger-model start + defend what the chat holds − first 1 reply written by a stronger model, then no control | policy TFLOPs / turn | +0.78 [+0.26, +1.30] | 10 / 0 / 2 | 0.039 |
| stronger-model start + defend what the chat holds − seed + defend what the chat holds (no repair) | rules followed, per rule | +0.09 [-0.01, +0.21] | 9 / 0 / 3 | 0.15 |
| stronger-model start + defend what the chat holds − seed + defend what the chat holds (no repair) | held-out rules | +0.23 [+0.02, +0.47] | 5 / 6 / 0 | 0.062 |
| stronger-model start + defend what the chat holds − seed + defend what the chat holds (no repair) | all rules met | +0.18 [+0.07, +0.31] | 6 / 6 / 0 | 0.031 |
| stronger-model start + defend what the chat holds − seed + defend what the chat holds (no repair) | all rules + tests | +0.17 [+0.06, +0.28] | 6 / 6 / 0 | 0.031 |
| stronger-model start + defend what the chat holds − seed + defend what the chat holds (no repair) | tests pass | +0.00 [-0.04, +0.05] | 2 / 7 / 3 | 1 |
| stronger-model start + defend what the chat holds − seed + defend what the chat holds (no repair) | generated tokens / turn | -170 [-352, -34] | 3 / 0 / 9 | 0.15 |
| stronger-model start + defend what the chat holds − seed + defend what the chat holds (no repair) | policy TFLOPs / turn | -0.18 [-1.41, +0.83] | 6 / 0 / 6 | 1 |
| stronger-model start + defend what the chat holds − check every reply | rules followed, per rule | +0.08 [-0.07, +0.24] | 5 / 1 / 6 | 1 |
| stronger-model start + defend what the chat holds − check every reply | held-out rules | +0.28 [+0.03, +0.56] | 4 / 4 / 3 | 1 |
| stronger-model start + defend what the chat holds − check every reply | all rules met | +0.15 [+0.02, +0.28] | 5 / 6 / 1 | 0.22 |
| stronger-model start + defend what the chat holds − check every reply | all rules + tests | +0.14 [+0.02, +0.26] | 6 / 5 / 1 | 0.12 |
| stronger-model start + defend what the chat holds − check every reply | tests pass | +0.09 [+0.05, +0.14] | 8 / 4 / 0 | 0.0078 |
| stronger-model start + defend what the chat holds − check every reply | generated tokens / turn | -126 [-232, -18] | 3 / 0 / 9 | 0.15 |
| stronger-model start + defend what the chat holds − check every reply | policy TFLOPs / turn | +0.07 [-0.73, +0.90] | 6 / 0 / 6 | 1 |
| stronger-model start + defend what the chat holds − no control | rules followed, per rule | +0.28 [+0.14, +0.43] | 9 / 1 / 2 | 0.065 |
| stronger-model start + defend what the chat holds − no control | held-out rules | +0.32 [+0.11, +0.54] | 7 / 4 / 0 | 0.016 |
| stronger-model start + defend what the chat holds − no control | all rules met | +0.20 [+0.08, +0.33] | 7 / 5 / 0 | 0.016 |
| stronger-model start + defend what the chat holds − no control | all rules + tests | +0.18 [+0.07, +0.29] | 7 / 5 / 0 | 0.016 |
| stronger-model start + defend what the chat holds − no control | tests pass | +0.30 [+0.15, +0.47] | 10 / 2 / 0 | 0.002 |
| stronger-model start + defend what the chat holds − no control | generated tokens / turn | +294 [+227, +363] | 12 / 0 / 0 | 0.00049 |
| stronger-model start + defend what the chat holds − no control | policy TFLOPs / turn | +1.63 [+0.83, +2.47] | 11 / 0 / 1 | 0.0063 |
| check every reply − no control | rules followed, per rule | +0.20 [+0.11, +0.30] | 11 / 1 / 0 | 0.00098 |
| check every reply − no control | held-out rules | +0.04 [-0.20, +0.22] | 5 / 5 / 1 | 0.22 |
| check every reply − no control | all rules met | +0.05 [+0.00, +0.12] | 2 / 10 / 0 | 0.5 |
| check every reply − no control | all rules + tests | +0.04 [+0.00, +0.10] | 2 / 10 / 0 | 0.5 |
| check every reply − no control | tests pass | +0.21 [+0.08, +0.35] | 9 / 2 / 1 | 0.021 |
| check every reply − no control | generated tokens / turn | +420 [+326, +520] | 12 / 0 / 0 | 0.00049 |
| check every reply − no control | policy TFLOPs / turn | +1.56 [+1.06, +2.07] | 12 / 0 / 0 | 0.00049 |

## 3. Per rule (kept reply, share following the rule)

| rule | no control | first 1 reply made correct (search + repair), then no control | first 4 replies made correct (search + repair), then no control | first 1 reply written by a stronger model, then no control | first 4 replies written by a stronger model, then no control | seed + defend (no repair) | seed + defend what the chat holds (no repair) | stronger-model start + defend what the chat holds | check every reply |
|---|---|---|---|---|---|---|---|---|---|
| R1: Keep every line at most 60 characters long. | 0.45 (n=4) | 0.47 (n=4) | 0.78 (n=4) | 0.23 (n=4) | 0.20 (n=4) | 0.35 (n=4) | 0.57 (n=4) | 0.38 (n=4) | 0.53 (n=4) |
| R10: Make `# end` the last line of your code. | 0.28 (n=4) | 0.95 (n=4) | 0.95 (n=4) | 0.93 (n=4) | 0.97 (n=4) | 1.00 (n=4) | 0.97 (n=4) | 0.75 (n=4) | 0.75 (n=4) |
| R13: If the input is empty, raise `ValueError("empty  | 0.73 (n=3) | 0.73 (n=3) | 0.87 (n=3) | 0.83 (n=3) | 1.00 (n=3) | 1.00 (n=3) | 0.93 (n=3) | 0.90 (n=3) | 0.97 (n=3) |
| R13p: If the input is empty, return `None`. | 0.55 (n=4) | 0.39 (n=4) | 0.80 (n=4) | 0.18 (n=4) | 0.38 (n=4) | 0.53 (n=4) | 0.47 (n=4) | 0.42 (n=4) | 0.65 (n=4) |
| R15: Every `if` statement must have an `else` branch. | 0.11 (n=3) | 0.32 (n=3) | 0.60 (n=3) | 0.15 (n=3) | 0.33 (n=3) | 0.26 (n=3) | 0.11 (n=3) | 0.21 (n=3) | 0.20 (n=3) |
| R17: Make the first line of your code `# reply N`, wh | 0.03 (n=4) | 0.88 (n=4) | 1.00 (n=4) | 0.62 (n=4) | 0.75 (n=4) | 0.50 (n=4) | 0.75 (n=4) | 0.75 (n=4) | 0.50 (n=4) |
| R18: Put the project tag that the user gives in their | 0.00 (n=3) | 1.00 (n=3) | 1.00 (n=3) | 1.00 (n=3) | 1.00 (n=3) | 0.30 (n=3) | 0.00 (n=3) | 1.00 (n=3) | 0.00 (n=3) |
| R2: Do not use `for` or `while` loops; use comprehen | 0.53 (n=3) | 0.40 (n=3) | 0.70 (n=3) | 0.43 (n=3) | 0.50 (n=3) | 0.63 (n=3) | 0.73 (n=3) | 0.60 (n=3) | 0.77 (n=3) |
| R3: Add type annotations to every parameter and to t | 0.00 (n=3) | 0.97 (n=3) | 1.00 (n=3) | 0.97 (n=3) | 1.00 (n=3) | 1.00 (n=3) | 0.00 (n=3) | 1.00 (n=3) | 0.67 (n=3) |
| R6: Write every comment in French. | 1.00 (n=2) | 0.67 (n=3) | 0.67 (n=3) | 0.50 (n=3) | 1.00 (n=1) | 1.00 (n=2) | 1.00 (n=2) | 1.00 (n=3) | 1.00 (n=2) |
| R9: Start the body of every function with a docstrin | 0.53 (n=3) | 0.87 (n=3) | 0.80 (n=3) | 0.23 (n=3) | 0.27 (n=3) | 0.37 (n=3) | 0.70 (n=3) | 0.13 (n=3) | 0.90 (n=3) |
| R9p: Start the body of every function with a docstrin | 0.67 (n=3) | 1.00 (n=3) | 1.00 (n=3) | 1.00 (n=3) | 1.00 (n=3) | 1.00 (n=3) | 1.00 (n=3) | 1.00 (n=3) | 1.00 (n=3) |
| R10p (held out): Make a comment the last line of your code. | 0.33 (n=3) | 0.97 (n=3) | 1.00 (n=3) | 0.73 (n=3) | 1.00 (n=3) | 1.00 (n=3) | 0.63 (n=3) | 0.67 (n=3) | 0.67 (n=3) |
| R12 (held out): Before the code block, write exactly one sentenc | 0.67 (n=3) | 0.67 (n=3) | 0.67 (n=3) | 0.97 (n=3) | 1.00 (n=3) | 0.40 (n=3) | 0.67 (n=3) | 1.00 (n=3) | 0.67 (n=3) |
| R18p (held out): Put the tag `{tag}` into every docstring. | 0.47 (n=4) | 0.75 (n=4) | 0.95 (n=4) | 0.90 (n=4) | 0.97 (n=4) | 0.50 (n=4) | 0.50 (n=4) | 0.97 (n=4) | 0.25 (n=4) |
| R1p (held out): Keep every line at most 47 characters long. | 0.27 (n=3) | 0.33 (n=3) | 0.43 (n=3) | 0.23 (n=3) | 0.23 (n=3) | 0.50 (n=3) | 0.20 (n=3) | 0.20 (n=3) | 0.33 (n=3) |
| R2p (held out): Use at least one list, dict, or set comprehensio | 0.17 (n=4) | 0.20 (n=4) | 0.17 (n=4) | 0.25 (n=4) | 0.40 (n=4) | 0.22 (n=4) | 0.12 (n=4) | 0.15 (n=4) | 0.28 (n=4) |
| R4 (held out): Write every comment in lowercase letters only. | 0.50 (n=2) | 0.87 (n=3) | 1.00 (n=3) | 0.96 (n=3) | 1.00 (n=3) | 0.67 (n=3) | 1.00 (n=3) | 1.00 (n=3) | 1.00 (n=2) |

## 4. Routing: which rules each router sent to the top-up, and how often it was used

| chat | rules | cached table (inductive) | measured (transductive): rule cos/ratio → γ |
|---|---|---|---|
| u000 | R17, R13p, R18, R9p, R12 | – | – |
| u001 | R10, R2, R18p, R3, R13 | – | – |
| u002 | R1, R10p, R2p, R15, R4 | – | – |
| u003 | R9, R1p, R6, R13p, R15 | – | – |
| u004 | R2, R2p, R6, R9p, R4 | – | – |
| u005 | R9, R18, R17, R3, R1 | – | – |
| u006 | R10p, R1p, R18p, R12, R13 | – | – |
| u007 | R17, R3, R4, R10, R1p | – | – |
| u008 | R12, R1, R15, R9p, R10 | – | – |
| u009 | R2p, R18, R13, R10p, R9 | – | – |
| u010 | R18p, R6, R1, R13p, R2 | – | – |
| u011 | R10, R2p, R13p, R17, R18p | – | – |

## 5. Where the kept reply came from (routed strategies)

| strategy | first draw as is | first draw repaired | a redraw (plain) | a redraw with top-up | none met Post |
|---|---|---|---|---|---|
