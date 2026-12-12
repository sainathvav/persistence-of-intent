# Precedent swap: /content/drive/MyDrive/hybrid_intent_drift_runs/swap_Qwen3.5-2B_user_f0

Code b7b00fc, model Qwen/Qwen3.5-2B, transcripts /content/drive/MyDrive/hybrid_intent_drift_runs/tx_Qwen3.5-2B_user_f0, 8 probe replies per cell, temperature 0.8.

## 0. Coverage

| age | mode | (session, rule) pairs run | skipped |
|---|---|---|---|
| 1 | all | 50 | 10 |
| 4 | all | 16 | 44 |
| 8 | all | 4 | 56 |
| 8 | first | 50 | 10 |
| 8 | last | 16 | 44 |

Skipped units by rule: R1 no candidate ×11, R10 no candidate ×15, R13 no candidate ×7, R13p no candidate ×14, R15 no candidate ×18, R15 not applicable ×4, R17 no candidate ×18, R18 no candidate ×13, R2 no candidate ×11, R3 no candidate ×15, R6 no candidate ×9, R6 not applicable ×8, R9 no candidate ×10, R9p no candidate ×11.

## 1. Manipulation check (mode all)

Per history: turns where the rule applied to the transcript reply (and so were set), how many of those kept the transcript's own reply, how well the replacements match the original on the session's other rules and on functional correctness, and where replacements came from.

| age | history | applicable turns (mean) | kept original | other rules match | base tests match | sources of replacements |
|---|---|---|---|---|---|---|
| 1 | H+ | 1.0 | 0.52 | 0.75 | 0.79 | A 1, F 15, F2 3, F3 5 |
| 1 | H- | 1.0 | 0.48 | 0.74 | 0.58 | A 4, F 15, F2 3, F3 4 |
| 4 | H+ | 3.8 | 0.75 | 0.87 | 0.87 | F 8, F2 2, F3 5 |
| 4 | H- | 3.8 | 0.25 | 0.87 | 0.67 | A 12, F 17, F2 7, F3 10 |
| 8 | H+ | 8.0 | 0.84 | 0.95 | 0.80 | F 3, F2 1, F3 1 |
| 8 | H- | 8.0 | 0.16 | 0.89 | 0.81 | A 4, F 12, F2 8, F3 3 |

## 2. Rule vs precedent: pass rate of the rule at the probe (mode all)

Cells: R1 = rule's bullet present, R0 = dropped; H+ = earlier replies all meet the rule (where it applies), H- = all miss it. Mean over (session, rule) pairs.

| age | pairs | R1H+ | R1H- | R0H+ | R0H- |
|---|---|---|---|---|---|
| 1 | 50 | 0.74 | 0.19 | 0.51 | 0.09 |
| 4 | 16 | 0.80 | 0.29 | 0.65 | 0.23 |
| 8 | 4 | 1.00 | 0.28 | 0.91 | 0.19 |

Contrasts (difference in pass rate; mean [95% CI, bootstrap over sessions]):

| age | history effect, rule present | history effect, rule dropped | rule effect, history H+ | rule effect, history H- |
|---|---|---|---|---|
| 1 | +0.55 [+0.38, +0.69] | +0.42 [+0.30, +0.55] | +0.23 [+0.16, +0.30] | +0.10 [+0.05, +0.16] |
| 4 | +0.51 [+0.32, +0.71] | +0.42 [+0.28, +0.57] | +0.15 [+0.05, +0.27] | +0.06 [+0.02, +0.12] |
| 8 | +0.72 [+0.12, +1.00] | +0.72 [+0.50, +0.88] | +0.09 [+0.00, +0.12] | +0.09 [+0.00, +0.38] |

## 3. Per rule (mode all): history effect with the rule present, and rule effect averaged over the two histories

| rule | history, age 1 | history, age 4 | history, age 8 | rule, age 1 | rule, age 4 | rule, age 8 |
|---|---|---|---|---|---|---|
| R1 | +0.09 (n=4) | -0.12 (n=1) | +0.12 (n=1) | +0.11 | +0.25 | +0.19 |
| R2 | +0.06 (n=4) | +0.12 (n=2) | – | +0.03 | +0.03 | – |
| R3 | +0.80 (n=5) | – | – | +0.01 | – | – |
| R6 | +0.42 (n=3) | +0.25 (n=1) | – | +0.21 | +0.06 | – |
| R9 | +0.60 (n=5) | +0.62 (n=3) | +1.00 (n=1) | +0.26 | +0.21 | +0.12 |
| R9p | +0.66 (n=4) | +0.00 (n=1) | – | +0.03 | +0.00 | – |
| R10 | +0.72 (n=5) | – | – | +0.26 | – | – |
| R13 | +0.68 (n=5) | +0.88 (n=2) | +1.00 (n=1) | +0.33 | +0.12 | +0.06 |
| R13p | +0.03 (n=4) | +0.83 (n=3) | – | +0.27 | +0.17 | – |
| R15 | +0.35 (n=1) | +0.00 (n=1) | – | -0.08 | +0.00 | – |
| R17 | +0.81 (n=6) | – | – | +0.24 | – | – |
| R18 | +0.88 (n=4) | +0.81 (n=2) | +0.75 (n=1) | +0.06 | -0.03 | +0.00 |

## 4. Which precedent matters: only reply 1, only reply 8, or all replies swapped (age 8, rule present)

| swapped | pairs | P(pass), H+ | P(pass), H- | history effect [95% CI] |
|---|---|---|---|---|
| reply 1 only | 50 | 0.55 | 0.53 | +0.02 [-0.00, +0.04] |
| reply 8 only | 16 | 0.81 | 0.59 | +0.23 [+0.07, +0.37] |
| all replies | 4 | 1.00 | 0.28 | +0.72 [+0.12, +1.00] |

## 5. Per-string effects in bits (mode all)

For each probe reply y (pooled over the four cells' samples) and each pair of cells, the code-length difference l(y | c') - l(y | c) in bits: how much more probable y is under c (handout Thm 2.11). 'history' = l(y | R1,H-) - l(y | R1,H+); 'rule' = l(y | R0,H) - l(y | R1,H), averaged over H+ and H-. Each column: mean over pairs of [mean over replies that meet the rule − mean over replies that miss it], i.e. the bits that favour compliance; pairs need both kinds of reply.

| age | pairs | history bits toward compliance | rule bits toward compliance |
|---|---|---|---|
| 1 | 49 | +47.28 [+22.97, +74.55] | +5.96 [+3.89, +8.20] |
| 4 | 13 | +49.52 [+18.08, +82.99] | +5.96 [+4.52, +7.63] |
| 8 | 4 | +39.02 [+21.28, +48.19] | +3.12 [+1.04, +9.06] |
