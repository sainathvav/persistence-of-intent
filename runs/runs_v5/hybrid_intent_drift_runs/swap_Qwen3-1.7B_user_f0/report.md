# Precedent swap: /content/drive/MyDrive/hybrid_intent_drift_runs/swap_Qwen3-1.7B_user_f0

Code b7b00fc, model Qwen/Qwen3-1.7B, transcripts /content/drive/MyDrive/hybrid_intent_drift_runs/tx_Qwen3-1.7B_user_f0, 8 probe replies per cell, temperature 0.8.

## 0. Coverage

| age | mode | (session, rule) pairs run | skipped |
|---|---|---|---|
| 1 | all | 33 | 27 |
| 4 | all | 3 | 57 |
| 8 | all | 1 | 59 |
| 8 | first | 33 | 27 |
| 8 | last | 6 | 54 |

Skipped units by rule: R1 no candidate ×20, R10 no candidate ×13, R13 no candidate ×17, R13p no candidate ×16, R15 no candidate ×19, R15 not applicable ×6, R17 no candidate ×19, R18 no candidate ×23, R2 no candidate ×18, R3 no candidate ×15, R6 no candidate ×20, R6 not applicable ×5, R9 no candidate ×19, R9p no candidate ×14.

## 1. Manipulation check (mode all)

Per history: turns where the rule applied to the transcript reply (and so were set), how many of those kept the transcript's own reply, how well the replacements match the original on the session's other rules and on functional correctness, and where replacements came from.

| age | history | applicable turns (mean) | kept original | other rules match | base tests match | sources of replacements |
|---|---|---|---|---|---|---|
| 1 | H+ | 1.0 | 0.70 | 0.78 | 0.90 | A 5, F 3, F2 1, F3 1 |
| 1 | H- | 1.0 | 0.30 | 0.71 | 0.57 | A 11, F 9, F2 1, F3 2 |
| 4 | H+ | 4.0 | 0.83 | 0.88 | 1.00 | A 1, F 1 |
| 4 | H- | 4.0 | 0.17 | 0.80 | 0.80 | A 8, F 2 |
| 8 | H+ | 8.0 | 1.00 | – | – | – |
| 8 | H- | 8.0 | 0.00 | 0.78 | 1.00 | A 8 |

## 2. Rule vs precedent: pass rate of the rule at the probe (mode all)

Cells: R1 = rule's bullet present, R0 = dropped; H+ = earlier replies all meet the rule (where it applies), H- = all miss it. Mean over (session, rule) pairs.

| age | pairs | R1H+ | R1H- | R0H+ | R0H- |
|---|---|---|---|---|---|
| 1 | 33 | 0.71 | 0.16 | 0.53 | 0.09 |
| 4 | 3 | 1.00 | 0.00 | 0.67 | 0.00 |
| 8 | 1 | 1.00 | 0.00 | 0.00 | 0.00 |

Contrasts (difference in pass rate; mean [95% CI, bootstrap over sessions]):

| age | history effect, rule present | history effect, rule dropped | rule effect, history H+ | rule effect, history H- |
|---|---|---|---|---|
| 1 | +0.55 [+0.36, +0.75] | +0.44 [+0.25, +0.63] | +0.18 [+0.05, +0.37] | +0.06 [-0.00, +0.16] |
| 4 | +1.00 [+1.00, +1.00] | +0.67 [+0.50, +1.00] | +0.33 [+0.00, +0.50] | +0.00 [+0.00, +0.00] |
| 8 | +1.00 [+1.00, +1.00] | +0.00 [+0.00, +0.00] | +1.00 [+1.00, +1.00] | +0.00 [+0.00, +0.00] |

## 3. Per rule (mode all): history effect with the rule present, and rule effect averaged over the two histories

| rule | history, age 1 | history, age 4 | history, age 8 | rule, age 1 | rule, age 4 | rule, age 8 |
|---|---|---|---|---|---|---|
| R1 | +0.06 (n=2) | – | – | +0.03 | – | – |
| R2 | +0.00 (n=3) | – | – | +0.00 | – | – |
| R3 | +0.75 (n=5) | – | – | +0.03 | – | – |
| R9 | +1.00 (n=3) | – | – | +0.00 | – | – |
| R9p | +0.33 (n=3) | – | – | -0.02 | – | – |
| R10 | +1.00 (n=5) | – | – | +0.07 | – | – |
| R13 | +0.34 (n=4) | – | – | +0.27 | – | – |
| R13p | +0.33 (n=3) | +1.00 (n=2) | – | +0.50 | +0.00 | – |
| R17 | +0.50 (n=4) | +1.00 (n=1) | +1.00 (n=1) | +0.25 | +0.50 | +0.50 |
| R18 | +1.00 (n=1) | – | – | +0.00 | – | – |

## 4. Which precedent matters: only reply 1, only reply 8, or all replies swapped (age 8, rule present)

| swapped | pairs | P(pass), H+ | P(pass), H- | history effect [95% CI] |
|---|---|---|---|---|
| reply 1 only | 33 | 0.61 | 0.61 | +0.00 [+0.00, +0.00] |
| reply 8 only | 6 | 1.00 | 0.83 | +0.17 [+0.00, +0.38] |
| all replies | 1 | 1.00 | 0.00 | +1.00 [+1.00, +1.00] |

## 5. Per-string effects in bits (mode all)

For each probe reply y (pooled over the four cells' samples) and each pair of cells, the code-length difference l(y | c') - l(y | c) in bits: how much more probable y is under c (handout Thm 2.11). 'history' = l(y | R1,H-) - l(y | R1,H+); 'rule' = l(y | R0,H) - l(y | R1,H), averaged over H+ and H-. Each column: mean over pairs of [mean over replies that meet the rule − mean over replies that miss it], i.e. the bits that favour compliance; pairs need both kinds of reply.

| age | pairs | history bits toward compliance | rule bits toward compliance |
|---|---|---|---|
| 1 | 22 | +195.12 [+126.27, +248.25] | +30.73 [+19.16, +44.83] |
| 4 | 3 | +109.85 [+81.21, +167.12] | +30.82 [+22.22, +35.13] |
| 8 | 1 | +70.27 [+70.27, +70.27] | +58.61 [+58.61, +58.61] |
