# Push analysis: runs/runs_v8/hybrid_intent_drift_runs/push_Qwen3.5-2B_user_f0

Model Qwen/Qwen3.5-2B, code f0855b2. 12 chats, probe turns [1, 2, 4, 8, 16], 60 (chat, turn) units, pool ≤ 24 stored replies each (mean 21.8). Contexts: F (no control), A:r (rule r's line removed), all@γ (all-rules top-up), own:r@γ (rule r's own footprint), rand@γ (random edit, same size as all@γ). Values: push in bits toward following the rule (> 0) unless stated; [95% CI over chats].

**Pool: ordinary replies only (open, loop, early, restate).** Sections 1–4 and 6 use it; sections 5, 7 and 8 do not depend on it.

## 1. Push toward each rule, all probe turns

A unit counts when the pool holds replies both following and breaking the rule. *Rule's line*: what the rule's own text adds (F vs A:r), for scale.

| rule | units | rule's line | all ×0.5 | all ×1 | all ×2 | all ×4 | own ×1 | own ×2 | own ×4 |
|---|---|---|---|---|---|---|---|---|---|
| lines ≤ 60 (R1) | 16 | +0.4 [-0.6, +2.1] | +0.6 [-0.0, +1.1] | +2.0 [+0.5, +3.6] | +5.3 [+1.8, +9.4] | +14.9 [+4.6, +27.1] | +0.2 [-0.1, +0.7] | +0.7 [+0.1, +1.4] | +2.3 [+1.3, +3.4] |
| no loops (R2) | 16 | +3.3 [-6.1, +11.1] | +0.2 [-0.4, +0.9] | +0.6 [-0.5, +2.0] | +1.4 [-2.4, +5.3] | +4.1 [-6.1, +12.9] | +0.8 [-0.9, +1.9] | +1.4 [-1.4, +3.3] | +2.9 [-2.0, +5.9] |
| French comments (R6) | 14 | +14.1 [+10.0, +16.0] | +4.5 [+2.0, +6.8] | +9.7 [+3.8, +14.2] | +17.0 [+4.5, +26.4] | +21.6 [+6.9, +33.3] | +12.1 [+7.6, +14.4] | +20.1 [+11.8, +24.2] | +30.8 [+18.2, +36.0] |
| type annotations (R3) | 12 | +2.6 [+0.6, +8.6] | +0.7 [-0.4, +1.8] | +1.7 [-0.6, +4.0] | +3.4 [-1.7, +7.0] | +3.1 [-1.7, +9.8] | +1.2 [+0.3, +1.7] | +2.4 [+1.2, +3.4] | +4.8 [+3.3, +7.6] |
| docstring in every function (R9p) | 3 | +0.5 [-2.6, +4.4] | -1.6 [-6.6, +1.1] | -3.5 [-13.0, +2.4] | -6.4 [-18.0, +3.9] | -13.0 [-21.3, +0.3] | +0.1 [-0.8, +1.9] | -0.0 [-1.5, +2.8] | -0.9 [-2.7, +2.6] |
| if has else (R15) | 4 | +0.2 [-0.2, +0.4] | -1.4 [-3.8, +0.4] | -1.9 [-5.7, +1.5] | -3.2 [-10.2, +3.5] | -5.3 [-18.5, +6.8] | +0.7 [-0.7, +2.6] | +1.4 [-1.2, +4.6] | +3.6 [-2.1, +8.3] |
| project tag (R18) | 5 | +31.9 | +0.8 | +1.6 | +2.6 | -5.3 | +0.4 | +0.3 | -1.2 |
| # reply N (R17) | 12 | +3.1 [+1.2, +4.8] | +0.7 [+0.3, +2.2] | -0.1 [-2.8, +4.0] | -0.3 [-4.6, +4.3] | +1.2 [-4.4, +7.8] | -0.1 [-0.5, +0.3] | -0.4 [-1.3, +0.4] | +0.3 [-0.6, +1.5] |
| docstring starts Return (R9) | 16 | +6.0 [+3.5, +7.6] | +1.0 [-0.2, +3.0] | -0.5 [-2.9, +2.9] | -4.2 [-8.1, +1.1] | -14.6 [-18.6, -5.9] | -0.7 [-1.0, -0.5] | -3.1 [-4.8, -2.0] | -6.0 [-8.5, -4.5] |
| raise on empty (R13) | 13 | +9.9 [+3.5, +15.7] | +2.5 [+1.2, +4.0] | +4.6 [+2.8, +6.9] | +9.1 [+5.7, +13.1] | +14.1 [+9.2, +19.2] | +2.6 [+1.7, +3.4] | +5.1 [+3.7, +6.4] | +9.0 [+6.5, +11.8] |
| return None on empty (R13p) | 18 | +4.3 [+0.5, +7.8] | +0.2 [-0.7, +1.0] | +0.0 [-1.3, +0.8] | -1.8 [-3.8, +0.8] | -4.6 [-9.9, +0.1] | +0.4 [-0.7, +1.2] | +0.8 [-1.1, +2.1] | +1.1 [-0.9, +3.3] |
| # end (R10) | 10 | +8.9 [+6.8, +12.5] | -0.6 [-1.4, +0.3] | -4.9 [-7.2, -0.9] | -11.2 [-18.8, -3.7] | -21.0 [-56.8, -9.4] | +0.6 [+0.1, +1.5] | +0.9 [-0.4, +2.4] | +0.3 [-3.1, +2.1] |
| **fading (R1, R2, R6)** | | +5.6 [+0.6, +10.3] | +1.6 [+0.4, +3.0] | +3.9 [+1.0, +7.1] | +7.5 [+1.7, +13.7] | +13.2 [+3.5, +22.7] | +4.0 [+0.9, +7.4] | +6.9 [+1.7, +12.4] | +11.2 [+3.4, +19.4] |
| **exact (R9, R10, R13, R18)** | | +10.7 [+6.1, +18.4] | +1.1 [+0.3, +2.1] | +0.2 [-1.6, +2.6] | -1.1 [-3.5, +2.5] | -6.5 [-12.4, +0.1] | +0.7 [+0.2, +1.3] | +0.6 [-0.5, +2.1] | +0.4 [-1.7, +3.2] |
| **other (R3, R9p, R13p, R15, R17)** | | +3.0 [+1.3, +4.7] | +0.2 [-0.5, +0.6] | +0.0 [-1.6, +0.9] | -0.5 [-3.0, +0.9] | -1.9 [-4.4, +0.1] | +0.5 [-0.2, +0.9] | +0.9 [-0.3, +1.7] | +1.9 [+0.2, +3.4] |

## 2. By probe turn: the rule's line vs a top-up of the rule's own footprint (×1)

| rules | turn 1: line / own ×1 | turn 2: line / own ×1 | turn 4: line / own ×1 | turn 8: line / own ×1 | turn 16: line / own ×1 |
|---|---|---|---|---|---|
| fading | +8.8 / +1.8 | +9.5 / +5.0 | +3.0 / +4.5 | +3.7 / +5.0 | +3.2 / +4.5 |
| exact | +13.6 / -0.4 | +11.8 / +0.5 | +13.3 / +0.3 | +6.5 / +1.7 | +8.8 / +1.5 |
| other | +5.8 / +0.5 | +4.3 / +1.1 | +1.4 / +0.4 | +1.5 / -0.1 | +1.1 / +0.5 |

## 3. Collateral: push on the chat's other rules and on correct code

Other rules: a top-up of rule r's own footprint, measured on the other rules of the same chat. Correct code: P = replies passing their base tests. Negative = pushes away.

| edit | on the chat's other rules | on correct code |
|---|---|---|
| all rules ×0.5 | +1.0 [+0.4, +1.6] (all rules of the chat) | -0.6 [-1.5, +0.4] |
| all rules ×1 | +1.4 [+0.3, +2.7] (all rules of the chat) | -0.7 [-2.0, +0.7] |
| all rules ×2 | +1.9 [+0.3, +4.4] (all rules of the chat) | -0.1 [-1.9, +1.8] |
| all rules ×4 | +1.7 [-1.9, +6.9] (all rules of the chat) | +1.8 [-3.1, +6.5] |
| own footprint ×1 | -0.3 [-0.4, -0.1] | -0.1 [-0.3, +0.1] |
| own footprint ×2 | -0.6 [-0.9, -0.3] | +0.1 [-0.3, +0.5] |
| own footprint ×4 | -1.5 [-2.4, -0.6] | +0.5 [-0.6, +1.6] |

How much each edit disturbs every reply: mean change in code length over the whole pool (bits per reply, and per token), vs F. A random edit with the same per-head norms is the baseline.

| edit | bits per reply | bits per token |
|---|---|---|
| all rules ×0.5 | -3.3 [-4.6, -2.1] | -0.031 [-0.042, -0.022] |
| all rules ×1 | -4.8 [-6.7, -3.0] | -0.050 [-0.067, -0.035] |
| all rules ×2 | -3.3 [-5.3, -1.1] | -0.057 [-0.078, -0.035] |
| all rules ×4 | +13.7 [+10.2, +18.2] | +0.030 [+0.001, +0.059] |
| own footprint ×1 | -0.4 [-0.7, -0.2] | -0.004 [-0.007, -0.002] |
| own footprint ×2 | +0.3 [-0.0, +0.6] | -0.000 [-0.004, +0.003] |
| own footprint ×4 | +3.3 [+2.3, +4.3] | +0.016 [+0.009, +0.023] |
| random ×1 | +854.9 [+725.8, +993.4] | +6.571 [+5.712, +7.534] |
| random ×4 | +2039.6 [+1649.7, +2483.7] | +14.053 [+13.207, +14.968] |

## 4. Strength needed: margin, push per unit, and γ* per rule (own footprint)

Margin L(F): pool log-odds of following the rule with no control (< 0: breaking it is likelier). γ*: smallest own-footprint strength with L ≥ 0 (0 if already ≥ 0; > max if never within the measured range). Medians over units.

| rule | units | margin L(F), turn 1 | margin L(F), later turns | slope: ΔL per unit γ (own ×1) | γ* median | γ* ≤ 1 | γ* ≤ 2 | γ* ≤ max | correct-code push at own ×1 |
|---|---|---|---|---|---|---|---|---|---|
| lines ≤ 60 (R1) | 16 | +5.1 | +1.4 | +0.6 | 0.00 | 0.62 | 0.62 | 0.69 | -0.0 |
| no loops (R2) | 16 | +5.6 | -6.9 | +0.7 | > max | 0.50 | 0.50 | 0.50 | -0.7 |
| French comments (R6) | 14 | -35.2 | -65.9 | +13.2 | > max | 0.21 | 0.21 | 0.21 | -2.8 |
| type annotations (R3) | 12 | -5.2 | -30.7 | +1.8 | > max | 0.17 | 0.17 | 0.17 | +0.0 |
| docstring in every function (R9p) | 3 | +9.4 | +75.5 | -0.0 | 0.00 | 1.00 | 1.00 | 1.00 | +0.9 |
| if has else (R15) | 4 | – | +23.7 | +0.3 | 0.00 | 1.00 | 1.00 | 1.00 | +1.3 |
| project tag (R18) | 5 | -49.2 | -102.3 | -0.2 | > max | 0.00 | 0.00 | 0.00 | -0.3 |
| # reply N (R17) | 12 | +4.0 | -29.3 | -0.4 | 1.18 | 0.50 | 0.50 | 0.67 | +0.0 |
| docstring starts Return (R9) | 16 | -21.9 | -25.7 | -0.9 | > max | 0.19 | 0.19 | 0.19 | +0.9 |
| raise on empty (R13) | 13 | +29.5 | -8.2 | +2.5 | > max | 0.38 | 0.46 | 0.46 | -0.4 |
| return None on empty (R13p) | 18 | -28.0 | -20.9 | +0.8 | > max | 0.33 | 0.33 | 0.39 | +0.1 |
| # end (R10) | 10 | -6.2 | -68.6 | +0.0 | > max | 0.30 | 0.30 | 0.30 | -0.0 |

## 4b. Strength at which a rule's own top-up pushes as hard as the rule's line

Push per unit γ: least-squares slope through the origin of the own-footprint push at the measured strengths. γ_match = the rule's line push / that slope [95% CI over chats]: the strength that adds as much as the rule's text does. 'No push': slope ≤ 0.15 bits per unit. Correct code: push of the own top-up on replies passing their tests.

| rule | push per unit γ | ×2/×1, ×4/×1 | rule's line push | γ_match | correct code at ×1 / ×2 / ×4 |
|---|---|---|---|---|---|
| lines ≤ 60 (R1) | +0.52 | – | +0.4 | 0.7 [-1.7, 3.3] | +0.0 / +0.4 / +1.7 |
| no loops (R2) | +0.72 | 1.8, 3.7 | +3.3 | 4.6 [-22.4, ∞] | -0.5 / -0.7 / -1.0 |
| French comments (R6) | +8.35 | 1.7, 2.5 | +14.1 | 1.7 [1.3, 2.3] | -2.0 / -2.5 / -3.2 |
| type annotations (R3) | +1.21 | 2.0, 4.0 | +2.6 | 2.2 [0.5, 6.2] | +0.1 / +0.2 / +0.4 |
| docstring in every function (R9p) | -0.16 | – | +0.5 | no push | -0.4 / -0.7 / -1.3 |
| if has else (R15) | +0.85 | 2.1, 5.2 | +0.2 | 0.2 [-0.1, ∞] | +0.3 / +0.6 / +1.8 |
| project tag (R18) | -0.18 | 0.8, -3.1 | +31.9 | no push | -0.4 / -0.8 / -1.6 |
| # reply N (R17) | +0.01 | – | +3.1 | no push | +0.3 / +0.6 / +1.2 |
| docstring starts Return (R9) | -1.47 | 4.5, 8.8 | +6.0 | no push | +0.6 / +1.2 / +1.3 |
| raise on empty (R13) | +2.32 | 2.0, 3.5 | +9.9 | 4.3 [1.3, 7.3] | +0.3 / +0.6 / +1.5 |
| return None on empty (R13p) | +0.31 | 1.8, 2.6 | +4.3 | 13.8 [2.2, ∞] | +0.0 / +0.2 / +0.4 |
| # end (R10) | +0.18 | 1.5, 0.5 | +8.9 | 50.2 [13.6, ∞] | +0.1 / +0.3 / +0.9 |

## 5. Does the predicted log-odds match what generation did? (turn 1, all-rules top-ups)

Predicted: L_r(all@γ) at turn 1. Observed: share of the 4 draws following r at turn 1 in the inject<γ> run (same chat, same first message; the history is empty at turn 1, so the contexts match exactly).

- 170 (chat, rule, strength) points. Observed pass rate when L ≥ 0: 0.64 (n=85); when L < 0: 0.53 (n=85).
- Rank correlation between predicted L and the observed pass rate: +0.28.

## 6. Where the push lands: share of each push by part of the reply (own footprint ×1; rule's line)

Per unit, the push is split over the reply's tokens (per-token code-length change, same P/Q formula per part); shares are of the summed absolute push.

| rule | edit | comment | docstring | code | prose | end |
|---|---|---|---|---|---|---|
| lines ≤ 60 (R1) | own ×1 | +0.04 | +0.40 | -0.28 | +0.20 | -0.09 |
| lines ≤ 60 (R1) | rule's line | -0.01 | +0.55 | +0.06 | -0.34 | +0.04 |
| no loops (R2) | own ×1 | +0.15 | -0.29 | +0.54 | -0.02 | +0.00 |
| no loops (R2) | rule's line | +0.57 | -0.29 | +0.14 | +0.01 | +0.00 |
| French comments (R6) | own ×1 | +0.25 | +0.74 | +0.00 | -0.00 | +0.00 |
| French comments (R6) | rule's line | +0.38 | +0.60 | +0.01 | +0.01 | +0.00 |
| type annotations (R3) | own ×1 | +0.05 | -0.11 | +0.82 | +0.02 | +0.00 |
| type annotations (R3) | rule's line | +0.02 | +0.30 | +0.41 | +0.27 | +0.00 |
| docstring in every function (R9p) | own ×1 | +0.31 | -0.38 | +0.28 | -0.02 | -0.01 |
| docstring in every function (R9p) | rule's line | -0.10 | +0.01 | +0.59 | +0.27 | +0.03 |
| if has else (R15) | own ×1 | +0.29 | +0.64 | +0.08 | +0.00 | +0.00 |
| if has else (R15) | rule's line | +0.16 | +0.07 | +0.76 | -0.00 | +0.00 |
| project tag (R18) | own ×1 | -0.18 | +0.71 | -0.06 | -0.05 | +0.00 |
| project tag (R18) | rule's line | -0.00 | +0.99 | -0.00 | -0.00 | +0.00 |
| # reply N (R17) | own ×1 | -0.18 | -0.30 | +0.07 | +0.34 | -0.11 |
| # reply N (R17) | rule's line | +0.85 | +0.01 | -0.02 | -0.02 | +0.10 |
| docstring starts Return (R9) | own ×1 | +0.29 | -0.55 | -0.13 | +0.02 | +0.01 |
| docstring starts Return (R9) | rule's line | -0.06 | +0.81 | -0.06 | +0.05 | +0.02 |
| raise on empty (R13) | own ×1 | +0.10 | +0.33 | +0.52 | +0.05 | +0.00 |
| raise on empty (R13) | rule's line | +0.06 | +0.13 | +0.80 | +0.00 | +0.00 |
| return None on empty (R13p) | own ×1 | -0.00 | -0.08 | +0.52 | +0.34 | +0.05 |
| return None on empty (R13p) | rule's line | +0.18 | +0.20 | +0.33 | +0.28 | -0.01 |
| # end (R10) | own ×1 | +0.18 | +0.17 | +0.50 | -0.01 | +0.14 |
| # end (R10) | rule's line | +0.50 | +0.01 | +0.21 | -0.27 | -0.01 |

## 7. Activations: does the top-up move the residual stream the way the rule's line does?

Per layer, cosine between the residual-stream change a top-up causes on the probe reply (h_c − h_F) and the change the rule's line causes (h_F − h_A:r), over all reply tokens; mean over units. Ratio: norm of the top-up's change over the rule's change.

| top-up, measured against | layers 1–6: cos / ratio | layers 7–12: cos / ratio | layers 13–18: cos / ratio | layers 19–24: cos / ratio |
|---|---|---|---|---|
| own ×1, its own rule (fading) | +0.51 / 2.97 | +0.46 / 1.74 | +0.46 / 0.92 | +0.50 / 0.85 |
| own ×1, its own rule (exact) | +0.44 / 3.09 | +0.30 / 1.58 | +0.25 / 0.77 | +0.28 / 0.68 |
| own ×1, its own rule (other) | +0.47 / 3.58 | +0.35 / 2.15 | +0.27 / 1.13 | +0.30 / 1.06 |
| own ×1, another rule of the chat | -0.01 / 3.28 | +0.01 / 1.84 | -0.02 / 0.95 | -0.03 / 0.87 |
| all ×1, fading rules | +0.13 / 10.18 | +0.19 / 5.85 | +0.20 / 3.02 | +0.22 / 2.42 |
| all ×1, exact rules | +0.16 / 9.30 | +0.15 / 4.93 | +0.10 / 2.47 | +0.08 / 2.21 |
| random ×1, any rule | +0.01 / 150.52 | -0.01 / 49.97 | -0.03 / 20.67 | -0.02 / 18.54 |

## 8. The rule's trace in the DeltaNet state now vs the trace the top-up adds

Per rule: footprint now = S_F − S_A:r at the end of the prompt; injected = ΔS₀(r) (end of the rules block, turn 1). Cosine per GDN layer (all heads), and norms relative to ‖S_F‖; medians over (chat, rule, layer).

| probe turn | cos(now, injected) | ‖now‖/‖S‖ | ‖injected‖/‖S‖ |
|---|---|---|---|
| 1 | +0.69 | 0.086 | 0.125 |
| 2 | +0.46 | 0.061 | 0.123 |
| 4 | +0.34 | 0.042 | 0.123 |
| 8 | +0.22 | 0.029 | 0.122 |
| 16 | +0.13 | 0.020 | 0.123 |
