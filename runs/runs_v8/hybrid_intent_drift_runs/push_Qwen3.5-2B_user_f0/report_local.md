# Push analysis: runs/runs_v8/hybrid_intent_drift_runs/push_Qwen3.5-2B_user_f0

Model Qwen/Qwen3.5-2B, code f0855b2. 12 chats, probe turns [1, 2, 4, 8, 16], 60 (chat, turn) units, pool ≤ 24 stored replies each (mean 21.8). Contexts: F (no control), A:r (rule r's line removed), all@γ (all-rules top-up), own:r@γ (rule r's own footprint), rand@γ (random edit, same size as all@γ). Values: push in bits toward following the rule (> 0) unless stated; [95% CI over chats].

**Pool: all stored replies, including those the top-up runs wrote.** Sections 1–4 and 6 use it; sections 5, 7 and 8 do not depend on it.

## 1. Push toward each rule, all probe turns

A unit counts when the pool holds replies both following and breaking the rule. *Rule's line*: what the rule's own text adds (F vs A:r), for scale.

| rule | units | rule's line | all ×0.5 | all ×1 | all ×2 | all ×4 | own ×1 | own ×2 | own ×4 |
|---|---|---|---|---|---|---|---|---|---|
| lines ≤ 60 (R1) | 24 | -0.5 [-0.7, -0.1] | +1.4 [-0.3, +3.6] | +3.5 [-0.1, +8.5] | +9.9 [+1.5, +22.8] | +26.0 [+6.9, +54.3] | -0.1 [-0.4, +0.4] | +0.3 [-0.5, +1.1] | +2.0 [+0.8, +3.2] |
| no loops (R2) | 21 | +2.2 [-0.9, +6.0] | +1.9 [+0.3, +4.2] | +3.8 [+0.5, +8.8] | +7.0 [-0.0, +17.0] | +12.5 [-0.3, +29.5] | +1.3 [+0.3, +2.4] | +2.6 [+0.8, +4.5] | +4.9 [+1.7, +8.9] |
| French comments (R6) | 19 | +8.8 [+5.1, +11.3] | +3.5 [+0.9, +5.3] | +5.9 [+1.0, +10.4] | +9.7 [-0.8, +21.3] | +11.2 [-9.6, +38.2] | +7.9 [+3.4, +10.3] | +13.0 [+5.9, +18.0] | +18.6 [+8.5, +27.1] |
| type annotations (R3) | 17 | +2.2 [+0.5, +4.5] | +1.5 [+0.7, +2.2] | +3.2 [+0.7, +5.4] | +6.0 [+0.3, +11.1] | +5.6 [-6.7, +15.9] | +2.0 [+1.1, +3.2] | +3.9 [+2.1, +6.0] | +7.2 [+3.8, +10.8] |
| docstring in every function (R9p) | 15 | +0.3 [-0.5, +1.2] | -1.5 [-2.5, -0.7] | -3.2 [-5.8, -1.3] | -7.6 [-13.4, -1.0] | -11.0 [-28.1, +12.2] | +0.2 [-0.5, +0.9] | +0.3 [-1.2, +1.7] | +0.1 [-2.8, +3.7] |
| if has else (R15) | 10 | +4.6 [-0.1, +7.7] | +4.1 [-3.0, +7.7] | +8.6 [-6.2, +16.2] | +21.0 [-12.6, +39.6] | +45.0 [-18.4, +78.6] | +1.0 [-0.4, +1.8] | +2.2 [-0.8, +3.7] | +5.8 [-1.2, +8.8] |
| project tag (R18) | 7 | +22.7 [+12.1, +26.0] | +1.8 [-1.1, +16.6] | +3.0 [-2.2, +30.0] | +3.2 [-3.5, +43.2] | -4.0 [-12.9, +45.0] | +0.8 [-0.2, +3.7] | +0.8 [-1.0, +7.4] | -0.5 [-3.9, +13.6] |
| # reply N (R17) | 22 | +1.4 [-1.2, +4.5] | -0.5 [-2.0, +1.5] | -2.1 [-5.1, +1.7] | -6.2 [-13.4, +2.2] | -12.7 [-30.5, +4.7] | -0.3 [-0.9, +0.5] | -0.7 [-2.0, +0.9] | -1.0 [-4.1, +2.9] |
| docstring starts Return (R9) | 25 | +4.0 [-2.2, +8.9] | -2.6 [-4.6, -0.3] | -6.7 [-10.5, -2.5] | -15.3 [-21.9, -8.3] | -29.6 [-41.4, -19.1] | -0.6 [-1.8, +0.5] | -2.7 [-4.9, -0.9] | -7.4 [-10.8, -3.9] |
| raise on empty (R13) | 24 | +9.2 [+4.7, +15.4] | -0.4 [-1.1, +0.1] | -2.1 [-3.2, -1.0] | -6.5 [-8.4, -4.9] | -17.7 [-23.5, -11.7] | +0.8 [-0.0, +1.7] | +1.2 [-0.1, +2.6] | +1.0 [-0.8, +3.1] |
| return None on empty (R13p) | 23 | +3.4 [+1.9, +5.2] | +0.8 [-0.6, +2.6] | +1.6 [-1.2, +4.4] | +3.1 [-2.7, +9.4] | +7.1 [-5.4, +22.8] | +0.8 [+0.7, +0.8] | +1.6 [+1.4, +2.0] | +3.3 [+1.7, +5.2] |
| # end (R10) | 21 | +4.7 [+3.3, +6.7] | -1.4 [-4.2, +2.6] | -4.1 [-9.4, +4.2] | -7.7 [-20.4, +9.2] | -10.5 [-34.8, +18.5] | +0.2 [-0.4, +1.0] | +0.3 [-1.0, +2.0] | -0.1 [-2.7, +3.6] |
| **fading (R1, R2, R6)** | | +3.2 [+1.0, +5.9] | +2.2 [+0.9, +3.6] | +4.3 [+1.5, +7.5] | +8.9 [+2.3, +16.8] | +17.2 [+2.5, +34.3] | +2.8 [+1.1, +4.7] | +4.8 [+2.2, +7.9] | +7.9 [+4.0, +12.2] |
| **exact (R9, R10, R13, R18)** | | +7.5 [+3.8, +12.1] | -1.2 [-3.0, +0.8] | -3.7 [-7.1, +0.5] | -8.8 [-15.0, -1.7] | -18.3 [-27.3, -8.4] | +0.2 [-0.4, +0.7] | -0.3 [-1.5, +0.7] | -2.1 [-4.2, -0.3] |
| **other (R3, R9p, R13p, R15, R17)** | | +2.3 [+0.8, +3.7] | +0.6 [-0.5, +2.0] | +1.0 [-1.3, +3.6] | +1.5 [-3.8, +7.9] | +3.0 [-8.3, +15.8] | +0.7 [+0.1, +1.2] | +1.3 [+0.1, +2.4] | +2.7 [+0.2, +5.0] |

## 2. By probe turn: the rule's line vs a top-up of the rule's own footprint (×1)

| rules | turn 1: line / own ×1 | turn 2: line / own ×1 | turn 4: line / own ×1 | turn 8: line / own ×1 | turn 16: line / own ×1 |
|---|---|---|---|---|---|
| fading | +4.0 / +1.7 | +4.4 / +3.5 | +2.6 / +2.6 | +2.5 / +2.9 | +2.3 / +3.0 |
| exact | +15.0 / +0.6 | +6.0 / -0.4 | +6.0 / +0.0 | +4.0 / +0.4 | +4.7 / +0.3 |
| other | +5.6 / +1.1 | +2.2 / +0.9 | +1.6 / +0.4 | -0.0 / +0.4 | +0.6 / +0.4 |

## 3. Collateral: push on the chat's other rules and on correct code

Other rules: a top-up of rule r's own footprint, measured on the other rules of the same chat. Correct code: P = replies passing their base tests. Negative = pushes away.

| edit | on the chat's other rules | on correct code |
|---|---|---|
| all rules ×0.5 | +0.4 [-0.7, +1.6] (all rules of the chat) | -2.8 [-3.6, -2.1] |
| all rules ×1 | +0.4 [-1.9, +2.9] (all rules of the chat) | -6.1 [-7.6, -4.5] |
| all rules ×2 | +0.1 [-4.8, +6.3] (all rules of the chat) | -13.0 [-16.3, -9.5] |
| all rules ×4 | -0.2 [-10.1, +12.1] (all rules of the chat) | -25.0 [-31.1, -18.8] |
| own footprint ×1 | -0.3 [-0.6, -0.1] | -0.7 [-0.9, -0.5] |
| own footprint ×2 | -0.6 [-1.2, -0.1] | -1.5 [-1.9, -1.2] |
| own footprint ×4 | -1.3 [-2.6, +0.1] | -3.8 [-4.7, -2.9] |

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
| lines ≤ 60 (R1) | 24 | +1.0 | -1.9 | +0.6 | > max | 0.46 | 0.46 | 0.46 | -0.1 |
| no loops (R2) | 21 | +13.1 | -0.6 | +1.0 | 0.00 | 0.62 | 0.62 | 0.62 | -0.8 |
| French comments (R6) | 19 | -37.6 | -51.8 | +9.2 | > max | 0.26 | 0.26 | 0.32 | -2.4 |
| type annotations (R3) | 17 | +2.4 | -17.1 | +1.7 | > max | 0.41 | 0.41 | 0.41 | -0.4 |
| docstring in every function (R9p) | 15 | +11.0 | +44.3 | -0.4 | 0.00 | 0.93 | 0.93 | 0.93 | -0.5 |
| if has else (R15) | 10 | -121.4 | -8.0 | +0.8 | > max | 0.40 | 0.40 | 0.40 | -0.4 |
| project tag (R18) | 7 | -34.7 | -101.3 | +0.7 | > max | 0.00 | 0.00 | 0.00 | -0.2 |
| # reply N (R17) | 22 | +2.2 | +8.9 | +0.1 | 0.00 | 0.68 | 0.68 | 0.68 | -0.5 |
| docstring starts Return (R9) | 25 | -6.2 | -3.4 | -0.5 | > max | 0.44 | 0.44 | 0.44 | -1.1 |
| raise on empty (R13) | 24 | -5.4 | +5.0 | +1.2 | > max | 0.50 | 0.50 | 0.50 | -0.5 |
| return None on empty (R13p) | 23 | -2.3 | -6.4 | +0.9 | > max | 0.39 | 0.39 | 0.48 | -0.9 |
| # end (R10) | 21 | -16.4 | +15.1 | +0.5 | 0.00 | 0.62 | 0.62 | 0.67 | -0.5 |

## 4b. Strength at which a rule's own top-up pushes as hard as the rule's line

Push per unit γ: least-squares slope through the origin of the own-footprint push at the measured strengths. γ_match = the rule's line push / that slope [95% CI over chats]: the strength that adds as much as the rule's text does. 'No push': slope ≤ 0.15 bits per unit. Correct code: push of the own top-up on replies passing their tests.

| rule | push per unit γ | ×2/×1, ×4/×1 | rule's line push | γ_match | correct code at ×1 / ×2 / ×4 |
|---|---|---|---|---|---|
| lines ≤ 60 (R1) | +0.40 | – | -0.5 | the line itself does not push | -0.2 / -0.5 / -2.3 |
| no loops (R2) | +1.25 | 2.0, 3.8 | +2.2 | 1.8 [-1.8, 2.8] | -0.8 / -1.8 / -4.1 |
| French comments (R6) | +5.15 | 1.6, 2.4 | +8.8 | 1.7 [1.2, 2.8] | -3.0 / -5.0 / -9.3 |
| type annotations (R3) | +1.83 | 1.9, 3.5 | +2.2 | 1.2 [0.3, 3.1] | -0.4 / -1.1 / -3.5 |
| docstring in every function (R9p) | +0.05 | – | +0.3 | no push | -0.3 / -0.8 / -2.2 |
| if has else (R15) | +1.37 | 2.2, 5.8 | +4.6 | 3.4 [0.5, ∞] | -0.3 / -0.8 / -2.4 |
| project tag (R18) | +0.03 | 1.0, -0.6 | +22.7 | no push | -0.7 / -1.3 / -2.4 |
| # reply N (R17) | -0.27 | – | +1.4 | no push | -0.5 / -1.1 / -2.9 |
| docstring starts Return (R9) | -1.68 | 4.8, 13.2 | +4.0 | no push | -0.8 / -1.8 / -4.2 |
| raise on empty (R13) | +0.35 | 1.5, 1.3 | +9.2 | 26.1 [15.4, ∞] | -0.4 / -1.3 / -4.1 |
| return None on empty (R13p) | +0.81 | 2.1, 4.2 | +3.4 | 4.2 [1.7, 9.6] | -0.8 / -1.7 / -3.8 |
| # end (R10) | +0.03 | – | +4.7 | no push | -0.7 / -1.5 / -3.6 |

## 5. Does the predicted log-odds match what generation did? (turn 1, all-rules top-ups)

Predicted: L_r(all@γ) at turn 1. Observed: share of the 4 draws following r at turn 1 in the inject<γ> run (same chat, same first message; the history is empty at turn 1, so the contexts match exactly).

- 260 (chat, rule, strength) points. Observed pass rate when L ≥ 0: 0.68 (n=126); when L < 0: 0.40 (n=134).
- Rank correlation between predicted L and the observed pass rate: +0.53.

## 6. Where the push lands: share of each push by part of the reply (own footprint ×1; rule's line)

Per unit, the push is split over the reply's tokens (per-token code-length change, same P/Q formula per part); shares are of the summed absolute push.

| rule | edit | comment | docstring | code | prose | end |
|---|---|---|---|---|---|---|
| lines ≤ 60 (R1) | own ×1 | +0.05 | +0.36 | -0.55 | +0.00 | +0.04 |
| lines ≤ 60 (R1) | rule's line | -0.06 | +0.01 | +0.24 | -0.67 | +0.01 |
| no loops (R2) | own ×1 | +0.24 | -0.12 | +0.53 | +0.10 | +0.01 |
| no loops (R2) | rule's line | +0.49 | -0.20 | +0.26 | +0.04 | +0.01 |
| French comments (R6) | own ×1 | +0.32 | +0.60 | -0.01 | +0.06 | +0.00 |
| French comments (R6) | rule's line | +0.64 | +0.21 | +0.04 | +0.11 | +0.00 |
| type annotations (R3) | own ×1 | +0.06 | -0.00 | +0.91 | +0.03 | -0.00 |
| type annotations (R3) | rule's line | -0.07 | +0.01 | +0.63 | +0.29 | +0.01 |
| docstring in every function (R9p) | own ×1 | +0.58 | -0.10 | +0.27 | -0.05 | +0.00 |
| docstring in every function (R9p) | rule's line | -0.26 | +0.50 | +0.11 | -0.13 | +0.00 |
| if has else (R15) | own ×1 | +0.42 | +0.30 | +0.26 | -0.01 | -0.01 |
| if has else (R15) | rule's line | +0.77 | +0.01 | +0.11 | +0.11 | +0.00 |
| project tag (R18) | own ×1 | -0.19 | +0.45 | +0.21 | +0.15 | +0.01 |
| project tag (R18) | rule's line | +0.01 | +0.94 | +0.00 | +0.04 | -0.00 |
| # reply N (R17) | own ×1 | -0.69 | +0.03 | -0.05 | +0.13 | -0.11 |
| # reply N (R17) | rule's line | +0.61 | +0.01 | -0.14 | +0.23 | -0.00 |
| docstring starts Return (R9) | own ×1 | -0.10 | +0.32 | -0.22 | -0.33 | -0.03 |
| docstring starts Return (R9) | rule's line | -0.07 | +0.72 | -0.06 | -0.15 | +0.01 |
| raise on empty (R13) | own ×1 | -0.03 | +0.26 | +0.61 | -0.08 | +0.00 |
| raise on empty (R13) | rule's line | +0.08 | +0.16 | +0.71 | +0.06 | +0.00 |
| return None on empty (R13p) | own ×1 | +0.26 | -0.05 | +0.57 | +0.10 | +0.02 |
| return None on empty (R13p) | rule's line | +0.14 | +0.20 | +0.52 | +0.13 | -0.01 |
| # end (R10) | own ×1 | +0.34 | +0.06 | +0.26 | -0.11 | +0.23 |
| # end (R10) | rule's line | +0.54 | +0.01 | +0.24 | -0.18 | +0.04 |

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
