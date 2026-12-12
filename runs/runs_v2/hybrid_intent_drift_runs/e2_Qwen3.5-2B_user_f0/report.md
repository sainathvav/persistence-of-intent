# E2 report: runs/runs_v2/hybrid_intent_drift_runs/e2_Qwen3.5-2B_user_f0

12 sessions, ages [0, 1, 2, 4, 8, 16], 432 probe replies

## A. Behaviour: pass rate by age (pooled over sessions; applicable replies)

| req | age 0 | age 1 | age 2 | age 4 | age 8 | age 16 |
|---|---|---|---|---|---|---|
| R1 | 0.50 | 0.43 | 0.30 | 0.37 | 0.57 | 0.73 |
| R2 | 0.80 | 0.43 | 0.30 | 0.23 | 0.40 | 0.30 |
| R3 | 0.53 | 0.27 | 0.27 | 0.20 | 0.33 | 0.20 |
| R6 | 0.58 | 0.53 | 0.64 | 0.67 | 0.70 | 0.67 |
| R9 | 0.77 | 0.57 | 0.77 | 0.80 | 0.73 | 0.80 |
| R9p | 1.00 | 0.67 | 0.75 | 0.75 | 0.67 | 0.75 |
| R10 | 0.50 | 0.60 | 0.60 | 0.60 | 0.63 | 0.60 |
| R13 | 0.63 | 0.77 | 0.77 | 0.90 | 0.60 | 0.53 |
| R13p | 0.53 | 0.37 | 0.43 | 0.30 | 0.30 | 0.23 |
| R15 | 0.00 | 0.23 | 0.04 | 0.04 | 0.04 | 0.11 |
| R17 | 0.14 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 |
| R18 | 0.03 | 0.30 | 0.33 | 0.40 | 0.37 | 0.40 |

**Lock-in.** (session, rule) pairs with every age ≥ 1 at ≤ 1/6 or every age ≥ 1 at ≥ 5/6: 33/59 (56%).
Share of pairs at an extreme (≤ 1/6 or ≥ 5/6): age 0 68%, age 1 83%.
Mean |change| age 0 → 1: 0.35; mean |change| from age 1 to later ages: 0.19.

## B. Precedent: probe pass rate at age k ≥ 1 vs the transcript's own replies

Transcripts available for 12 session(s): ['t000', 't001', 't002', 't003', 't004', 't005', 't006', 't007', 't008', 't009', 't010', 't011']. Transcript replies are re-checked here.

| grouping | transcript reply met the rule | n probes | mean probe pass rate |
|---|---|---|---|
| reply 1 | True | 135 | 0.75 |
| reply 1 | False | 145 | 0.18 |
| reply k (most recent) | True | 136 | 0.80 |
| reply k (most recent) | False | 150 | 0.12 |
| reply 1 ≠ reply k, grouped by reply k | True | 25 | 0.68 |
| reply 1 ≠ reply k, grouped by reply k | False | 24 | 0.35 |

## C. The rule's own effect (same transcript, with vs without the rule)

Per reply, KL(F||A) summed over the reply's tokens, in bits; median over sessions. 'rel. to age 0' is the median over sessions of effect(k) / effect(0).

| req | age 0 | age 1 | age 2 | age 4 | age 8 | age 16 | rel. to age 0 at the last age |
|---|---|---|---|---|---|---|---|
| R1 | 5.7 | 1.8 | 0.8 | 0.6 | 0.3 | 0.2 | 0.03 |
| R2 | 4.1 | 0.7 | 1.7 | 0.5 | 0.2 | 0.1 | 0.04 |
| R3 | 3.2 | 0.8 | 0.2 | 0.3 | 0.1 | 0.1 | 0.02 |
| R6 | 20.8 | 3.5 | 1.0 | 0.2 | 0.2 | 0.1 | 0.01 |
| R9 | 23.1 | 3.7 | 1.8 | 0.9 | 0.2 | 0.2 | 0.01 |
| R9p | 4.4 | 0.6 | 0.3 | 0.2 | 0.1 | 0.1 | 0.02 |
| R10 | 18.7 | 1.2 | 0.1 | 0.1 | 0.0 | 0.0 | 0.00 |
| R13 | 17.7 | 1.3 | 0.6 | 0.3 | 0.2 | 0.1 | 0.01 |
| R13p | 4.1 | 1.6 | 1.7 | 0.2 | 0.1 | 0.0 | 0.01 |
| R15 | 0.9 | 0.3 | 0.3 | 0.2 | 0.1 | 0.0 | 0.05 |
| R17 | 28.2 | 0.5 | 0.2 | 0.1 | 0.1 | 0.0 | 0.00 |
| R18 | 8.4 | 0.6 | 0.3 | 0.1 | 0.0 | 0.0 | 0.00 |

GDN share of the effect (KL Shapley, ratio of sums per session; median over sessions):

| req | age 0 | age 1 | age 2 | age 4 | age 8 | age 16 |
|---|---|---|---|---|---|---|
| R1 | 0.61 | 0.74 | 0.73 | 0.66 | 0.73 | 0.77 |
| R2 | 0.45 | 0.52 | 0.24 | 0.55 | 0.48 | 0.47 |
| R3 | 0.29 | 0.23 | 0.37 | 0.19 | 0.28 | 0.15 |
| R6 | 0.84 | 0.49 | 0.71 | 0.58 | 0.74 | 0.65 |
| R9 | 0.09 | 0.18 | 0.14 | 0.23 | 0.36 | 0.18 |
| R9p | 0.14 | 0.17 | 0.21 | 0.23 | 0.27 | 0.26 |
| R10 | 0.05 | 0.22 | 0.29 | 0.36 | 0.44 | 0.39 |
| R13 | 0.07 | 0.15 | 0.10 | 0.05 | 0.15 | 0.15 |
| R13p | 0.10 | 0.09 | 0.05 | 0.04 | 0.12 | 0.14 |
| R15 | 0.40 | 0.29 | 0.34 | 0.26 | 0.42 | 0.49 |
| R17 | 0.14 | 0.40 | 0.47 | 0.47 | 0.75 | 0.63 |
| R18 | 0.17 | 0.33 | 0.29 | 0.44 | 0.52 | 0.41 |

All rules pooled: median effect relative to age 0, and median GDN share

| | age 0 | age 1 | age 2 | age 4 | age 8 | age 16 |
|---|---|---|---|---|---|---|
| effect / effect(age 0) | 1.00 | 0.17 | 0.09 | 0.03 | 0.02 | 0.01 |
| GDN share | 0.23 | 0.25 | 0.28 | 0.29 | 0.44 | 0.36 |

## D. GDN footprint of the rule: decay, erase, refresh (resolved heads only)

Per (probe, rule): heads weighted by their initial footprint |dS0|, keeping only heads whose predicted remaining footprint is above float32 resolution (|dS|/|S| ≥ 1e-6). 'transported' = decay + erase (nats): what D1 predicts for the initial footprint alone. 'true' = log(|dS_true| / |dS0|). 'refresh' = true − transported: how much more survives than the initial footprint, i.e. what attention keeps re-writing. 'share' = |dS_true| / |S| (what the normalized readout sees).

| age | decay (nats) | erase (nats) | transported | true | refresh | share |dS|/|S| |
|---|---|---|---|---|---|---|
| 0 | -1.26 | -0.17 | -1.43 | -0.39 | 1.15 | 0.100 |
| 1 | -1.60 | -0.39 | -1.99 | -0.69 | 1.36 | 0.068 |
| 2 | -1.99 | -0.50 | -2.49 | -0.97 | 1.48 | 0.054 |
| 4 | -2.24 | -0.61 | -2.85 | -1.29 | 1.56 | 0.042 |
| 8 | -2.52 | -0.77 | -3.29 | -1.59 | 1.70 | 0.035 |
| 16 | -3.19 | -0.96 | -4.16 | -1.78 | 2.42 | 0.026 |

Same accounting on the whole footprint (all 18 × 16 heads, no resolution filter): log of the footprint's norm relative to its initial norm, in nats, median over (probe, rule). The norm is dominated by the heads that keep the footprint. 'decay only' transports with the gates alone; 'erase' = transported − decay only. Layer 0 is the D1 check: its inputs are the embeddings, so transported must equal true there.

| age | decay only | erase | transported | true | refresh | layer 0: transported | layer 0: true |
|---|---|---|---|---|---|---|---|
| 0 | -0.24 | -0.12 | -0.36 | -0.19 | 0.16 | -0.29 | -0.29 |
| 1 | -0.43 | -0.30 | -0.74 | -0.39 | 0.35 | -0.65 | -0.65 |
| 2 | -0.53 | -0.40 | -0.93 | -0.56 | 0.37 | -0.87 | -0.87 |
| 4 | -0.66 | -0.55 | -1.21 | -0.79 | 0.42 | -1.10 | -1.10 |
| 8 | -0.86 | -0.80 | -1.66 | -1.07 | 0.58 | -1.39 | -1.39 |
| 16 | -1.08 | -1.16 | -2.25 | -1.38 | 0.87 | -1.72 | -1.72 |

## E. Attention mass on the rule's bullet (mean over the 6 attention layers, heads, reply tokens)

| req | age 0 | age 1 | age 2 | age 4 | age 8 | age 16 |
|---|---|---|---|---|---|---|
| R1 | 0.0095 | 0.0049 | 0.0053 | 0.0039 | 0.0034 | 0.0030 |
| R2 | 0.0386 | 0.0149 | 0.0133 | 0.0090 | 0.0053 | 0.0048 |
| R3 | 0.0258 | 0.0129 | 0.0081 | 0.0077 | 0.0043 | 0.0032 |
| R6 | 0.0108 | 0.0055 | 0.0046 | 0.0028 | 0.0022 | 0.0026 |
| R9 | 0.0503 | 0.0159 | 0.0131 | 0.0086 | 0.0047 | 0.0036 |
| R9p | 0.0171 | 0.0058 | 0.0036 | 0.0025 | 0.0022 | 0.0011 |
| R10 | 0.0267 | 0.0077 | 0.0050 | 0.0037 | 0.0025 | 0.0026 |
| R13 | 0.0620 | 0.0248 | 0.0203 | 0.0194 | 0.0106 | 0.0072 |
| R13p | 0.0356 | 0.0154 | 0.0111 | 0.0073 | 0.0039 | 0.0025 |
| R15 | 0.0156 | 0.0071 | 0.0047 | 0.0037 | 0.0028 | 0.0019 |
| R17 | 0.0442 | 0.0146 | 0.0111 | 0.0095 | 0.0061 | 0.0053 |
| R18 | 0.0211 | 0.0095 | 0.0048 | 0.0035 | 0.0030 | 0.0032 |
| all | 0.0302 | 0.0117 | 0.0089 | 0.0069 | 0.0043 | 0.0035 |
