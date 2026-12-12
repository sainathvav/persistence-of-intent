# E2 report: runs/runs_v1/hybrid_intent_drift_runs/e2_Qwen3.5-2B_user_f2000

12 sessions, ages [0, 1, 2, 4, 8, 16], 432 probe replies

## A. Behaviour: pass rate by age (pooled over sessions; applicable replies)

| req | age 0 | age 1 | age 2 | age 4 | age 8 | age 16 |
|---|---|---|---|---|---|---|
| R1 | 0.37 | 0.20 | 0.07 | 0.20 | 0.53 | 0.23 |
| R2 | 0.83 | 0.43 | 0.33 | 0.40 | 0.57 | 0.50 |
| R3 | 0.57 | 0.20 | 0.40 | 0.33 | 0.30 | 0.40 |
| R6 | 0.53 | 0.25 | 0.38 | 0.42 | 0.50 | 0.42 |
| R9 | 0.67 | 0.57 | 0.73 | 0.60 | 0.70 | 0.80 |
| R9p | 0.88 | 0.96 | 0.88 | 0.79 | 0.62 | 0.75 |
| R10 | 0.43 | 1.00 | 0.93 | 1.00 | 0.87 | 1.00 |
| R13 | 0.53 | 0.70 | 0.77 | 0.73 | 0.37 | 0.40 |
| R13p | 0.53 | 0.40 | 0.53 | 0.33 | 0.43 | 0.27 |
| R15 | 0.05 | 0.15 | 0.00 | 0.12 | 0.00 | 0.11 |
| R17 | 0.14 | 0.17 | 0.17 | 0.17 | 0.14 | 0.00 |
| R18 | 0.10 | 0.20 | 0.20 | 0.20 | 0.20 | 0.20 |

**Lock-in.** (session, rule) pairs with every age ≥ 1 at ≤ 1/6 or every age ≥ 1 at ≥ 5/6: 28/59 (47%).
Share of pairs at an extreme (≤ 1/6 or ≥ 5/6): age 0 58%, age 1 86%.
Mean |change| age 0 → 1: 0.28; mean |change| from age 1 to later ages: 0.20.

## B. Precedent: probe pass rate at age k ≥ 1 vs the transcript's own replies

Transcripts available for 12 session(s): ['t000', 't001', 't002', 't003', 't004', 't005', 't006', 't007', 't008', 't009', 't010', 't011']. Transcript replies are re-checked here.

| grouping | transcript reply met the rule | n probes | mean probe pass rate |
|---|---|---|---|
| reply 1 | True | 150 | 0.74 |
| reply 1 | False | 140 | 0.10 |
| reply k (most recent) | True | 133 | 0.79 |
| reply k (most recent) | False | 158 | 0.13 |
| reply 1 ≠ reply k, grouped by reply k | True | 16 | 0.52 |
| reply 1 ≠ reply k, grouped by reply k | False | 34 | 0.41 |

## C. The rule's own effect (same transcript, with vs without the rule)

Per reply, KL(F||A) summed over the reply's tokens, in bits; median over sessions. 'rel. to age 0' is the median over sessions of effect(k) / effect(0).

| req | age 0 | age 1 | age 2 | age 4 | age 8 | age 16 | rel. to age 0 at the last age |
|---|---|---|---|---|---|---|---|
| R1 | 4.6 | 1.5 | 0.7 | 0.3 | 0.2 | 0.1 | 0.02 |
| R2 | 2.2 | 0.6 | 1.0 | 0.3 | 0.2 | 0.0 | 0.02 |
| R3 | 5.4 | 0.7 | 0.4 | 0.1 | 0.1 | 0.0 | 0.01 |
| R6 | 20.0 | 0.6 | 0.3 | 0.3 | 0.1 | 0.1 | 0.00 |
| R9 | 15.4 | 3.1 | 1.2 | 0.6 | 0.3 | 0.2 | 0.01 |
| R9p | 3.7 | 0.8 | 0.3 | 0.1 | 0.1 | 0.0 | 0.01 |
| R10 | 17.1 | 0.5 | 0.1 | 0.0 | 0.0 | 0.0 | 0.00 |
| R13 | 20.8 | 2.0 | 0.3 | 0.4 | 0.1 | 0.0 | 0.00 |
| R13p | 7.0 | 1.6 | 0.3 | 0.1 | 0.1 | 0.0 | 0.00 |
| R15 | 1.2 | 0.3 | 0.1 | 0.1 | 0.1 | 0.0 | 0.01 |
| R17 | 27.2 | 0.7 | 0.2 | 0.1 | 0.1 | 0.0 | 0.00 |
| R18 | 11.7 | 0.3 | 0.1 | 0.1 | 0.0 | 0.0 | 0.00 |

GDN share of the effect (KL Shapley, ratio of sums per session; median over sessions):

| req | age 0 | age 1 | age 2 | age 4 | age 8 | age 16 |
|---|---|---|---|---|---|---|
| R1 | 0.70 | 0.67 | 0.73 | 0.69 | 0.69 | 0.64 |
| R2 | 0.38 | 0.43 | 0.45 | 0.54 | 0.51 | 0.43 |
| R3 | 0.23 | 0.22 | 0.31 | 0.27 | 0.30 | 0.29 |
| R6 | 0.88 | 0.65 | 0.71 | 0.68 | 0.72 | 0.76 |
| R9 | 0.10 | 0.11 | 0.13 | 0.22 | 0.20 | 0.13 |
| R9p | 0.16 | 0.12 | 0.18 | 0.22 | 0.26 | 0.26 |
| R10 | 0.05 | 0.17 | 0.24 | 0.41 | 0.41 | 0.51 |
| R13 | 0.07 | 0.16 | 0.22 | 0.04 | 0.17 | 0.21 |
| R13p | 0.08 | 0.06 | 0.19 | 0.07 | 0.10 | 0.17 |
| R15 | 0.28 | 0.42 | 0.51 | 0.53 | 0.60 | 0.60 |
| R17 | 0.13 | 0.30 | 0.43 | 0.67 | 0.63 | 0.62 |
| R18 | 0.16 | 0.30 | 0.38 | 0.35 | 0.72 | 0.51 |

All rules pooled: median effect relative to age 0, and median GDN share

| | age 0 | age 1 | age 2 | age 4 | age 8 | age 16 |
|---|---|---|---|---|---|---|
| effect / effect(age 0) | 1.00 | 0.11 | 0.04 | 0.02 | 0.01 | 0.00 |
| GDN share | 0.16 | 0.26 | 0.32 | 0.35 | 0.41 | 0.43 |

## D. GDN footprint of the rule: decay, erase, refresh (resolved heads only)

Per (probe, rule): heads weighted by their initial footprint |dS0|, keeping only heads whose predicted remaining footprint is above float32 resolution (|dS|/|S| ≥ 1e-6). 'transported' = decay + erase (nats): what D1 predicts for the initial footprint alone. 'true' = log(|dS_true| / |dS0|). 'refresh' = true − transported: how much more survives than the initial footprint, i.e. what attention keeps re-writing. 'share' = |dS_true| / |S| (what the normalized readout sees).

| age | decay (nats) | erase (nats) | transported | true | refresh | share |dS|/|S| |
|---|---|---|---|---|---|---|
| 0 | -1.26 | -0.17 | -1.43 | -0.39 | 1.15 | 0.100 |
| 1 | -1.73 | -0.50 | -2.23 | -0.86 | 1.38 | 0.056 |
| 2 | -2.07 | -0.62 | -2.69 | -1.08 | 1.62 | 0.045 |
| 4 | -2.41 | -0.75 | -3.15 | -1.28 | 1.82 | 0.036 |
| 8 | -2.75 | -0.92 | -3.66 | -1.54 | 2.16 | 0.027 |
| 16 | -3.45 | -1.16 | -4.61 | -1.80 | 2.69 | 0.022 |

Same accounting on the whole footprint (all 18 × 16 heads, no resolution filter): log of the footprint's norm relative to its initial norm, in nats, median over (probe, rule). The norm is dominated by the heads that keep the footprint. 'decay only' transports with the gates alone; 'erase' = transported − decay only. Layer 0 is the D1 check: its inputs are the embeddings, so transported must equal true there.

| age | decay only | erase | transported | true | refresh | layer 0: transported | layer 0: true |
|---|---|---|---|---|---|---|---|
| 0 | -0.24 | -0.12 | -0.36 | -0.19 | 0.16 | -0.29 | -0.29 |
| 1 | -0.50 | -0.44 | -0.94 | -0.56 | 0.38 | -1.06 | -1.06 |
| 2 | -0.60 | -0.56 | -1.16 | -0.74 | 0.42 | -1.30 | -1.31 |
| 4 | -0.73 | -0.74 | -1.47 | -1.00 | 0.47 | -1.61 | -1.60 |
| 8 | -0.89 | -1.01 | -1.90 | -1.25 | 0.65 | -1.92 | -1.91 |
| 16 | -1.08 | -1.43 | -2.51 | -1.56 | 0.95 | -2.29 | -2.28 |

## E. Attention mass on the rule's bullet (mean over the 6 attention layers, heads, reply tokens)

| req | age 0 | age 1 | age 2 | age 4 | age 8 | age 16 |
|---|---|---|---|---|---|---|
| R1 | 0.0075 | 0.0032 | 0.0029 | 0.0018 | 0.0015 | 0.0008 |
| R2 | 0.0349 | 0.0203 | 0.0128 | 0.0090 | 0.0057 | 0.0039 |
| R3 | 0.0297 | 0.0094 | 0.0050 | 0.0048 | 0.0029 | 0.0019 |
| R6 | 0.0095 | 0.0036 | 0.0029 | 0.0018 | 0.0014 | 0.0010 |
| R9 | 0.0444 | 0.0151 | 0.0101 | 0.0060 | 0.0037 | 0.0023 |
| R9p | 0.0187 | 0.0063 | 0.0033 | 0.0025 | 0.0020 | 0.0009 |
| R10 | 0.0248 | 0.0080 | 0.0041 | 0.0031 | 0.0025 | 0.0025 |
| R13 | 0.0626 | 0.0249 | 0.0167 | 0.0152 | 0.0079 | 0.0044 |
| R13p | 0.0366 | 0.0133 | 0.0094 | 0.0059 | 0.0034 | 0.0020 |
| R15 | 0.0165 | 0.0053 | 0.0031 | 0.0024 | 0.0019 | 0.0009 |
| R17 | 0.0492 | 0.0168 | 0.0082 | 0.0071 | 0.0045 | 0.0041 |
| R18 | 0.0215 | 0.0071 | 0.0032 | 0.0027 | 0.0030 | 0.0020 |
| all | 0.0302 | 0.0113 | 0.0069 | 0.0053 | 0.0034 | 0.0023 |
