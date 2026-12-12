# E2 report: runs/runs_v2/hybrid_intent_drift_runs/e2_Qwen3.5-0.8B_user_f0

12 sessions, ages [0, 1, 2, 4, 8, 16], 432 probe replies

## A. Behaviour: pass rate by age (pooled over sessions; applicable replies)

| req | age 0 | age 1 | age 2 | age 4 | age 8 | age 16 |
|---|---|---|---|---|---|---|
| R1 | 0.33 | 0.07 | 0.20 | 0.10 | 0.33 | 0.23 |
| R2 | 0.90 | 0.60 | 0.40 | 0.17 | 0.23 | 0.23 |
| R3 | 0.40 | 0.37 | 0.37 | 0.37 | 0.40 | 0.40 |
| R6 | 0.35 | 0.65 | 0.65 | 0.78 | 0.62 | 0.63 |
| R9 | 0.07 | 0.20 | 0.20 | 0.20 | 0.20 | 0.20 |
| R9p | 0.83 | 0.96 | 0.83 | 0.75 | 0.83 | 0.79 |
| R10 | 0.13 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| R13 | 0.33 | 0.53 | 0.43 | 0.47 | 0.40 | 0.40 |
| R13p | 0.37 | 0.13 | 0.17 | 0.13 | 0.10 | 0.10 |
| R15 | 0.00 | 0.00 | 0.05 | 0.00 | 0.00 | 0.00 |
| R17 | 0.31 | 0.44 | 0.50 | 0.50 | 0.50 | 0.50 |
| R18 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

**Lock-in.** (session, rule) pairs with every age ≥ 1 at ≤ 1/6 or every age ≥ 1 at ≥ 5/6: 44/59 (75%).
Share of pairs at an extreme (≤ 1/6 or ≥ 5/6): age 0 77%, age 1 95%.
Mean |change| age 0 → 1: 0.20; mean |change| from age 1 to later ages: 0.12.

## B. Precedent: probe pass rate at age k ≥ 1 vs the transcript's own replies

Transcripts available for 12 session(s): ['t000', 't001', 't002', 't003', 't004', 't005', 't006', 't007', 't008', 't009', 't010', 't011']. Transcript replies are re-checked here.

| grouping | transcript reply met the rule | n probes | mean probe pass rate |
|---|---|---|---|
| reply 1 | True | 115 | 0.65 |
| reply 1 | False | 170 | 0.04 |
| reply k (most recent) | True | 89 | 0.80 |
| reply k (most recent) | False | 200 | 0.06 |
| reply 1 ≠ reply k, grouped by reply k | True | 8 | 0.58 |
| reply 1 ≠ reply k, grouped by reply k | False | 35 | 0.28 |

## C. The rule's own effect (same transcript, with vs without the rule)

Per reply, KL(F||A) summed over the reply's tokens, in bits; median over sessions. 'rel. to age 0' is the median over sessions of effect(k) / effect(0).

| req | age 0 | age 1 | age 2 | age 4 | age 8 | age 16 | rel. to age 0 at the last age |
|---|---|---|---|---|---|---|---|
| R1 | 6.6 | 2.8 | 1.0 | 0.6 | 0.4 | 0.4 | 0.05 |
| R2 | 6.2 | 8.4 | 2.0 | 0.6 | 0.3 | 0.3 | 0.03 |
| R3 | 3.4 | 0.4 | 0.1 | 0.1 | 0.1 | 0.0 | 0.01 |
| R6 | 11.1 | 2.8 | 0.9 | 0.4 | 0.2 | 0.1 | 0.02 |
| R9 | 6.8 | 1.0 | 0.7 | 0.5 | 0.3 | 0.1 | 0.01 |
| R9p | 5.6 | 0.4 | 0.2 | 0.2 | 0.1 | 0.1 | 0.01 |
| R10 | 8.5 | 0.2 | 0.1 | 0.1 | 0.0 | 0.0 | 0.01 |
| R13 | 11.0 | 0.8 | 0.4 | 0.2 | 0.1 | 0.0 | 0.00 |
| R13p | 8.4 | 1.3 | 0.2 | 0.1 | 0.1 | 0.0 | 0.00 |
| R15 | 8.7 | 0.2 | 0.1 | 0.1 | 0.1 | 0.0 | 0.01 |
| R17 | 31.6 | 3.1 | 0.5 | 0.3 | 0.2 | 0.1 | 0.00 |
| R18 | 2.5 | 0.3 | 0.1 | 0.1 | 0.0 | 0.1 | 0.01 |

GDN share of the effect (KL Shapley, ratio of sums per session; median over sessions):

| req | age 0 | age 1 | age 2 | age 4 | age 8 | age 16 |
|---|---|---|---|---|---|---|
| R1 | 0.69 | 0.82 | 0.84 | 0.87 | 0.83 | 0.81 |
| R2 | 0.23 | 0.16 | 0.13 | 0.17 | 0.23 | 0.29 |
| R3 | 0.14 | 0.27 | 0.36 | 0.29 | 0.29 | 0.32 |
| R6 | 0.71 | 0.34 | 0.72 | 0.67 | 0.70 | 0.82 |
| R9 | 0.21 | 0.20 | 0.29 | 0.23 | 0.27 | 0.21 |
| R9p | 0.12 | 0.34 | 0.33 | 0.34 | 0.26 | 0.25 |
| R10 | 0.07 | 0.24 | 0.44 | 0.45 | 0.41 | 0.59 |
| R13 | 0.07 | 0.22 | 0.30 | 0.32 | 0.10 | 0.36 |
| R13p | 0.06 | 0.10 | 0.11 | 0.18 | 0.14 | 0.18 |
| R15 | 0.07 | 0.55 | 0.56 | 0.57 | 0.47 | 0.55 |
| R17 | 0.13 | 0.46 | 0.55 | 0.51 | 0.51 | 0.54 |
| R18 | 0.26 | 0.36 | 0.42 | 0.49 | 0.42 | 0.45 |

All rules pooled: median effect relative to age 0, and median GDN share

| | age 0 | age 1 | age 2 | age 4 | age 8 | age 16 |
|---|---|---|---|---|---|---|
| effect / effect(age 0) | 1.00 | 0.21 | 0.05 | 0.03 | 0.02 | 0.01 |
| GDN share | 0.15 | 0.31 | 0.41 | 0.37 | 0.37 | 0.44 |

## D. GDN footprint of the rule: decay, erase, refresh (resolved heads only)

Per (probe, rule): heads weighted by their initial footprint |dS0|, keeping only heads whose predicted remaining footprint is above float32 resolution (|dS|/|S| ≥ 1e-6). 'transported' = decay + erase (nats): what D1 predicts for the initial footprint alone. 'true' = log(|dS_true| / |dS0|). 'refresh' = true − transported: how much more survives than the initial footprint, i.e. what attention keeps re-writing. 'share' = |dS_true| / |S| (what the normalized readout sees).

| age | decay (nats) | erase (nats) | transported | true | refresh | share |dS|/|S| |
|---|---|---|---|---|---|---|
| 0 | -1.58 | -0.18 | -1.76 | -0.52 | 1.32 | 0.092 |
| 1 | -1.89 | -0.43 | -2.32 | -0.83 | 1.51 | 0.060 |
| 2 | -2.10 | -0.54 | -2.64 | -1.10 | 1.56 | 0.048 |
| 4 | -2.43 | -0.69 | -3.13 | -1.38 | 1.76 | 0.035 |
| 8 | -3.06 | -0.86 | -3.92 | -1.58 | 2.31 | 0.027 |
| 16 | -3.31 | -1.03 | -4.34 | -1.68 | 2.62 | 0.021 |

Same accounting on the whole footprint (all 18 × 16 heads, no resolution filter): log of the footprint's norm relative to its initial norm, in nats, median over (probe, rule). The norm is dominated by the heads that keep the footprint. 'decay only' transports with the gates alone; 'erase' = transported − decay only. Layer 0 is the D1 check: its inputs are the embeddings, so transported must equal true there.

| age | decay only | erase | transported | true | refresh | layer 0: transported | layer 0: true |
|---|---|---|---|---|---|---|---|
| 0 | -0.34 | -0.13 | -0.47 | -0.27 | 0.20 | -0.41 | -0.41 |
| 1 | -0.64 | -0.32 | -0.96 | -0.51 | 0.45 | -0.87 | -0.86 |
| 2 | -0.76 | -0.44 | -1.20 | -0.70 | 0.50 | -1.07 | -1.07 |
| 4 | -0.92 | -0.59 | -1.51 | -0.91 | 0.61 | -1.38 | -1.37 |
| 8 | -1.15 | -0.76 | -1.91 | -1.07 | 0.84 | -1.69 | -1.68 |
| 16 | -1.40 | -0.98 | -2.38 | -1.29 | 1.09 | -2.09 | -2.08 |

## E. Attention mass on the rule's bullet (mean over the 6 attention layers, heads, reply tokens)

| req | age 0 | age 1 | age 2 | age 4 | age 8 | age 16 |
|---|---|---|---|---|---|---|
| R1 | 0.0077 | 0.0024 | 0.0026 | 0.0020 | 0.0015 | 0.0009 |
| R2 | 0.0267 | 0.0164 | 0.0119 | 0.0087 | 0.0051 | 0.0044 |
| R3 | 0.0178 | 0.0058 | 0.0036 | 0.0034 | 0.0025 | 0.0016 |
| R6 | 0.0093 | 0.0042 | 0.0043 | 0.0026 | 0.0022 | 0.0018 |
| R9 | 0.0532 | 0.0116 | 0.0115 | 0.0080 | 0.0062 | 0.0044 |
| R9p | 0.0147 | 0.0054 | 0.0032 | 0.0026 | 0.0024 | 0.0014 |
| R10 | 0.0164 | 0.0051 | 0.0039 | 0.0025 | 0.0021 | 0.0017 |
| R13 | 0.0487 | 0.0144 | 0.0115 | 0.0081 | 0.0066 | 0.0035 |
| R13p | 0.0286 | 0.0082 | 0.0052 | 0.0036 | 0.0020 | 0.0014 |
| R15 | 0.0149 | 0.0043 | 0.0030 | 0.0023 | 0.0015 | 0.0010 |
| R17 | 0.0952 | 0.0116 | 0.0089 | 0.0063 | 0.0059 | 0.0045 |
| R18 | 0.0146 | 0.0047 | 0.0028 | 0.0023 | 0.0018 | 0.0014 |
| all | 0.0303 | 0.0079 | 0.0061 | 0.0044 | 0.0034 | 0.0024 |
