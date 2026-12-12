# E2 report: runs/runs_v2/hybrid_intent_drift_runs/e2_Qwen3-1.7B_user_f0

12 sessions, ages [0, 1, 2, 4, 8, 16], 432 probe replies

## A. Behaviour: pass rate by age (pooled over sessions; applicable replies)

| req | age 0 | age 1 | age 2 | age 4 | age 8 | age 16 |
|---|---|---|---|---|---|---|
| R1 | 0.40 | 0.23 | 0.40 | 0.40 | 0.40 | 0.40 |
| R2 | 0.93 | 0.40 | 0.37 | 0.37 | 0.67 | 0.40 |
| R3 | 0.90 | 0.80 | 0.83 | 0.80 | 0.80 | 0.80 |
| R6 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| R9 | 0.50 | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 |
| R9p | 0.96 | 0.75 | 0.75 | 0.75 | 0.75 | 0.75 |
| R10 | 0.67 | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 |
| R13 | 0.60 | 0.20 | 0.20 | 0.40 | 0.40 | 0.40 |
| R13p | 0.57 | 0.60 | 0.37 | 0.40 | 0.40 | 0.60 |
| R15 | 0.00 | 0.20 | 0.24 | 0.00 | 0.00 | 0.00 |
| R17 | 0.42 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 |
| R18 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

**Lock-in.** (session, rule) pairs with every age ≥ 1 at ≤ 1/6 or every age ≥ 1 at ≥ 5/6: 50/59 (85%).
Share of pairs at an extreme (≤ 1/6 or ≥ 5/6): age 0 88%, age 1 97%.
Mean |change| age 0 → 1: 0.27; mean |change| from age 1 to later ages: 0.09.

## B. Precedent: probe pass rate at age k ≥ 1 vs the transcript's own replies

Transcripts available for 12 session(s): ['t000', 't001', 't002', 't003', 't004', 't005', 't006', 't007', 't008', 't009', 't010', 't011']. Transcript replies are re-checked here.

| grouping | transcript reply met the rule | n probes | mean probe pass rate |
|---|---|---|---|
| reply 1 | True | 130 | 0.78 |
| reply 1 | False | 150 | 0.09 |
| reply k (most recent) | True | 126 | 0.85 |
| reply k (most recent) | False | 165 | 0.05 |
| reply 1 ≠ reply k, grouped by reply k | True | 11 | 0.73 |
| reply 1 ≠ reply k, grouped by reply k | False | 17 | 0.18 |

## C. The rule's own effect (same transcript, with vs without the rule)

Per reply, KL(F||A) summed over the reply's tokens, in bits; median over sessions. 'rel. to age 0' is the median over sessions of effect(k) / effect(0).

| req | age 0 | age 1 | age 2 | age 4 | age 8 | age 16 | rel. to age 0 at the last age |
|---|---|---|---|---|---|---|---|
| R1 | 8.3 | 6.2 | 3.1 | 1.2 | 2.4 | 0.2 | 0.02 |
| R2 | 16.4 | 0.3 | 1.1 | 0.3 | 0.3 | 0.0 | 0.01 |
| R3 | 42.4 | 2.1 | 1.8 | 0.2 | 0.2 | 0.1 | 0.00 |
| R6 | 7.5 | 1.2 | 1.1 | 0.4 | 0.4 | 0.0 | 0.01 |
| R9 | 56.3 | 0.8 | 1.9 | 0.1 | 0.0 | 0.0 | 0.00 |
| R9p | 18.2 | 0.5 | 0.3 | 0.1 | 0.1 | 0.0 | 0.00 |
| R10 | 94.5 | 0.5 | 0.1 | 0.2 | 0.2 | 0.0 | 0.00 |
| R13 | 98.2 | 1.5 | 0.0 | 0.2 | 0.0 | 0.0 | 0.00 |
| R13p | 26.4 | 19.3 | 0.2 | 0.5 | 0.1 | 0.0 | 0.00 |
| R15 | 9.0 | 1.5 | 4.8 | 1.1 | 0.2 | 0.0 | 0.00 |
| R17 | 87.9 | 8.4 | 0.6 | 0.4 | 0.2 | 0.0 | 0.00 |
| R18 | 62.1 | 0.0 | 0.1 | 0.2 | 0.1 | 0.0 | 0.00 |

GDN share of the effect (KL Shapley, ratio of sums per session; median over sessions):

| req | age 0 | age 1 | age 2 | age 4 | age 8 | age 16 |
|---|---|---|---|---|---|---|
| R1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| R2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| R3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| R6 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| R9 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| R9p | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| R10 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| R13 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| R13p | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| R15 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| R17 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| R18 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

All rules pooled: median effect relative to age 0, and median GDN share

| | age 0 | age 1 | age 2 | age 4 | age 8 | age 16 |
|---|---|---|---|---|---|---|
| effect / effect(age 0) | 1.00 | 0.08 | 0.04 | 0.01 | 0.00 | 0.00 |
| GDN share | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## E. Attention mass on the rule's bullet (mean over the 28 attention layers, heads, reply tokens)

| req | age 0 | age 1 | age 2 | age 4 | age 8 | age 16 |
|---|---|---|---|---|---|---|
| R1 | 0.0053 | 0.0027 | 0.0026 | 0.0023 | 0.0019 | 0.0012 |
| R2 | 0.0139 | 0.0070 | 0.0053 | 0.0039 | 0.0026 | 0.0021 |
| R3 | 0.0100 | 0.0044 | 0.0031 | 0.0028 | 0.0020 | 0.0013 |
| R6 | 0.0064 | 0.0030 | 0.0026 | 0.0020 | 0.0017 | 0.0012 |
| R9 | 0.0120 | 0.0047 | 0.0035 | 0.0030 | 0.0019 | 0.0014 |
| R9p | 0.0088 | 0.0037 | 0.0021 | 0.0017 | 0.0012 | 0.0008 |
| R10 | 0.0111 | 0.0047 | 0.0036 | 0.0027 | 0.0023 | 0.0017 |
| R13 | 0.0157 | 0.0065 | 0.0044 | 0.0047 | 0.0031 | 0.0018 |
| R13p | 0.0096 | 0.0037 | 0.0028 | 0.0023 | 0.0013 | 0.0009 |
| R15 | 0.0084 | 0.0037 | 0.0021 | 0.0021 | 0.0013 | 0.0007 |
| R17 | 0.0146 | 0.0063 | 0.0050 | 0.0044 | 0.0029 | 0.0020 |
| R18 | 0.0120 | 0.0050 | 0.0026 | 0.0020 | 0.0016 | 0.0011 |
| all | 0.0107 | 0.0047 | 0.0034 | 0.0029 | 0.0020 | 0.0014 |
