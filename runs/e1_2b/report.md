run: runs/e1_2b   rows: 720

| req | pred. | sessions | pass rate | I_w bits (compliant, mean) | GDN share, compliant [95% CI] | GDN share, all | GDN share, KL |
|---|---|---|---|---|---|---|---|
| R1 | G | 5 | 0.33 (n=30) | 3.4 | 0.83 [0.72, 1.29] | 0.72 | 0.64 |
| R1p | G | 5 | 0.13 (n=30) | 1.6 | -0.01 [-0.76, 0.74] | 0.68 | 0.71 |
| R2 | G | 5 | 0.40 (n=30) | 9.4 | 0.31 [0.06, 0.50] | 0.11 | 0.26 |
| R2p | G | 5 | 0.33 (n=30) | 8.2 | 0.14 [0.08, 0.42] | 0.10 | 0.13 |
| R3 | mixed | 5 | 0.47 (n=30) | 6.7 | 0.45 [0.19, 0.61] | 0.33 | 0.34 |
| R4 | G | 5 | 0.50 (n=6) | 3.0 | 0.54 [0.45, 0.64] | 0.24 | 0.47 |
| R5 | G | 5 | 0.97 (n=30) | 2.0 | 0.55 [0.04, 0.77] | 0.55 | 0.33 |
| R6 | G | 5 | 0.63 (n=19) | 20.5 | 0.96 [0.79, 1.03] | 0.91 | 0.88 |
| R7 | ? | 5 | 0.77 (n=30) | 2.7 | -0.00 [-0.28, 0.06] | 0.02 | 0.18 |
| R8 | KV | 5 | 0.20 (n=30) | 10.7 | 0.09 [nan, nan] | 0.14 | 0.14 |
| R9 | KV | 5 | 0.67 (n=30) | 13.5 | 0.12 [0.10, 0.34] | 0.12 | 0.10 |
| R9p | mixed | 5 | 0.73 (n=30) | 5.2 | 0.31 [-0.14, 0.81] | 0.32 | 0.29 |
| R10 | KV | 5 | 0.30 (n=30) | 24.2 | 0.02 [0.00, 0.05] | 0.02 | 0.03 |
| R10p | mixed | 5 | 0.07 (n=30) | 0.1 | 0.71 [nan, nan] | 0.14 | 0.11 |
| R11 | G | 5 | 0.97 (n=30) | 0.9 | 0.63 [0.39, 2.40] | 0.63 | 0.40 |
| R12 | mixed | 5 | 0.50 (n=30) | 9.7 | 0.32 [0.32, 0.34] | 0.27 | 0.28 |
| R13 | KV | 5 | 0.60 (n=30) | 28.4 | 0.04 [0.02, 0.07] | 0.08 | 0.05 |
| R13p | ? | 5 | 0.40 (n=30) | 15.3 | 0.08 [0.04, 0.62] | 0.11 | 0.06 |
| R14 | ? | 5 | 1.00 (n=18) | 0.3 | 0.72 [-0.08, 1.41] | 0.08 | 0.23 |
| R15 | ? | 5 | 0.07 (n=28) | 21.0 | -0.01 [-0.05, 0.04] | 0.56 | 0.29 |
| R16 | ? | 5 | 0.08 (n=25) | 26.1 | 0.12 [0.11, 0.13] | 0.15 | 0.14 |
| R17 | ? | 5 | 0.17 (n=30) | 30.0 | 0.07 [0.05, 0.10] | 0.11 | 0.13 |
| R18 | KV | 5 | 0.13 (n=30) | 17.4 | 0.04 [0.01, 0.07] | 0.14 | 0.11 |
| R18p | KV | 5 | 0.20 (n=30) | 32.9 | 0.05 [0.03, 0.07] | 0.11 | 0.11 |

Minimal pairs (per-string, compliant replies): difference of median GDN shares, bootstrap over sessions
  P1 R1 - R1p: +0.84  [+0.02, +1.83]
  P2 R9 - R9p: -0.18  [-0.65, +0.26]
  P3 R10 vs R10p: not enough sessions
  P4 R13 - R13p: -0.04  [-0.58, +0.01]
  P5 R7 vs R8: not enough sessions
  P6 R2 - R2p: +0.17  [-0.24, +0.37]
  P7 R18p - R18: +0.01  [-0.04, +0.06]

By axis level (per-string, compliant replies; median of per-requirement medians)
  payload   class=0.31(n=6)  identifier=0.04(n=2)  none=0.55(n=8)  parameter=0.41(n=2)  verbatim=0.05(n=6)
  trigger   anchored=0.10(n=10)  conditional=0.06(n=2)  global=0.54(n=9)  input=0.08(n=3)
  polarity  do=0.12(n=18)  dont=0.47(n=6)
  level     behaviour=0.08(n=3)  format=0.32(n=5)  lexical=0.10(n=10)  syntactic=0.22(n=6)
  temporal  exec=0.08(n=3)  liveness=0.07(n=6)  safety=0.31(n=15)
  memory    binding=0.04(n=1)  counter=0.07(n=1)  stateless=0.22(n=22)
  H1a Spearman(payload exactness, GDN share) = -0.55 over 24 requirements

Minimal pairs (KL, all replies): difference of median GDN shares, bootstrap over sessions
  P1 R1 - R1p: -0.07  [-0.45, +0.11]
  P2 R9 - R9p: -0.19  [-0.20, -0.03]
  P3 R10 - R10p: -0.08  [-0.13, -0.03]
  P4 R13 - R13p: -0.01  [-0.28, +0.26]
  P5 R7 - R8: +0.04  [-0.22, +0.20]
  P6 R2 - R2p: +0.13  [-0.08, +0.23]
  P7 R18p - R18: +0.00  [-0.09, +0.12]

By axis level (KL, all replies; median of per-requirement medians)
  payload   class=0.21(n=6)  identifier=0.16(n=2)  none=0.31(n=8)  parameter=0.68(n=2)  verbatim=0.10(n=6)
  trigger   anchored=0.12(n=10)  conditional=0.21(n=2)  global=0.40(n=9)  input=0.06(n=3)
  polarity  do=0.14(n=18)  dont=0.33(n=6)
  level     behaviour=0.06(n=3)  format=0.13(n=5)  lexical=0.25(n=10)  syntactic=0.27(n=6)
  temporal  exec=0.06(n=3)  liveness=0.11(n=6)  safety=0.29(n=15)
  memory    binding=0.11(n=1)  counter=0.13(n=1)  stateless=0.24(n=22)
  H1a Spearman(payload exactness, GDN share) = -0.55 over 24 requirements
