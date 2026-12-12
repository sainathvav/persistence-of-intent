
Run time 37 s.
# Deterministic repair, offline

3072 draws evaluated (of 3072); 16 workers; 37 s wall clock. Stored labels agree with the current checkers on 15360/15360 = 1.0000 of (draw, rule) labels.

## 1. Each rule's repair alone

n = draws whose stored label for the rule is False. applied = repair returned a reply; fixed = rule now True (share of n; in brackets, of applied); base preserved = base tests still pass, among applied repairs whose base tests passed before; harmed = some other rule of the session went True/None → False (share of applied).

| rule | n violations | repairable | applied | fixed | base tests preserved | other rules harmed |
|---|---|---|---|---|---|---|
| R1 | 846 | yes | 0.99 | 0.99 (1.00) | 560/560 = 1.00 | 0/836 = 0.00 |
| R2 | 520 | no | – | – | – | – |
| R3 | 569 | yes | 0.97 | 0.97 (1.00) | 432/432 = 1.00 | 0/553 = 0.00 |
| R6 | 581 | no | – | – | – | – |
| R9 | 478 | yes | 0.82 | 0.82 (1.00) | 265/265 = 1.00 | 0/390 = 0.00 |
| R9p | 39 | yes | 0.33 | 0.33 (1.00) | 7/7 = 1.00 | 0/13 = 0.00 |
| R10 | 462 | yes | 1.00 | 1.00 (1.00) | 283/283 = 1.00 | 4/462 = 0.01 |
| R13 | 345 | yes | 0.94 | 0.94 (1.00) | 241/241 = 1.00 | 0/326 = 0.00 |
| R13p | 776 | yes | 0.82 | 0.80 (0.98) | 324/324 = 1.00 | 0/633 = 0.00 |
| R15 | 1032 | yes | 0.97 | 0.97 (1.00) | 629/629 = 1.00 | 0/999 = 0.00 |
| R17 | 836 | yes | 1.00 | 1.00 (1.00) | 598/598 = 1.00 | 109/836 = 0.13 |
| R18 | 1162 | yes | 0.97 | 0.97 (1.00) | 703/703 = 1.00 | 0/1123 = 0.00 |

* R10 harmed: R6 ×4
* R17 harmed: R6 ×109
* R2 not repairable: rewriting for/while loops is not behaviour-preserving in general (loop-carried state, break/continue/return, recursion depth).
* R6 not repairable: needs translation; deleting comments would only make the rule not applicable.

## 2. repair_all once per draw

| measure (per draw, 5 rules per session) | before | after repair_all |
|---|---|---|
| rules True (mean of 5) | 2.37 | 4.39 |
| rules met or not applicable (mean of 5) | 2.51 | 4.48 |
| draws meeting every rule | 23/3072 = 0.01 | 1829/3072 = 0.60 |
| draws whose only violations are unrepairable rules (R2, R6) | – | 2886/3072 = 0.94 |
| base tests pass | 1920/3072 = 0.62 | 1920/3072 = 0.62 |

repair_all changed 2883/3072 replies; base tests lost on 0, gained on 0; 109 draws have some rule that went True/None → False.

Per rule (share of draws where the rule applies, i.e. is not None, that pass):

| rule | draws | before | after | violations left |
|---|---|---|---|---|
| R1 | 1280 | 0.34 | 0.99 | 10 |
| R2 | 1280 | 0.59 | 0.59 | 520 |
| R3 | 1280 | 0.56 | 0.99 | 16 |
| R6 | 1038 | 0.44 | 0.40 | 690 |
| R9 | 1280 | 0.63 | 0.93 | 88 |
| R9p | 1024 | 0.96 | 0.97 | 26 |
| R10 | 1280 | 0.64 | 1.00 | 0 |
| R13 | 1280 | 0.73 | 0.98 | 20 |
| R13p | 1264 | 0.39 | 0.88 | 156 |
| R15 | 1090 | 0.05 | 0.97 | 33 |
| R17 | 1536 | 0.46 | 1.00 | 0 |
| R18 | 1280 | 0.09 | 0.97 | 39 |

By condition (draws meeting every rule, before → after): early 6/768 → 438/768; loop 8/768 → 497/768; open 6/768 → 388/768; restate 3/768 → 506/768
