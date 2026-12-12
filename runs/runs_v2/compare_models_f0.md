# E2 across models (no filler, same 12 session definitions, float32, code 8d67164 for the new runs)

Reports: `hybrid_intent_drift_runs/e2_<model>_user_f0/report.md`. Each model wrote its own transcripts.

| | Qwen3.5-0.8B (hybrid) | Qwen3.5-2B (hybrid) | Qwen3-1.7B (attention only) |
|---|---|---|---|
| pooled pass rate, ages 0 → 16 | 0.32 → 0.27 | 0.48 → 0.44 | 0.49 → 0.41 |
| rule's own effect relative to age 0, ages 1 / 16 | 0.21 / 0.01 | 0.17 / 0.01 | 0.08 / 0.00 |
| probe pass rate when transcript reply 1 met / missed the rule | 0.65 / 0.04 | 0.75 / 0.18 | 0.78 / 0.09 |
| lock-in: pairs at an extreme for every age ≥ 1 | 75% | 56% | 85% |
| distinct replies among the 6 samples, age 0 / 16 | 0.97 / 0.99 | 1.00 / 0.93 | 0.82 / 0.36 |
| GDN share of the remaining effect, age 0 → 16 | 0.15 → 0.44 | 0.23 → 0.36 | – |
| attention mass on the bullet, age 0 → 16 | 0.030 → 0.0024 | 0.030 → 0.0035 | 0.011 → 0.0014 (28 layers) |
| D1 in layer 0 at age 16 (transported / true, nats) | −2.09 / −2.08 | −1.72 / −1.72 | – |
| replies finished / base tests passed | 0.79 / 0.29 | 0.98 / 0.70 | 1.00 / 0.71 |

- The precedent pattern and the collapse of the rule's own effect replicate in all three models.
- The attention-only model drops the rule's own effect fastest and locks in hardest, but its samples collapse onto
  copies of its own earlier replies (distinct fraction 0.36 at age 16), so part of its lock-in is low sample
  diversity. It also differs in training data and tokenizer: not a clean architecture comparison (H4).
- The 0.8B model is weak (29% of replies pass the base tests; 21% unfinished at 384 tokens), so its pass rates
  are low across the board.
- Lock-in percentages are inflated by rules that are already at an extreme at age 0 (68–88% of pairs); the
  precedent split is the cleaner statistic.
