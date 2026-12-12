# E2 drift: no filler (f0) vs ~4.1k tokens of CI-log filler per turn (f2000)

Qwen3.5-2B, rules in the first user message, float32. Same 12 session definitions in both runs (seed 100,
core-12 rules); transcripts and probe replies are separate samples (f0 on a T4, f2000 on an L4 at
730a0ec). 72/72 probe points in each run, 6 replies per probe. The L4 float32 gate matched the CPU reference
to 3 decimals (gate_gpu_float32), and the bf16 gate failed on `lines` removal (0.63 vs 0.67).

Filler enters from user turn 2, so age 0 is the same prompt in both runs. Median context: age 1 312 vs
4,325 tokens, age 16 3,254 vs 66,795.

Full reports: `hybrid_intent_drift_runs/e2_Qwen3.5-2B_user_{f0,f2000}/report.md`.

## Headline: tokens are not the clock; turns are

| measure | f0 | f2000 |
|---|---|---|
| pooled pass rate, ages 0 → 16 | 0.48 → 0.44 | 0.46 → 0.41 |
| paired f2000 − f0 at age 16 (95% bootstrap CI over sessions) | | −0.02 [−0.15, +0.10] |
| lock-in: (session, rule) pairs at an extreme for every age ≥ 1 | 56% | 47% |
| probe pass rate when transcript reply 1 met / missed the rule | 0.75 / 0.18 | 0.74 / 0.10 |
| rule's own effect relative to age 0, at ages 1, 2, 4, 8, 16 | 0.17, 0.09, 0.03, 0.02, 0.01 | 0.11, 0.04, 0.02, 0.01, 0.00 |
| GDN share of the remaining effect, age 0 → 16 | 0.23 → 0.36 | 0.16 → 0.43 |
| attention mass on the rule's bullet, age 1 / age 16 | 0.0117 / 0.0035 | 0.0113 / 0.0023 |
| footprint decay only (all heads, nats), age 16 | −1.08 | −1.08 |
| footprint erase (all heads, nats), age 16 | −1.17 | −1.43 |
| refresh (all heads, nats), age 16 | +0.87 | +0.95 |
| per-head decay, f2000 / f0 at matched probes (median; p10 and p90) | | 2.3× (1.1×, 14×) for 23× more tokens |

1. **Behaviour does not drift with distance.** The filler run has ~20× more tokens between the rules and the
   probe and the same pass rates. On average behaviour barely drifts with age at all; individual rules move
   up or down in both directions, depending on the session.
2. **The rule's own effect collapses by turn 1 in both runs** (~0.1–0.2 of its age-0 value), and the filler
   only speeds it up modestly. What sustains or blocks compliance afterwards is the transcript's own replies
   (precedent). With all 12 f0 transcripts now complete, the precedent gap is 0.75 vs 0.18; in f2000 it is
   0.74 vs 0.10. This is still correlational; the precedent-swap experiment is the causal test.
3. **Attention ignores the filler.** Mass on the bullet at age 1 is the same with 312 or 4,325 tokens of
   context. It falls ~2.6× from age 0 to age 1 in both runs: dilution comes from conversational content (the
   replies and tasks), not from raw length.
4. **The GDN gates barely forget on the filler.** For the median head, 23× more tokens give 2.3× more decay:
   per token, the log text ages the state about 6% as fast as the conversation does (a rough estimate;
   the conversation replies also differ between the runs). On the whole footprint, decay at age 16 is
   identical (−1.08 nats in both). The filler adds erase instead (−1.17 → −1.43).
5. **H3a fails again, more clearly.** In the heads that keep the footprint, erase is as large as decay
   (f0) or larger (f2000). The resolved-heads table (report §D, decay −3.2 to −3.5 vs erase −1.0 to −1.2)
   suffers from survivor bias: only 57% (f0) and 51% (f2000) of the initial footprint is still resolved by
   age 16, and it is the slow heads that survive.
6. **D1 is exact in layer 0 on the real model over 66k tokens.** Transported = true to 0.01 nats at every
   age in both runs; this validates the derivation and the transport code. In deeper layers the true
   footprint exceeds the transported one (refresh), so attention keeps re-writing the rule into the state.

## Caveats

- 12 sessions; each rule appears in ~5 sessions × 6 samples per age, so per-rule rows are noisy.
- The two runs share session definitions but not samples, and they ran on different GPUs; the age-0 gap
  (−0.03) is that noise.
- In `turns.jsonl` for f2000, t002 is missing log lines for turns 12–15. The replies are all in
  `sessions.jsonl`, which the report re-checks, so nothing is lost.
