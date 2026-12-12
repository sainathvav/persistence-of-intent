# Precedent swap on Qwen3-1.7B (attention only) vs Qwen3.5-2B (hybrid)

Run: `hybrid_intent_drift_runs/swap_Qwen3-1.7B_user_f0` (Colab, float32, code b7b00fc, 1 h 21 min). Same design
and settings as the 2B run (`runs/runs_v3/precedent_swap_summary.md`). Complete: 396 units, of which 76 ran and
224 were skipped (2B: 136 ran). Report: `.../swap_Qwen3-1.7B_user_f0/report_local.md`, identical to the Colab
`report.md`.

## Result: the history effect is the same size without fading memory

Second reply (age 1). Pass rate of the probe:

| | 1.7B, earlier reply met | 1.7B, missed | 2B, met | 2B, missed |
|---|---|---|---|---|
| rule kept | 0.71 | 0.16 | 0.74 | 0.19 |
| rule dropped | 0.53 | 0.09 | 0.51 | 0.09 |
| pairs | 33 | | 50 | |

| contrast (95% CI over sessions) | Qwen3-1.7B | Qwen3.5-2B |
|---|---|---|
| history effect, rule kept | +0.55 [+0.36, +0.75] | +0.55 [+0.38, +0.69] |
| history effect, rule dropped | +0.44 [+0.25, +0.63] | +0.42 [+0.30, +0.55] |
| rule effect, compliant history | +0.18 [+0.05, +0.37] | +0.23 [+0.16, +0.30] |
| rule effect, violating history | +0.06 [−0.00, +0.16] | +0.10 [+0.05, +0.16] |
| bits toward compliance: history vs rule | +195 vs +31 | +47 vs +6 |

- **Following the track record is not a hybrid-specific mechanism.** The causal history effect is identical
  (+0.55) in a model with no fading memory. It is in-context imitation of the model's own replies, shared by
  both architectures.
- The rule's own effect is a little smaller in the attention-only model, consistent with E2 (0.08 vs 0.17 of the
  age-0 effect after one reply).
- Bits are larger in absolute terms for the 1.7B because its predictions are sharper: it copies more. The ratio
  of history to rule is similar (about 6× vs 8×).
- **Robustness:**
  - The swap transfers both ways: pairs whose real first reply met the rule fall from 0.76 to 0.18 when swapped;
    pairs whose reply missed it rise from 0.10 to 0.61.
  - On the 11 perfectly matched pairs the history effect is +0.70 [+0.48, +1.00].

## Which reply matters (age 8, rule kept)

- Only reply 1 swapped: **+0.00** over 33 pairs, and +0.00 on the 5 pairs that also have a last-only swap.
- Only reply 8 swapped: +0.17 [+0.00, +0.38] on 6 pairs.
- Under common random numbers, 73% of the 9th replies are **character-identical** whether reply 1 met the rule
  or not (2B: 44%). Changing reply 1 usually leaves the 9th reply exactly as it was: the intervening replies
  absorb it. This supports the chain reading in both models.

## Limits

- Coverage is thinner than for 2B (33 pairs at age 1; 3 and 1 at ages 4 and 8, which cannot be read). The 1.7B's
  replies collapse to templates (36% distinct at age 16 in E2), so the opposite label rarely appears among its
  candidates.
- Qwen3-1.7B differs from Qwen3.5-2B in training data and tokenizer, not only in architecture.
