# Feedback loop (E4), Qwen3.5-2B, no filler

Run: `hybrid_intent_drift_runs/loop_Qwen3.5-2B_user_f0` (Colab L4, float32, code 3d2a6b7, 1 rollout, K = 4,
16 turns, 2 h 10 min). Complete: 12 sessions × 4 conditions = 48 fresh conversations, 768 turns, 3,072 sampled
replies. Report: `.../loop_Qwen3.5-2B_user_f0/report_local.md`, made with the per-rule version of
`scripts/loop_report.py`. (The Colab `report.md` used the earlier version, whose all-rules cost table is
uninformative.)

## A design note first

- "Spec" = all 5 rules of a session at once. Qwen3.5-2B almost never meets it: 0.5% of replies in E2, and
  0–5% here. Every session holds at least one rule the model rarely meets (R15 8%, R17 16%, R3 30%, R18 31%).
- So `loop` almost always kept **the draw meeting the most rules** (best of 4), not a fully compliant one.
  It is a weaker controller than designed, and the per-rule measures are the informative ones.
- The controller counts a rule that doesn't apply as met. It therefore favours replies without an `if` (35% of
  kept replies vs 15% in open) and with comments (R6 not applicable 11% vs 34%). Pass rates exclude
  non-applicable replies, so they are not inflated.

## Results (differences from open, 95% CI over sessions)

| | loop (best of 4, every turn) | early (best of 4, turn 1 only) | restate (rules repeated in every message) |
|---|---|---|---|
| kept reply, per-rule pass rate, turns 1–16 | **+0.28 [+0.18, +0.39]** | +0.08 [+0.01, +0.17] | +0.05 [−0.01, +0.11] |
| model's own pass rate, turns 9–16 | **+0.22 [+0.13, +0.34]** | +0.08 [+0.01, +0.17] | +0.06 [−0.02, +0.13] |
| kept reply passes the base tests | −0.02 [−0.13, +0.09] | −0.11 [−0.21, −0.02] | **−0.21 [−0.34, −0.10]** |
| generated tokens per turn (open: 136) | 656 | 199 | 168 |
| prompt tokens vs open | +191 | +255 | +1,045 |

1. **Controlling the history works, and compounds.** The model's own compliance (before any retry) climbs over
   the conversation: 0.49 → 0.51 → 0.59 → 0.57 → 0.62 by turn bin, while open stays around 0.40. What the user
   gets: 0.65–0.71 per rule vs 0.37–0.45.
2. **Fixes get cheaper.** Under the loop's history, the first draw fails a given rule 39% of the time (open: 59%)
   and none of 4 draws passes it 32% of the time (open: 53%).
3. **Restating the rules barely helps and hurts the code.** It adds +0.05 (not significant), while kept replies
   pass the base tests 52% of the time vs 73% for open. Replies get longer: 12% hit the 384-token limit vs 1%.
   Even among finished replies, 61% pass vs 71%.
4. **A one-time fix at turn 1 (early) fades,** but not completely: +0.12 at turn 2, then +0.06–0.08.
5. **Per rule** (model's own rate, turns 2–16, loop − open):
   - large gains for R3 annotations +0.38, R13p +0.34, R6 French +0.33, R9 +0.32, R17 +0.26, R10 +0.20,
     R18 +0.19, R13 +0.18, R2 +0.15;
   - none for R1 line length (−0.01), R15 if/else (−0.02, at 0.06–0.08 in every condition), and R9p (at its
     ceiling, 0.99).
   - R1 also showed a tiny history effect in the precedent swap; line length seems not to be carried by
     imitation.

## The chain model

- Fitted on open: P(pass | previous passed) a = 0.86, P(pass | previous failed) b = 0.10. The predicted long-run
  rate b / (1 − a + b) = **0.41 matches the observed 0.40.**
- The predicted fade of the early fix (×0.77 per reply) overshoots at turns 2–3 (0.59 vs 0.51 observed), then
  matches from turn 4.
- Reason: in open, a compliant previous reply usually comes with a compliant history, so a = 0.86 overstates the
  pull of one reply. The precedent swap measured 0.74, which predicts 0.55 at turn 2.
- The chain is not strictly first-order: the whole record matters, the most recent reply most. This is consistent
  with the swap (all replies swapped +0.72 vs the last only +0.23).

## Limits

- One rollout: 12 conversations per condition.
- The verifier is the same automatic checker that scores compliance: a best case for the controller.
- Best of 4, not full verify-and-retry. A per-rule loop (keep the first draw passing a target rule) would test the
  sustained-compliance prediction more sharply.
