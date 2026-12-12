# U4 follow-up: half dose, and the fading rules' footprint only (Qwen3.5-2B, 2026-11-26)

Full report: `hybrid_intent_drift_runs/loop_Qwen3.5-2B_user_f0/report_local.md` (nine conditions, one folder).
The first U4 run is summarized in `runs/runs_v6/u4_injection_summary.md`.

## What was run

- **Two conditions** added to the same feedback-loop folder, code ba87626, Colab L4, float32, about 70 min in
  all. Same 12 sessions, 16 turns, K = 4 draws and seeds as every other condition.
  - **`inject0.5`:** half of the all-rules footprint, 0.24 of the state's norm in the median head.
  - **`inject1:R1+R2+R6`:** only the footprint of the rules that live in fading memory (line length, no loops,
    French). It is measured as the state with all the session's rules minus the state with those three dropped.
    - At the reply this is 0.15 of the state's norm: a third of `inject1`'s edit.
    - The three sessions with none of these rules (t001, t005, t010) get no edit, and their replies are
      identical to open's (checked).
- **`inject2:R1+R2+R6`** was not run.

## Headline (difference from open, 95% CI over sessions)

| | loop | restate | inject0.5 | inject1 | inject1:R1+R2+R6 |
|---|---|---|---|---|---|
| edit size, median head | – | – | 0.24 | 0.47 | 0.15 |
| kept reply, per-rule pass rate, turns 1–16 | **+0.28 [+0.18, +0.39]** | +0.05 [−0.01, +0.11] | **+0.11 [+0.03, +0.22]** | +0.09 [+0.00, +0.20] | +0.03 [−0.09, +0.16] |
| model's own pass rate, turns 2–16 | +0.20 [+0.11, +0.31] | +0.06 [−0.00, +0.12] | +0.10 [+0.02, +0.21] | +0.08 [−0.01, +0.18] | +0.02 [−0.09, +0.15] |
| kept reply passes base tests | −0.02 [−0.13, +0.09] | −0.21 [−0.34, −0.10] | −0.17 [−0.31, −0.05] | −0.26 [−0.34, −0.17] | −0.14 [−0.29, +0.01] |
| own pass rate, R6 (French) | +0.34 | +0.49 | +0.25 [+0.00, +0.66] | +0.74 [+0.34, +0.98] | **+0.80 [+0.37, +1.00]** |
| own pass rate, R1, R2, R6 | +0.15 | +0.19 | +0.13 [+0.02, +0.30] | +0.25 [+0.09, +0.47] | +0.26 [+0.07, +0.49] |
| own pass rate, R3, R9p | +0.21 | −0.02 | −0.05 | −0.01 | **−0.32 [−0.71, −0.07]** |
| replies cut off at 384 tokens | 0.066 | 0.118 | 0.033 | 0.068 | 0.122 |

1. **Half dose is the best injection on average.** It gives +0.11, the only U4 condition whose interval for the
   model's own rate excludes zero, and costs 17 points of correctness instead of 26.
   - But it does not turn French on: 2 of the 4 sessions that write comments still never do.
   - Its gains are spread over other rules, and it switches nothing off.
2. **The fading rules' own footprint, at a third of the edit, turns French on in every session that writes
   comments:**
   - t002 goes from 0/60 to 60/60, t007 from 0/35 to 20/20, t011 from 0/56 to 56/60, and t003 from 24/28 to
     60/60;
   - the fifth session, t006, writes no comments at all.

   So the French gain comes from the rule's own trace, not from the size of the edit.
3. **Targeting did not remove the side effects. Other rules in the same chats switch off:**
   - docstrings (R9p) in t003 (60/60 → 7/60) and t009 (60/60 → 0/60);
   - type annotations (R3) in t007 (60/60 → 0/60).

   In t009 the model swaps its loop for recursion (no-loops passes) and drops the docstring. This looks like the
   boosted rules crowding out the others more than state damage, but that is a reading, not a test. Line length
   (R1) does not move under any injection.

## The clearest summary: which chats switch a rule on or off

Compliance locks in per chat: most (session, rule) pairs sit near 0/60 or 60/60 under every condition. So a
control's effect is mostly which pairs it switches. The table counts the pairs whose own pass rate over turns 2–16
moves by at least 0.5 from open (60 pairs; a pair is skipped when fewer than 8 draws apply).

| condition | fading rules (R1, R2, R6): on / off | other rules: on / off |
|---|---|---|
| loop | 2 / 0 | **12 / 1** |
| restate | 3 / 1 | 3 / 1 |
| inject0.5 | 1 / 0 | 4 / 0 |
| inject1 | 3 / 0 | 3 / 2 |
| inject1:R1+R2+R6 | 3 / 0 | 3 / 4 |
| inject2 | 1 / 0 | 5 / 10 |
| inject4 | 3 / 0 | 3 / 15 |

**Reading:**
- **Injection never switches a fading-memory rule off.** It switches the other rules off more often as the dose
  grows. The fading-only footprint still switches some off in the chats it edits.
- **Checking each reply switches 12 other-rule pairs on and only 1 off.** No injection comes close.

## Bottom line for the write-up

**What works:** the fading memory is a real lever for the rule that lives there. A small edit made of that rule's
own trace switches French comments on in every chat that has comments, and keeps them on for 16 turns. It costs
almost no compute. This is the causal counterpart of E1.

**Its limits:**
- **It is blunt:**
  - every dose costs 14–26 points of correctness;
  - it switches other rules off in the same chats;
  - its best average (+0.11 at half dose) is far below checking each reply (+0.28, no correctness loss).
- **As a control,** the history (verify-and-retry, or repair) remains the lever to use.

## Caveats

- **Chance alone flips about 1 in 5 chat-rule pairs.** Two independent no-control runs of the same 12 chats (the E2
  transcript and the feedback loop's `open`, different seeds) disagree by ≥ 0.5 on 12 of 58 pairs (7 on, 5 off).
  Shared seeds stop pairing two conditions once their replies diverge, so a single chat switching under a control is
  partly a re-roll. Directed counts beat this: the loop switches 17 on and 0 off; top-ups ×2/×4 switch 11 and 15
  other-rule pairs off. Top-ups at ×0.5–×1 on non-target rules are within chance. Almost every switch happens at the
  first reply and then holds (2026-11-30 check, kept reply, turns 2–16).
- **One rollout:**
  - each rule is in 4–5 sessions, and outcomes are switches of whole sessions;
  - the intervals are wide;
  - a single flipped chat moves a rule by 0.2.
- **French comments can pass by having no comments.** The rule counts as not applicable then (t006).
- **The French checker has not been hand-validated.** The U4 headline rests on it.
