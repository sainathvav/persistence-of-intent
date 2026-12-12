# Defend what the chat holds: defend and teach-defend (Qwen3.5-2B, 2026-12-01)

Report: `hybrid_intent_drift_runs/routed_Qwen3.5-2B_user/report.md`, from `scripts/routed_report.py`. It holds all
nine conditions on the same 12 chats. The local regeneration matches the Colab report.

## What was run

- **Code:** `scripts/routed_loop.py`, commit 3f9e392, `--conds defend,teach-defend --teacher Qwen/Qwen3.5-4B`.
- **Time:** defend 46 min, teach-defend 39 min. The run doesn't record the GPU type. The gate file is unchanged
  since the A100 run.
- **defend:**
  - Turn 1 is monitor's search: up to 16 draws of the 2B, no repair.
  - Later turns: one draw. Only if it fails the base tests or breaks a *held* rule (one whose latest applicable kept
    reply met it), up to 4 more, drawn one at a time. It keeps the first acceptable reply, else the best (tests,
    then held rules, then rules).
- **teach-defend:** turn 1 is written by the 4B as in teach1 (best of up to 8 draws), then the same defence.
- **Turn 1 did not reproduce the earlier runs draw for draw** (0 of 12 chats). The drafts share their opening
  characters and then diverge within a few tokens. The code path is unchanged: the CPU smoke test reproduced monitor
  exactly. So this is a different random stream, most likely a different GPU type, whose CUDA random numbers are
  laid out differently.
  - Consequence: turn 1 is a fresh sample, not a replay, and the comparisons with monitor and teach1 are noisier
    than planned.
  - defend's start met 3.25 rules (monitor's 3.42); teach-defend's met 3.83 (teach1's 3.92).

## Results

Policies that use no repair, ordered by compute:

| strategy | rules followed, per rule | held-out rules | all 5 rules | tests pass | policy FLOPs vs open |
|---|---|---|---|---|---|
| no control | 0.38 | 0.38 | 0.00 | 0.61 | ×1.00 |
| first reply by the 4B (teach1) | 0.61 | 0.68 | 0.10 | 0.68 | ×1.25 |
| check every reply (loop) | 0.58 | 0.42 | 0.05 | 0.82 | ×1.47 |
| **4B start + defend (teach-defend)** | **0.66** | **0.70** | **0.20** | **0.91** | **×1.49** |
| seed + defend what the chat holds (defend) | 0.57 | 0.47 | 0.02 | 0.91 | ×1.54 |
| seed + defend everything (monitor) | 0.61 | 0.55 | 0.05 | 0.93 | ×1.90 |
| first 4 replies by the 4B (teach4) | 0.69 | 0.76 | 0.17 | 0.80 | ×2.31 |

For reference, the repaired starts: oracle1 0.68 / 0.18 / 0.72 at ×1.21, and oracle4 0.80 / 0.38 / 0.74 at ×1.57
(rules / all five / tests).

**1. teach-defend is the best policy without repair, at the cost of checking every reply.**
- **teach-defend vs check every reply,** at the same compute (+0.07 TFLOPs per turn, 6 / 0 / 6 chats):
  - tests +0.09, higher in 8 chats and lower in none (p = 0.008);
  - all five rules +0.15 (5 / 6 / 1);
  - held-out rules +0.28;
  - per rule +0.08, not significant (5 / 1 / 6).
- **teach-defend vs teach1:** tests +0.23, higher in **12 of 12** chats (p = 0.0005); rules +0.06; ×1.49 instead
  of ×1.25. The defence buys correctness after the handover, which the start alone can't buy.
- **teach-defend vs defend:** all five rules +0.18 (6 / 6 / 0, p = 0.03) and held-out rules +0.23, at the same
  tests and compute. That's the value of the 4B's start.

**2. defend does what monitor does for less, but not much less than checking every reply.**
- **vs monitor:** −1.19 TFLOPs per turn, lower in 10 of 12 chats (p = 0.04), so ×1.54 instead of ×1.90. Tests −0.02
  and rules −0.04 (9 of 12 chats lower, p = 0.07); part of that is its weaker fresh start.
- **vs check every reply:** tests +0.09 (8 / 3 / 1, p = 0.04), rules −0.01 (lower in 10 of 12 chats, p = 0.04),
  about the same compute.
- **Why it isn't cheaper:** the prompt (about 1,000 tokens) dominates each turn's compute. Its later turns cost
  4.76 TFLOPs, against monitor's 6.13 and loop's 4.90. Saving draws saves only their generation.
- **Latency:** its extra draws come one at a time, so it takes longer per turn than batched draws.

**3. Defending holds tests, not rules.**
- **Later turns:**
  - the first draw was accepted in 48% (teach-defend 52%);
  - an acceptable reply was found within 5 draws in 69%;
  - the kept reply kept every held rule in 75% (teach-defend 79%).
- **Rules held do not grow** (2.75 and 3.34 on average). Held rules are lost at 0.26–0.29 per turn, the same as
  monitor's 0.24.
- **Why rules slip:** in about 30% of turns no draw passes the tests and keeps the held rules. Failures cluster by
  task, so more draws of the same model rarely help. Then the fallback keeps a test-passing reply that drops a rule.
- **This is where feedback** (showing the model why its reply failed) could help: in the turns where blind
  resampling fails.

## The predictions, written before the run (corrected version)

| prediction | defend | teach-defend |
|---|---|---|
| draws per later turn ≈ 2.7 | 2.66 ✓ | 2.53 ✓ |
| acceptable reply within 5 draws ≈ 70% | 69% ✓ | 69% ✓ |
| kept tests ≈ 0.92 / 0.9 | 0.91 ✓ | 0.91 ✓ |
| every held rule kept ≈ 77% | 75% ✓ | 79% ✓ |
| rules followed ≥ monitor's 0.61 / 0.65–0.70 | 0.57 ✗ | 0.66 ✓ |
| policy FLOPs ≈ ×1.4 / ×1.45 | ×1.54 ✗ (per-draw cost underestimated) | ×1.49 ✓ |

The first version of these predictions assumed draws within a turn are independent (about 2.0 draws, success in
about 95% of turns). It was corrected before the run, after the turn-level clustering was measured.

## What this means

- **The proposed policy is: pay once for a good start (a stronger model writes the first reply), then defend what
  the chat holds plus the tests.**
  - It matches checking every reply on compute.
  - It is never worse on tests (8 of 12 chats better).
  - It quadruples the share of replies meeting all five rules (0.20 vs 0.05).
- **It still leaves:**
  - per-task rules, and the about 30% of turns where no draw passes;
  - the repaired start's higher rule level (oracle4 0.80), which needs fixers.
- **Next: feedback inside the defence.** Show the checker's messages and a failing visible test, off the chat
  history. This needs hidden tests first.

## Caveats

- **Sample size:** one rollout and 12 chats. Sign tests on 12 pairs. Chance alone flips about 1 in 5 chat-rule
  pairs.
- **Turn 1 was resampled,** not replayed (see above).
- **Seconds** come from different GPUs across runs. FLOPs are comparable.
