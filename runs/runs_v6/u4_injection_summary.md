# U4: re-injecting the rules' trace into the fading memory (Qwen3.5-2B, 2026-11-26)

Full report: `hybrid_intent_drift_runs/loop_Qwen3.5-2B_user_f0/report_local.md` (seven conditions in one folder).

## What was run

- **Conditions** `inject1`, `inject2`, `inject4`, added to the E4 feedback-loop folder from `runs_v5`, with code
  bc4efc2 on Colab L4 in float32, taking about 2 h for all three.
- **The same 12 sessions, 16 turns, K = 4 draws and seeds** as open, loop, early and restate, so all seven
  conditions are paired.
  - Sanity check: at turn 1 the model's own pass rate is identical for open, loop and restate, as it must be with
    shared seeds.
- **The injection:** the footprint ΔS₀ is taken once per chat, as all GDN states at the end of the rules block
  with the session's rules minus without them. Before every reply, S ← S + γ·ΔS₀ is applied to the state at the
  end of the prompt. Nothing else changes: the rules stay in the first message and no draw is selected.
- **Size:** at the reply, γ = 1 injects 0.47 of the state's norm in the median head (max 1.8), γ = 2 injects 0.94,
  and γ = 4 injects 1.9 (max 7.8).

## Headline (difference from open, 95% CI over sessions)

| | loop | restate | inject1 | inject2 | inject4 |
|---|---|---|---|---|---|
| kept reply, per-rule pass rate, turns 1–16 | **+0.28 [+0.18, +0.39]** | +0.05 [−0.01, +0.11] | +0.09 [+0.00, +0.20] | −0.04 [−0.16, +0.10] | −0.13 [−0.29, +0.04] |
| model's own pass rate, turns 2–16 | **+0.20 [+0.11, +0.31]** | +0.06 [−0.00, +0.12] | +0.08 [−0.01, +0.18] | −0.04 [−0.17, +0.10] | −0.13 [−0.29, +0.03] |
| kept reply passes base tests | −0.02 [−0.13, +0.09] | −0.21 [−0.34, −0.10] | **−0.26 [−0.34, −0.17]** | **−0.52** [−0.64, −0.40] | **−0.73** [−0.82, −0.63] |
| generated tokens per turn (open 136) | 656 | 168 | 167 | 203 | 146 |
| extra prompt tokens the control adds | 0 | ≈ +1,000 | 0 | 0 | 0 |

1. **Compliance is an inverted U** that peaks at γ = 1 or below. Correctness falls at every dose.
2. **At γ = 1, U4 matches restating the rules** (+0.09 vs +0.05) at no prompt cost. It loses about as much
   correctness (−0.26 vs −0.21).
   - **H5** ("U4 ≥ 80% of U1's restoration at < 5% of its cost") **holds on the point estimates**. But the
     intervals overlap, and both controls are weak.
   - Checking each reply (loop) still dominates: +0.28 with no correctness loss, at 4.8× the generation.

## Per rule: the gain goes to the rules that live in fading memory

The model's own pass rate, turns 2–16, as the difference from open (CI over the sessions that have the rule):

| rules (E1 GDN share) | loop | restate | inject1 | inject2 | inject4 |
|---|---|---|---|---|---|
| **French comments R6** (0.88) | +0.34 [+0.02, +0.70] | +0.49 [+0.08, +0.86] | **+0.74 [+0.34, +0.98]** | +0.31 | +0.23 |
| fading group R1, R2, R6 (0.35–0.88) | +0.15 [+0.01, +0.30] | +0.19 [+0.00, +0.39] | **+0.25 [+0.09, +0.47]** | +0.20 [+0.06, +0.33] | +0.20 [−0.02, +0.45] |
| exact group R9, R10, R13, R18 (0.03–0.18) | **+0.22 [+0.05, +0.42]** | −0.00 | +0.01 [−0.19, +0.19] | −0.10 | **−0.27 [−0.55, −0.06]** |
| R3, R9p (0.28–0.32) | +0.21 | −0.02 | −0.01 | −0.17 | **−0.36 [−0.65, −0.08]** |
| R13p, R15, R17 (0.06–0.26) | +0.21 | +0.06 | +0.05 [+0.00, +0.13] | −0.08 | −0.12 |

- **R6 (French comments) goes from 0.16 to 0.93.** That is the largest gain for any rule under any control.
  - The two sessions where open never writes French (t002: 0/60 draws; t011: 0/56) reach 60/60 and 47/60, and
    t007 goes from 0/35 to 33/35.
  - The gain holds to the end of the chat (turns 9–16: 0.88 vs 0.17).
- **The control works through the reply itself, not only through the history.** Under inject1, a reply right
  after a failed R6 reply passes 0.75 of the time (n = 4) vs 0.00 in open (n = 43). For R1 and R2 the recovery
  rate rises a little (0.24 → 0.34 and 0.47 → 0.57).
- **Pooled over rules,** the chain fitted on open predicts inject1 and inject2 to within 0.02. So most of the
  average gain travels through the history. It overpredicts inject4 (0.32 vs 0.28), which means the damage goes
  beyond the chain. (Source: `scripts/control_theory_analysis.py` on this folder.)
- **Rank correlation** between E1's GDN share and each rule's gain over open is +0.34 at γ = 1, +0.42 at γ = 2
  and +0.52 at γ = 4 (permutation p = 0.29, 0.17, 0.08; 12 rules). The direction is as predicted, but it is not
  significant. The other controls show none (loop −0.23, restate +0.22).
- **At high γ the attention-carried rules collapse,** even after a compliant reply:
  - R9 (docstring starts "Return") falls 0.56 → 0.02;
  - R17 (`# reply N`) falls 0.39 → 0.04;
  - R13 (raise on empty) falls 0.60 → 0.08;
  - R9p falls 0.99 → 0.38.

  An injected state larger than the state itself overrides what the exact memory supplies. R1's and R2's gains at
  γ ≥ 2 partly come from broken code: an empty function has short lines and no loops.

**Reading.** Restoring the fading memory restores the rule that lives there. U4 lifts the French-comments rule
from 0.16 to 0.93, but does nothing for exact-text rules such as `# end` or the docstring tag. This is causal
evidence for E1's "where" map. It also answers the U4 note's pessimistic prediction ("weak late"):
- **on average it held** (+0.06 to +0.08 after turn 2, like the early fix);
- **for the most GDN-carried rule it failed:** R6 stays near 1.0 to turn 16.

## Why correctness drops

| kept replies | open | restate | inject1 | inject2 | inject4 |
|---|---|---|---|---|---|
| pass the base tests | 0.73 | 0.52 | 0.47 | 0.22 | 0.00 |
| run but give wrong answers | 0.22 | 0.24 | **0.43** | 0.53 | 0.26 |
| cut off at 384 tokens | 0.01 | 0.15 | 0.08 | 0.24 | 0.21 |
| no target function / syntax error | 0.04 | 0.09 | 0.01 | 0.01 | **0.50** |

- **At γ = 1 the code still runs, but more of it is wrong.** This is not truncation: the injected state disturbs
  the task computation itself.
  - The loss shows up in every session (−0.06 to −0.49 per session).
  - It is worst in the two sessions with both R6 and R13p (return None on empty), where restating the rules also
    collapses correctness.
- **At γ = 4 the model breaks down:**
  - no reply passes its tests;
  - half have no function or don't parse;
  - some repeat `# end` dozens of times, echoing a rule's verbatim payload.

## Caveats

- **One rollout, and 5 sessions per rule.** Compliance locks in per session, so per-rule outcomes are close to
  binary per session, and the intervals are wide.
- **ΔS₀ is the footprint of all five rules at once,** so the control cannot target one rule. The gains on fading
  rules and the losses on exact ones come from the same edit.
- **The scope question is still open:** whether hidden-state actuators count as in scope (proposal §10, Q3).
- **H6** (persistence of an injected edit) is still untested. It needs teacher forcing; this run re-injects at
  every turn.

## Options from here (about 40 min per condition on an L4)

1. **`inject0.5`** (and perhaps `inject0.25`): find out whether R6's gain survives at a dose that costs less
   correctness. The code already parses any γ.
2. **A footprint of the fading rules only** (ΔS₀ from dropping R1, R2 and R6, not the whole block). This would
   help those rules without disturbing the exact ones. It needs a small extension (`inject<γ>:<rules>`).
3. **loop + inject1:** does the nudge make retries cheaper? It is the complement to the deterministic repair
   (commit dd067d4), which fixes 10 of 12 rules but has no repair for R2 or R6, the two rules U4 helps.
