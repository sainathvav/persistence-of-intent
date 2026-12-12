# 6. Next steps

State on 2026-11-26. Project due about December 5.

## Priority 1: needed for the write-up

0. ~~Intent direction, step 1~~: **done 2026-12-06, negative** (`runs/runs_v12/intent_direction_summary.md`). No
   class passes the gate (pooled 0.54 joint / 0.50 dm vs 0.93 for the previous label), so step 2 does not run.
   The read position works: the rule line reads at 1.00. But the previous reply's label reads only at 0.58–0.68, and
   the outcome direction is that weak memory trace. Optional: a point-of-use probe (see the summary).

   Original entry: **Intent direction, step 1 (built 2026-12-06).** Is there one direction per rule that a good history
   sets and that decides the next reply? Proposal: `docs/intent_direction_proposal.md` (follows
   `docs/history_direction_plan.md`).
   - *Data:* the runs already hold 530 groups where the same chat, turn and rules give ≥ 3/4 under one history and
     ≤ 1/4 under another. 142 of them have last replies with the same label (memory vs decision).
   - *Run:* the paste-in cell in `03_running_experiments.md`. It prefills 1,555 contexts with no sampling; the
     report runs on the CPU.
   - *Gate:* a class passes if the joint fit or dm reaches 0.75 paired accuracy on held-out chats and beats its
     permutation null.
   - *Next:* step 2 (clamp / ablate in bits) for the classes that pass.

1. ~~Run the feedback loop~~: **done 2026-11-26** (1 rollout; `runs/runs_v5/feedback_loop_summary.md`). Two
   optional follow-ups:
   - a second rollout into the same folder (`LOOP_ROLLOUTS = 2`; about 2 h; tighter intervals);
   - a **per-rule loop**: keep the first draw passing one target rule, one conversation per (session, rule), reusing
     the open conversations as the baseline. A full spec is out of reach for this model, so this is the sharp test
     of "a compliant history sustains itself". Needs a small extension of `scripts/feedback_loop.py`.
2. ~~Run U4 (state re-injection)~~: **done 2026-11-26** (`runs/runs_v6/u4_injection_summary.md`). γ = 1 gives
   +0.09 on average and R6 (French) 0.16 → 0.93, with 26 points less correct code; γ = 2 and 4 hurt. Optional
   follow-ups, about 40 min per condition:
   - ~~`inject0.5` and `inject1:R1+R2+R6`~~: **done** (`runs/runs_v7/u4_followup_summary.md`). Half dose is the best
     average (+0.11); the fading-only footprint gives French in every chat but still switches other rules off;
   - loop + inject1, the complement to the repair below (which has no repair for R2 or R6).

   - **Push analysis (built 2026-11-30, `scripts/push_analysis.py`):** teacher-forced, so it cannot re-roll a
     chat. It asks whether each top-up pushes toward its rule, away from the other rules and from correct code, and
     at what strength a reply would flip (γ*). **Done 2026-11-30** (`runs/runs_v8/push_analysis_summary.md`).
     Per-rule strengths: French ≈ 1.7, type annotations ≈ 2; exact-text rules can't be reached. Only a generation
     run could price a calibrated multi-rule top-up's correctness cost; optional.

   - **Routed controller (built 2026-11-30, `scripts/routed_loop.py`):** the verify-and-repair loop (Thm 5.5) with
     Post = rules + base tests; repair first, then redraws, with a top-up of a failing rule's own trace when the
     router says so. Routers: a cached table (inductive) vs a per-chat activation sensor (transductive), plus a
     no-top-up ablation. Fresh chats (seed 200) mix the core 12 with held-out rules R1p, R2p, R4, R10p, R18p and
     R12; repairs were added for R1p, R4, R10p and R18p (real E1 replies: 75/77 fixed, tests kept). Run the cell in
     `03_running_experiments.md`.

   - **No-repair policies (built 2026-11-30):** `seed<n>` (correct the first n replies by search, then let the
     chain run) measures what a correct prefix buys; `monitor` (seed, then defend: redraw only on a failure) is
     the cost-minimizing policy the chain implies, with an optional stronger model (`--teacher`) for failed
     searches. Same script and chats as the routed run.
     **First run done 2026-12-01** (open, loop, oracle1, oracle4, monitor; `runs/runs_v9/prefix_policies_summary.md`):
     a corrected start is the best buy, but it came from the repair, and monitor's all-rules target is out of reach
     (4.9 draws per turn). Next, in the same folder with `--conds`: `seed1`, `seed4` (best of 16 without repair; does a
     partial start carry over rule by rule?) and a `defend` monitor (redraw only when a reply loses a rule the
     previous kept reply met, or fails the tests). Optional: `--teacher` on an L4.
     **Stronger-model start (`teach<n>`, built 2026-12-01):** Qwen3.5-4B writes turns 1..n (best of up to 8 draws,
     no repair), then the 2B continues alone. It replaces the repair as the way to buy a correct start; compare with
     oracle<n> (what a repaired start buys) and loop. Cell in `03_running_experiments.md`; needs an L4.
     **Done 2026-12-01** (`runs/runs_v10/teacher_start_summary.md`): three quarters of the repaired start's gain, no
     fixer; one 4B reply costs ×1.25, four cost ×2.31. Open: the 4B's best draft with the fixable rules repaired, and
     `defend` for what a start can't buy (per-task rules, correctness after the handover).
   - **Defend (built 2026-12-01):** `defend` (monitor's turn 1) and `teach-defend` (teach1's turn 1). At later
     turns they redraw, one draw at a time and at most 4, only when a draw fails the tests or breaks a held rule.
     **Predictions, written before the run.**
     - **Corrected before the run:** a first version assumed draws within a turn are independent (46–48% of plain
       draws meet tests + held rules), which gave about 2.0 draws and success in about 95% of turns. They aren't:
       a hard task makes all draws fail together.
     - **Re-estimated on monitor's own 5-draw turns, applying defend's rule:**
       - an acceptable reply within 5 draws in about 70% of turns;
       - about 2.7 draws per later turn, against monitor's 4.9;
       - kept tests about 0.92 (the fallback prefers tests);
       - every held rule kept in about 77% of turns;
       - rules followed at or above monitor's 0.61;
       - policy FLOPs about ×1.4 (monitor ×1.90, loop ×1.47).
     - **teach-defend:** rules about 0.65–0.70, tests about 0.9, about ×1.45.
     - **Done 2026-12-01** (`runs/runs_v11/defend_summary.md`). 4 of 6 defend predictions held (rules 0.57 and
       ×1.54 missed); all 3 teach-defend predictions held. teach-defend is the proposed policy.
     - **Next:** hidden tests (reference solutions plus random cases for the 32 tasks), then `defend-fb`. It feeds
       the checker's messages and one failing visible test back, off the chat history, at defend's budget, aimed at
       the ~30% of turns where no draw passes.
     - **Alternative or addition: `teach-defend-prune`** (2026-12-01, `docs/topup_and_gravitational.md`; not built).
       This is the gravitational repo's "fold", adapted to precedent.
       - **Rule:** when the fallback keeps a reply that breaks a held rule (21–25% of later turns), the user still
         gets it, but the model's context drops that exchange, and the rule stays held.
       - **Why:** the next first draw now meets the dropped rule only 0.28–0.40 of the time, vs 0.92–0.94 when it
         was kept.
       - **Predictions:** held rules lost per turn 0.26–0.29 → about 0.15; rules +0.03 to +0.08 over
         teach-defend; tests unchanged.
       - **Open choice:** R17 (`# reply N`) needs a placeholder exchange or a stated reply number.
     - **Top-up as a baseline: dropped for the routed chats.** French is never broken there. If the talk needs the
       style-rule story, compare on the t-chats: a checked turn-1 search with top-up draws vs without. That needs a
       small build.

   The design notes below are kept for the write-up.
   - **Footprint size:** ΔS₀ covers all of a session's rules, and it is about 40% of the state's size in the median
     head at age 0. So γ = 1 restores the footprint's original size, and γ = 4 is the saturation regime (injected
     part larger than the state). Expect an inverted U, and watch the base tests.
   - **Smoke test:** `inject0` reproduced `open` exactly (Qwen3.5-0.8B on CPU).
   - **Prediction** (`docs/u4_u5_state_controls.md` §4): weak late in a chat, because the same footprint buys 4–18×
     less behaviour once a history exists. Perhaps some effect early. Per rule, R1, R2 and R6 should move most. The
     chain amplifies a small per-reply nudge about 2.2×.
   - **Still open:** ask the instructor (proposal §10, question 3) whether hidden-state actuators are in scope.
   - **U2, CFG** (amplify the rule against a rule-free context) is only a sketch:
     - two caches, F and A;
     - a manual batched decoding loop with logits `(1 + γ) · l_F − γ · l_A`, temperature 0.8, per-row EOS;
     - unit test: with γ = 0 and greedy decoding it must equal `sample(..., temperature=0)`;
     - cost about 2× decoding.
   - **H6 (persistence of an injected edit)** needs a teacher-forced measurement (inject into the rule-free context
     and track the edit with D1). It is not built.
2b. **Classical controls (2026-11-26), `docs/classical_controls.md`.**
   - The chain is identified and validated: fitted on open, it predicts every condition to within 0.02.
   - Draws within a context are locked (0/4 or 4/4).
   - Optimal policy structure: defend the good state; don't retry after a failure; repair instead.
   - A literature survey with verified citations.
   - **Repair** (`hid/repair.py`) fixes 80–100% of violations for 10 of the 12 rules offline (all-rule compliance
     1% → 60% on stored replies, no correctness loss).
   - Next GPU runs: `repair` and `defend+repair` conditions in the feedback loop (not implemented yet).
3. **Start the write-up now.** Suggested outline:
   1. Standing rules in hybrid models; the three questions.
   2. Setup and measures: sessions, checkers, four contexts and Shapley shares, per-string bits (Thm 2.11), the
      patch point.
   3. Where rules live (E1).
   4. Over a conversation (E2): behaviour stable; the rule's own effect collapses; filler shows turns, not
      tokens, are the clock.
   5. The causal test (precedent swap) and the chain.
   6. Inside the fading memory: D1–D3, decay vs erase vs refresh.
   7. Control (E4): open, restate, verify-and-retry, early, U4 (selective: it restores the fading-memory rule,
      causal support for §3), repair, priced by cost (handout Thm 5.5 for verify-and-retry).
   8. Discussion as a dynamical system: the conversation's compliance behaves like a chain driven by the most
      recent reply, so it is controllable through the history (closed loop) more than through the rule
      (input). Check every handout citation by number.
   9. Limitations (`02_results.md`, caveats).

   The deck's charts and tables can be reused as figures.

## Priority 2: strengthens the claims

4. ~~Precedent swap on Qwen3-1.7B~~: **done 2026-11-25.** Same history effect as the hybrid (+0.55); see
   `02_results.md`.
5. **Hand-check the checkers** on about 50 replies each, starting with French comments (R6), then line length
   and no-loops. The French checker has never been validated by hand.
6. **Check the derivations D1–D3 by hand** (a team member other than the author).
7. **More sessions for power** (optional). Build new transcripts with a different seed: run
   `scripts/build_transcripts.py --seed <new>` into a *new* folder, then E2 or the swap on it. The notebook
   doesn't expose the seed, so run the script from a cell.

## Priority 3: only if time allows

8. **E3-iv overwrite test (H3b):** sessions with key-matched distractors (e.g. user code full of `for` loops for
   the no-loops rule) vs length-matched neutral filler. Needs a new session variant in `hid/sessions.py`.
9. **E3-v intent updates (H7):** modify, revoke (key-matched vs paraphrased), introduce late. Needs new session
   variants.
10. E1 on Qwen3.5-0.8B (low value now). A Mamba-2 hybrid (E5) is out of scope.

## Admin

- Add teammates as collaborators on `sainathvav/hybrid-intent-drift`, and share the Drive folder
  `hybrid_intent_drift_runs`.
- Share the deck from its Share menu and replace the "[Team names]" placeholder on the cover. Any exported PDF of
  the deck from before 2026-11-25 evening is out of date (it lacks the causal-test slides).
- Each teammate needs their own `GH_TOKEN` secret in Colab, and Colab compute units for long runs.
- Ask the instructor the open proposal questions (§10). Question 4 is now concrete: is "little behavioural drift,
  but the rule's own effect collapses and the history takes over" an acceptable main finding?

## Suggested schedule

| dates | work |
|---|---|
| Nov 26–27 | decide on U4 / U2 and ask the instructor; start the write-up (the loop is done) |
| Nov 27–29 | analyze E4; implement and run U4 / U2 if approved; hand-check checkers |
| Nov 30 – Dec 3 | write-up draft with figures; fill gaps |
| Dec 4–5 | revise and submit |
