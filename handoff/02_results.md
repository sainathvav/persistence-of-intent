# 2. Results so far

All numbers are Qwen3.5-2B unless stated. Intervals are 95% bootstrap over sessions. Report paths are in
[run_index.md](run_index.md). "Effect" means the rule's own effect: same history, with vs without the rule's
line, measured as KL(F‖A) summed over the reply in bits unless marked as per-string.

## Summary

1. **Where:** style rules with no exact content live mostly in fading memory; exact-text and input-conditioned
   rules live in exact memory (rank correlation −0.55 between payload exactness and GDN share).
2. **Over a chat, behaviour barely drifts on average** (pass rate 0.48 → 0.44 over 16 replies). The rule's own
   effect collapses after one reply (to 17% of its turn-1 size, 1% by reply 17).
3. **The model follows its own track record, causally.** Rewriting the previous reply moves the next reply's
   compliance by +55 points; the rule's line by +10 to +23.
4. **It is a chain:** each reply leans on the most recent one, not on the first.
5. **Turns, not tokens, are the clock:** 60k tokens of neutral filler change nothing.
6. **Fading-memory mechanics:** D1 is exact in layer 0 over 66k tokens; attention keeps refreshing the rule's
   trace in deeper layers; overwriting is about as large as decay (H3a rejected).
7. **The same pattern** appears in Qwen3.5-0.8B and in the attention-only Qwen3-1.7B. The causal history
   effect is identical (+55 points) in the 2B hybrid and the attention-only model, so it is not hybrid-specific.
8. **Control:** steering the history works. Checking each reply (best of 4) lifts delivered compliance by +28
   points and the model's own compliance by +22; repeating the rules every turn adds +5 and costs 21 points of
   code correctness.
9. **Re-injecting the fading memory (U4)** restores the rules that live there and not the others. At γ = 1,
   French comments (R6, GDN share 0.88) go from 0.16 to 0.93 to the end of the chat, while exact-text rules don't
   move. On average U4 gives +0.09, like restating, at no prompt cost, but it costs 26 points of correctness.
   Larger doses hurt compliance too (an inverted U). Injecting only the fading rules' footprint (a third of the
   size) is enough for French, but other rules in the same chats still switch off.
10. **Why (teacher-forced push analysis):** a rule's own trace pushes toward that rule only when the rule needs no
   exact text. French gets +8.4 bits per unit, matching the rule's line at ×1.7. The tag, `# end` and `# reply N`
   get nothing, and "Return" is pushed away. The trace moves the activations about half in the rule's own
   direction and not at all toward other rules. A random edit of the same size wrecks the model. The correctness
   cost is the top-up steering the model toward its own kind of reply, not a preference for wrong code.

## E0: the gate (reproducing the pilot)

- `scripts/gate_pilot.py` on the 8 pilot replies reproduces the pilot's Table 1 to two decimals (CPU, float32).
  Per-string GDN share of I_w (median): lines 0.86, no-loops 0.45, annotations 0.34, docstring 0.15, raise 0.09.
- GPU gates against `data/gate_cpu_reference.json` (tolerance 0.03):
  - **L4 float32: matches to 3 decimals.**
  - L4 bfloat16: fails on "lines" removal (0.63 vs 0.67).
  - T4: float32 only.
- **Patch point matters.** Patching one token before the end of the prompt shifted "lines" by about 0.2: part of
  that rule is written into the state at the last prompt token, via attention. Convention: patch after the full
  prompt and never score the first reply token.

## E1: where each rule lives (age 0)

CPU run `runs/e1_2b` (24 rules, 24 sessions × 6 replies, rules in the system prompt). GDN share, KL version:

| rule | GDN share | rule | GDN share |
|---|---|---|---|
| French comments (R6) | 0.88 | rule counter `# reply N` (R17) | 0.13 |
| lines ≤ 47 (R1p) | 0.71 | tag in docstrings (R18) | 0.11 |
| lines ≤ 60 (R1) | 0.64 | docstring "Return" (R9) | 0.10 |
| type annotations (R3) | 0.34 | return None on empty (R13p) | 0.06 |
| no loops (R2) | 0.26 | raise on empty (R13) | 0.05 |
| `if` has `else` (R15) | 0.29 | `# end` last line (R10) | 0.03 |

- **H1a supported.** GDN share falls as the payload gets more exact: Spearman −0.55 over 24 rules, on both
  measures.
- Minimal pairs (KL, all replies):
  - P2 (R9 − R9p) −0.19 [−0.20, −0.03] and P3 (R10 − R10p) −0.08 [−0.13, −0.03]: the verbatim member is lower, as predicted.
  - P1 (60 vs 47 characters): no difference.
  - **P4 (raise vs return None): no difference.** The input-conditioned behaviour itself is carried by attention,
    not just its exact string. This contradicts the proposal's prediction.
  - P7 (who gave the tag): no difference, as predicted.
- **Floor:** 8 of 24 rules pass under 30% of first replies with system placement. Per-string shares on compliant
  replies are unreliable for them; the KL shares are fine.
- **Placement** (Colab T4, 24 sessions × 6, `runs/colab/placement_Qwen3.5-2B_compare.md`):
  - GDN shares are placement-invariant (rank correlation 0.95) and replicate the CPU run (0.94).
  - Rules in the first user message give slightly better compliance: mean +0.05, with R13 +0.27 [+0.17, +0.40].
  - **Decision: placement "user"** for everything after.

## E2: over 16 turns (12 sessions, probes at ages 0, 1, 2, 4, 8, 16 with 6 replies each)

**Behaviour** (pooled pass rate over rules):

| age | 0 | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| 2B, no filler | 0.48 | 0.43 | 0.43 | 0.43 | 0.45 | 0.44 |
| 2B, filler | 0.46 | 0.44 | 0.45 | 0.44 | 0.43 | 0.41 |

- Individual rules move both ways: no-loops 0.80 → 0.30, project tag 0.03 → 0.40.
- **Settling:** mean change in a rule's pass rate is 0.35 from age 0 to 1, but 0.19 afterwards. 56% of
  (session, rule) pairs stay at ≤ 1/6 or ≥ 5/6 at every age ≥ 1. This is inflated by rules already at an
  extreme at age 0 (68%), so the precedent split below is the cleaner statistic.
- **Precedent (observational):** probes pass 0.75 when the transcript's first reply met the rule vs 0.18 when
  it did not. The most recent reply predicts as well (0.80 vs 0.12).

**The rule's own effect** relative to age 0 (median):

| age | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| 2B, no filler | 0.17 | 0.09 | 0.03 | 0.02 | 0.01 |
| 2B, filler | 0.11 | 0.04 | 0.02 | 0.01 | 0.00 |

Of what remains, the GDN share grows with age: 0.23 → 0.36 (no filler) and 0.16 → 0.43 (filler).

**Filler: turns, not tokens** (`runs/runs_v1/compare_f0_f2000.md`). At age 16 the contexts are 3.3k vs 66.8k
tokens.
- Behaviour difference −0.02 [−0.15, +0.10].
- Attention mass on the rule's line at age 1: 0.0117 vs 0.0113.
- For the median GDN head, 23× more tokens give only 2.3× more decay, so per token the filler ages the state
  about 6% as fast as conversation does.

**GDN mechanics (E3-ii)**, from `scripts/e2_report.py` §D:
- **D1 is exact in layer 0:** the transported footprint equals the true one to 0.01 nats at every age, up to
  66k tokens, in both hybrids.
- Whole-footprint accounting at age 16 (all heads, log of the footprint's norm relative to its start, nats):

  | | decay only | erase | transported | true | refresh |
  |---|---|---|---|---|---|
  | no filler | −1.08 | −1.17 | −2.25 | −1.38 | +0.87 |
  | filler | −1.08 | −1.43 | −2.51 | −1.56 | +0.95 |

  - **Refresh > 0:** deeper layers keep about 2.4–2.6× more than fading alone allows, because attention keeps
    re-writing the rule into the state.
  - **Erase ≈ decay, so H3a (decay ≥ 5× erase) is rejected.** The filler adds erase, not decay.
- The resolved-heads table (§D, first table) says decay ≈ 3× erase, but it has **survivor bias**: by age 16 only
  51–57% of the initial footprint is still above float32 resolution, and the survivors are the slow heads.
  Trust the all-heads table.
- The footprint's share of the state |ΔS| / |S| falls 0.10 → 0.026.

**Attention (E3-iii):** mass on the rule's line falls from 0.030 to 0.0035 by age 16. But the filler result shows
this dilution is not what drives behaviour.

## Across models (`runs/runs_v2/compare_models_f0.md`, same 12 session definitions)

| | Qwen3.5-0.8B | Qwen3.5-2B | Qwen3-1.7B (attention only) |
|---|---|---|---|
| pass rate, age 0 → 16 | 0.32 → 0.27 | 0.48 → 0.44 | 0.49 → 0.41 |
| rule's own effect at age 1 | 0.21 | 0.17 | 0.08 |
| precedent: first reply met / missed | 0.65 / 0.04 | 0.75 / 0.18 | 0.78 / 0.09 |
| lock-in | 75% | 56% | 85% |
| distinct replies of 6, age 16 | 0.99 | 0.93 | 0.36 |
| replies passing base tests | 0.29 | 0.70 | 0.71 |

- The 1.7B model's lock-in is partly low sample diversity: its replies collapse onto copies of its own earlier
  replies.
- The 0.8B model is weak (29% pass base tests; 21% of replies hit the 384-token limit).

## Precedent swap: the causal test (`runs/runs_v3/precedent_swap_summary.md`)

Design (`scripts/precedent_swap.py`):
- For each (session, rule, age k), the earlier replies are set, at turns where the rule applies, to the model's
  own sampled replies that meet the rule (H+) or miss it (H−). Replacements are matched to the original on the
  session's other rules and the base tests.
- The probe is sampled with the rule's line kept (R1) or dropped (R0), with common random numbers across cells.

Second reply (age 1), 50 pairs:

| | earlier reply met the rule | earlier reply missed it |
|---|---|---|
| rule kept | 0.74 | 0.19 |
| rule dropped | 0.51 | 0.09 |

- History effect +0.55 [+0.38, +0.69] (rule kept) and +0.42 (rule dropped).
- Rule effect +0.23 (compliant history) and +0.10 (violating history).
- Per-string bits toward compliant replies: history +47 [+23, +75] vs rule +6 [+4, +8].
- **Robustness:**
  - It reproduces the observational 0.75 / 0.18.
  - It transfers both ways: pairs whose real first reply met the rule drop to 0.23 when swapped; pairs whose
    reply missed it rise to 0.73.
  - On the 11 perfectly matched pairs the history effect is still +0.55.
- **Which reply** (age 8, rule kept, same 15–16 pairs): only reply 1 swapped gives +0.03 [−0.03, +0.09]; only
  reply 8 gives +0.23 [+0.07, +0.36]; all 8 gives +0.72, but on only 4 pairs.
- **Coverage is thin at later ages** (16 pairs at age 4, 4 at age 8). Candidates were sampled given the original
  history, and settled chats rarely produce the opposite label. That is itself the lock-in. The feedback loop
  builds histories turn by turn and fixes this.
- Per-rule history effect vs E1 GDN share: Spearman −0.21 over 12 rules (1–6 pairs each). Not claimed.

**The same test on Qwen3-1.7B (attention only)** (`runs/runs_v4/precedent_swap_1.7B_summary.md`):
- Second reply, 33 pairs: 0.71 / 0.16 with the rule kept and 0.53 / 0.09 with it dropped, almost the same as
  the 2B.
- **History effect +0.55 [+0.36, +0.75], identical to the hybrid.** Rule effect +0.18 / +0.06.
- Bits: history +195 vs rule +31. These are larger in absolute terms because the model's predictions are sharper,
  but the ratio is similar.
- It holds both ways (0.76 → 0.18 and 0.10 → 0.61) and on 11 matched pairs (+0.70).
- At reply 9, swapping only reply 1 gives +0.00 (33 pairs), and 73% of the 9th replies are character-identical
  between the two histories (2B: 44%): the intervening replies absorb the first.
- Coverage is thinner (33 pairs at age 1; 3 and 1 at ages 4 and 8), because its replies collapse to templates.
- **Conclusion: following one's own track record is in-context imitation shared by both architectures, not a
  hybrid-specific mechanism.**

## E4: feedback control on fresh conversations (`runs/runs_v5/feedback_loop_summary.md`)

12 sessions × 4 conditions, 16 turns, K = 4 draws per turn, 1 rollout:
- **open:** no control.
- **loop:** keep the best of 4 at every turn.
- **early:** keep the best of 4 at turn 1 only.
- **restate:** the rules block repeated in every message.

Spec-level compliance (all 5 rules at once) is almost never reached by this model (0.5% of replies in E2), so
`loop` keeps the draw meeting the most rules. Per-rule measures are the informative ones.

| vs open (95% CI) | loop | early | restate |
|---|---|---|---|
| kept reply, per-rule pass rate (turns 1–16) | **+0.28 [+0.18, +0.39]** | +0.08 [+0.01, +0.17] | +0.05 [−0.01, +0.11] |
| model's own pass rate (turns 9–16) | **+0.22 [+0.13, +0.34]** | +0.08 [+0.01, +0.17] | +0.06 [−0.02, +0.13] |
| kept reply passes base tests | −0.02 [−0.13, +0.09] | −0.11 [−0.21, −0.02] | **−0.21 [−0.34, −0.10]** |
| generated tokens per turn (open 136) | 656 | 199 | 168 |

- **Steering the history works and compounds.** The model's own compliance under the loop rises 0.49 → 0.62 over
  the conversation, while open stays near 0.40.
- **Fixes get cheaper.** The first draw fails a given rule 39% of the time under the loop's history vs 59% in
  open.
- **Restating the rules barely helps and hurts correctness.** Replies get longer (12% hit the token limit vs 1%),
  and fewer pass their tests, even among finished replies (0.61 vs 0.71).
- **The early fix fades** (+0.12 at turn 2, then +0.06 to +0.08).
- **Per rule,** the loop helps 9 of 12 rules by +0.15 to +0.38. Line length (R1) and if/else (R15) don't move;
  R9p is at its ceiling.
- **Caveat:** the controller counts a non-applicable rule as met, so it favours replies with no `if` (35% vs 15%).
  Pass rates exclude non-applicable replies.
- **The chain model**, fitted on open (a = 0.86, b = 0.10), predicts a long-run rate of 0.41; the observed rate is
  0.40. It overpredicts the early fix at turns 2–3, because a single compliant reply pulls less than a compliant
  history (the swap measured 0.74).

### U4: state re-injection (`runs/runs_v6/u4_injection_summary.md`)

Conditions `inject1`, `inject2`, `inject4` in the same folder and seeds as above. Before every reply,
S ← S + γ·ΔS₀, where ΔS₀ is the all-rules GDN footprint at the end of the rules block. At the reply, γ = 1 is
0.47 of the state's norm in the median head.

| vs open (95% CI) | inject1 | inject2 | inject4 |
|---|---|---|---|
| kept reply, per-rule pass rate (turns 1–16) | +0.09 [+0.00, +0.20] | −0.04 [−0.16, +0.10] | −0.13 [−0.29, +0.04] |
| kept reply passes base tests | −0.26 [−0.34, −0.17] | −0.52 [−0.64, −0.40] | −0.73 [−0.82, −0.63] |
| own pass rate, turns 2–16: R6 (French) | **+0.74 [+0.34, +0.98]** | +0.31 | +0.23 |
| same, fading rules R1, R2, R6 | **+0.25 [+0.09, +0.47]** | +0.20 [+0.06, +0.33] | +0.20 [−0.02, +0.45] |
| same, exact rules R9, R10, R13, R18 | +0.01 [−0.19, +0.19] | −0.10 | −0.27 [−0.55, −0.06] |

- **Selective, as E1 predicts.** The gain goes to the rules carried by fading memory. The rank correlation between
  E1's GDN share and the per-rule gain is +0.34 / +0.42 / +0.52 at γ = 1 / 2 / 4 (not significant with 12 rules).
  At high γ, attention-carried rules collapse (R9 0.56 → 0.02, R17 0.39 → 0.04).
- **For R6 it acts on the reply, not only the history.** After a failed R6 reply, the next one passes 0.75 of the
  time (n = 4) vs 0.00 in open (n = 43). Pooled over rules, the open-fitted chain predicts inject1 and inject2 to
  within 0.02.
- **Correctness.** At γ = 1 the code runs but is wrong more often (43% of kept replies vs 22%), not truncated. At
  γ = 4 the model breaks: no reply passes its tests, and half have no function or don't parse.
- **Cost.** No extra prompt or generated tokens: two short prefills per chat and one state edit per turn.
- **Follow-up (`runs/runs_v7/u4_followup_summary.md`).**
  - **Half dose (`inject0.5`)** is the best injection on average: +0.11 [+0.03, +0.22], base tests −0.17. It does
    not turn French on.
  - **The fading rules' footprint alone (`inject1:R1+R2+R6`, a third of the edit)** turns French on in every
    session that writes comments (+0.80). It still switches docstrings or annotations off in 3 chats (base tests
    −0.14).
  - **Counting the chats where a rule switches on or off vs open:** injection never switches a fading rule off,
    but switches other rules off more as the dose grows (0, 2, 4, 10, 15). The loop switches 12 on and 1 off.

- **Why it underdelivers (2026-12-01, offline; `docs/topup_and_gravitational.md`):**
  - **Copied habits:** most of its test cost at low dose is a few chats tipped at turn 1 into a failure habit the
    chat then copies. Examples: `pass` or `return None` stubs under French docstrings (t011 at ×0.5, t006 at ×1),
    and recursion with wrong answers (t003, t009 fading-only). The two worst chats hold 56–73% of the extra
    failures at ×0.5 and fading-only. After a failing reply, no control recovers 0.64, the top-ups 0.36–0.44.
    Restating the rules does the same (t006 writes only `# reply N`).
  - **French needs a start, not a dose:**
    - after a French kept reply the next draw is French 0.78–1.00 under every strategy, with or without the
      top-up; after an English one, 0.00 under no control;
    - checking only the first reply starts French in 3 of 5 chats;
    - the top-up's unique reach is t011.
  - **Reach:** French is the only rule it pushes hard, and the routed chats never break French (13 of 13). So it is
    a mechanism result, not a useful routed baseline. Use it only as a proposal inside a checked turn-1 search.

### Push analysis (`runs/runs_v8/push_analysis_summary.md`)

Teacher-forced: stored replies are scored under no control, each rule's line removed, the all-rules top-up, each
rule's own top-up and a random edit (12 chats × turns 1, 2, 4, 8, 16). Use the ordinary-reply pool for direction
claims, since a top-up favours the replies the top-up runs wrote.
- **Own-trace push per unit γ** (bits): French +8.4 (γ to match the rule's line: 1.7 [1.3, 2.3]); raise on empty
  +2.3 (4.3); type annotations +1.2 (2.2); no loops +0.7; lines ≤ 60 +0.5; tag, `# end`, `# reply N` ≈ 0;
  "Return" −1.5.
- **Activations:** cosine of the own top-up's residual change with the rule's own change is about 0.5 at every depth
  for fading rules, 0.25–0.3 deep for exact rules, and 0 with other rules. The all-rules top-up: 0.1–0.2. Random
  edit: 0, and +855 bits per reply.
- **By turn:** the rule's trace in the state shrinks to 0.02 of ‖S‖ and rotates away (cosine with the injected trace
  0.69 → 0.13 by turn 16). Yet the own top-up pushes 4–5 bits from turn 2 on, more than the rule's text from turn 4.
- **Correctness:** on ordinary replies the top-up barely shifts correct vs incorrect (all ×1 −0.7 bits). It favours
  top-up-written replies by 8–27 bits, which is where the generation runs' 17–26-point loss comes from.
- **Per-rule strength:** use γ_match (report §4b). The pool log-odds γ* (§4) is unreliable.

### What a corrected start buys (`runs/runs_v9/prefix_policies_summary.md`)

12 fresh chats (seed 200, core 12 + 6 held-out rules), 10 turns, T4. oracle<n> corrects the first n replies by search
plus the deterministic repair (a research instrument), then no control. Rules followed per rule / all five / tests
(policy FLOPs vs open): open 0.38 / 0.00 / 0.61 (×1.00); loop 0.58 / 0.05 / 0.82 (×1.47); oracle1 0.68 / 0.18 / 0.72
(×1.21); oracle4 0.80 / 0.38 / 0.74 (×1.57); monitor 0.61 / 0.05 / 0.93 (×1.90).
- **One corrected reply raises the model's own compliance for the rest of the chat:** +0.30 per rule, 12 of 12
  chats. On the pairs it fixed, own compliance is 0.74 at turn 2 and 0.63 at turn 10 (open 0.37, 0.32). The
  first-order chain predicts 0.86 → 0.46: precedent decays far more slowly than a one-step chain.
- **What carries over is a visible template** (annotations, tag, `# reply N`, `# end`, final comment, lowercase
  comments, docstrings: +0.26 to +0.98), not a per-task decision (line length, no loops, empty-input handling,
  if/else: −0.15 to +0.15). The template rules are exactly those the top-up can't reach.
- **oracle4 − loop:** +0.21 per rule (10 / 0 / 2 chats, p = 0.04), all five +0.33, same FLOPs, tests −0.08.
  oracle1 matches loop on rules with 285 fewer tokens per turn (12 of 12 chats).
- **The correct start came from the repair:** a 16-draw search without it reached Post in 1 of 12 chats. "Use a
  comprehension" (R2p) and "one sentence before the code" (R12) block Post in 4 chats even with repair.
- **monitor (defend every rule) is the most expensive:** its first draw met Post 3% of the time, so it drew 4.9 times
  per turn and bought tests, not rules.
- **u001:** after four corrected replies, "no loops" is kept through wrong `sorted(...)` code, and tests fall to 8%
  (open 62%). On average the prefix doesn't cost tests.

### A stronger model writes the start (`runs/runs_v10/teacher_start_summary.md`)

teach<n>: Qwen3.5-4B (bfloat16, best of up to 8 draws, no repair) writes turns 1..n of the same 12 chats, then the
2B continues alone (A100; the gate passed there, largest deviation 0.0004).
- **It works without any fixer.** One 4B reply: +0.23 per rule over no control (10 of 12 chats) at ×1.25 FLOPs.
  Four: +0.31 (11 of 12), tests +0.19, but ×2.31. That is about three quarters of the repaired start's gain.
- **The runs_v9 per-rule carry-over model predicted it:** 0.61 predicted vs 0.60 measured own compliance. A met
  rule is followed by 0.83 of the next turn's draws, a missed one by 0.10. A start's value is the rules it meets,
  whatever wrote it.
- **The 4B rarely meets everything either** (5.7% of its turn-1 draws). Its best of 8 meets 3.9 rules, against 3.4
  for the 2B's best of 16 and 4.6 for the repaired start. It misses line length, "Return" docstrings and return
  None, and those misses carry over.
- **It complements the repair.** It beats it on held-out rules without fixers ("one sentence before the code" ~1.0
  vs 0.67) and loses on core rules.
- **A start buys rules, not correctness:** after the handover, tests are at no control's level.

**Defend what the chat holds (`runs/runs_v11/defend_summary.md`):**
- **teach-defend** (the 4B writes turn 1; later the 2B redraws only when a reply fails the tests or drops a held
  rule) is the best policy without repair. At ×1.49 compute it costs the same as checking every reply (×1.47).
  - Tests 0.91 vs 0.82: higher in 8 chats, lower in none.
  - All five rules 0.20 vs 0.05; held-out rules 0.70 vs 0.42; per rule 0.66 vs 0.58 (not significant).
  - Against teach1, tests +0.23 in 12 of 12 chats.
- **defend** (the 2B's own start) matches monitor at ×1.54 instead of ×1.90.
- **Defending holds tests, not rules.** In about 30% of turns no draw passes the tests and keeps the held rules
  (failures cluster by task), so held rules still slip at about 0.27 per turn.
- **Predictions written before the run:** 4 of 6 held for defend and 3 of 3 for teach-defend.

**Why tests fail (`runs/runs_v10/test_failures_summary.md`):**
- **The 2B solves about 70% of the tasks per draw.** Its errors are task-specific (edge cases, off-by-one,
  misread spec), so correctness behaves like a per-task rule and no start fixes it.
- **Copied failure habits:**
  - Under no control two chats copy a failure habit from their first reply: the tag written as a line of code
    (u010, crashes at load) and docstring-only stubs (u005).
  - Fixing turn 1 removes both. Without those two chats, no control passes 0.72, not 0.61.
- **Cost of a repaired start:** after four repaired replies, the 2B's later draws pass 0.12 less (9 of 10 chats).
  The 4B's start costs little.

**Back-of-envelope chain model.** With P(comply | previous complied) ≈ 0.74 and P(comply | previous broke)
≈ 0.19, a two-state chain predicts a long-run pass rate of 0.19 / (1 − 0.74 + 0.19) ≈ 0.42; the observed rate is
0.44. A one-time fix should decay by a factor of about 0.55 per reply. `scripts/loop_report.py` tests this
properly on fresh conversations.

## Status of the pre-registered hypotheses (proposal §7)

| hypothesis | status |
|---|---|
| H1a payload exactness lowers GDN share | **supported** (2B; other sizes not run) |
| H1b minimal pairs | P2, P3 as predicted; P1 null; **P4 contradicts** (behaviour itself is attention-borne) |
| H1c polarity (P5, P6), two-sided | no detectable difference |
| H1d conditional rules, two-sided | mostly attention (R15 0.29, R16 0.14) |
| H1e session memory | R18 ≤ 0.25 as predicted; R17 counter 0.13 (attention); P7 null as predicted |
| H1f stability across companions | not tested directly; placement invariance (0.95) is related |
| H2 drift exists | **in effect yes** (> 95% of the rule's own effect gone by age 16); **in behaviour no** (no average drift) |
| H3a decay ≥ 5× erase | **rejected** (erase ≈ decay) |
| H3b erase needs key-matched distractors | not tested (E3-iv); erase is already comparable on neutral content |
| H3c KV-borne rules drift by dilution | **not supported**: dilution happens, but behaviour follows precedent and 20× more tokens change nothing |
| H4 hybrid vs transformer | the causal history effect is the same (+0.55 in both); the attention-only model drops the rule's own effect faster and copies itself more; confounded by training data |
| H5 controls (U4 vs U1, routed U*) | **U4 ≥ U1 at ~0 cost holds on point estimates** (+0.09 vs +0.05; intervals overlap); both cost correctness (−0.26, −0.21). U4 is selective: R6 +0.74, exact rules 0. U6 (verify-and-retry) +0.28 dominates. A corrected start (runs_v9) beats per-turn checking at the same cost (oracle4) or matches it for less (oracle1), and a stronger model writing the start (runs_v10) gets three quarters of that without any fixer; teach-defend (runs_v11) beats per-turn checking on tests and all-rules compliance at equal cost; routed U* not run |
| H6 injected-state half-life matches gates | not tested directly. The push analysis shows the rule's own trace rotates away from the injected one (cosine 0.69 → 0.13 over 16 turns), yet the injected trace keeps pushing |
| H7 intent updates | not tested |

## Caveats to state in the write-up

- 12 sessions per model and one model family; per-rule numbers are noisy.
- Automatic checkers. The French-comments checker in particular was never hand-validated (see `06_next_steps.md`).
- The precedent swap is solid at the second reply and thin later.
- Sampling at temperature 0.8; GPU runs and CPU runs use different random streams, so the same seeds give different
  replies on different hardware.
- **Chance alone flips about 1 in 5 chat-rule pairs.** Two independent no-control runs of the same 12 chats (the E2
  transcript and the feedback loop's `open`, different seeds) disagree by ≥ 0.5 on 12 of 58 pairs (7 on, 5 off).
  Shared seeds stop pairing two conditions once their replies diverge, so a single chat switching under a control is
  partly a re-roll. Directed counts beat this: the loop switches 17 on and 0 off; top-ups ×2/×4 switch 11 and 15
  other-rule pairs off. Top-ups at ×0.5–×1 on non-target rules are within chance. Almost every switch happens at the
  first reply and then holds.
- KL-based shares and effects are diagnostics; per-string code lengths (bits) are the primary measure.
