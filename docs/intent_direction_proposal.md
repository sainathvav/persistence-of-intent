# Extracting an intent direction from good histories: a proposal (2026-12-06)

**Question.** Take the same chat, the same turn and the same rules. Under one history the model meets rule r in
≥ 3 of 4 draws. Under another history it breaks r in ≥ 3 of 4. Is there one direction in the model's state, per
rule, that the good history sets and that decides the next reply? If so, can we read it before the reply is
written, and can we write it in place of a good history?

**Short answer.** The runs we already have contain this natural experiment 530 times (§2), so the direction can
be fitted without new sampling. The proposal fits it on the *outcome of the next reply*, not on the label of the
earlier reply. It then tests it in three ways, all in held-out chats: can it be read, is it needed, and is it
enough (§4). If it passes, there is a cheap use: write it once at turn 1 and let the precedent chain carry it (§5).

## 1. What changes relative to `history_direction_plan.md`

The plan (2026-12-05) contrasts histories by the **label of the earlier reply** (the swap's H+ vs H−, 37 units).
That finds where the model stores "the last reply had French comments". That is a memory of the past. It need not
be the variable that decides the next reply. This proposal contrasts contexts by **what the next reply does**,
with the task held fixed. That targets the decision variable itself.

| | plan, S1 | this proposal |
|---|---|---|
| contrast | earlier reply met r vs broke r | next reply meets r (≥ 3/4) vs breaks r (≤ 1/4), same chat, turn and rules |
| data | 37 swap units at age 1 | 530 groups, 77 (chat, rule) units, 24 chats, turns 2–16 |
| separates memory from decision | no | yes: 142 groups where the two histories' last replies have the **same** label |
| causal test | adding μ_r (sufficiency) | removing it (necessity) **and** setting it (sufficiency), in bits, then in generation |
| actuator | additive dose γ·μ_r | a set-point clamp (cannot overshoot), plus the additive dose for comparison |
| trivial-direction guard | none | the next-token direction is ruled out explicitly (D5) |

The plan's S2 (where the habit lives: GDN vs KV) and S5 (why the chain is Markov) stay as they are. The swap's
label direction is kept, as a comparison (E2 in §3).

## 2. The natural experiment we already have

`scripts/intent_groups.py` (Step 0, no model) reads `runs/runs_v11/.../loop_*/turns.jsonl` (runs_v5–v7, t-chats,
16 turns) and `routed_*/turns.jsonl` (runs_v9–v11, u-chats, 10 turns).

- **Context.** A context is (chat, condition, turn ≥ 2): the kept replies so far plus the next user turn. It is
  rebuilt exactly from the stored text.
- **Own pass rate.** Each context's own pass rate for r is k/4 over the 4 i.i.d. draws stored for it.
- **Why the same task appears under several histories.** The runs share tasks and seeds across conditions. So the
  same (chat, turn, rule) shows up under several histories: open, early, loop, monitor, defend, oracle, teach.
- **Excluded:**
  - `restate`, because its prompt differs;
  - `inject*`, because its state was edited;
  - seeded turns.

| quantity | count |
|---|---|
| distinct contexts (turn ≥ 2) | 1,191 (median 1,219 tokens, max 5,976) |
| (context, rule) pairs | 5,528 |
| previous reply met r: own k/4 = 0, 1, 2, 3, 4 | 225, 147, 148, 345, 2,331 |
| previous reply broke r: own k/4 = 0, 1, 2, 3, 4 | 1,882, 179, 93, 65, 113 |
| locked contexts (0/4 or 4/4) | 82% |
| **groups**: (chat, turn, rule) with a ≥ 3/4 history **and** a ≤ 1/4 history | **530** (77 units, 24 chats, 18 rules) |
| … where the two histories' last replies have the same label for r | 142 |
| … where every other rule of the chat stays within one draw ("rule-specific") | 241 |
| … where both histories are uncontrolled (open vs early) | 108 |
| only histories the 2B wrote itself (no repair, no 4B) | 422 groups, 66 units, 76 same-label, 101 rule-specific |
| by class (all groups): fading / mixed / exact / unclassed | 83 / 108 / 198 / 141 |

Per rule, most groups are for R13p (68), R17 (65), R3 (57), R9 (48), R10 (43), R18 (42) and R18p (36). French
(R6) has only 11.

**The confound to design around.** The good side comes mostly from controlled histories: loop 335, oracle1 227,
teach1 207. The bad side comes mostly from open (362). A raw contrast would partly find "a checked history" rather
than "an intent for r". §3 and §7 say how the design handles this.

## 3. What counts as an intent direction

**The object.** For a context c and a rule r, let

  intent_r(c) = P_w(the next reply meets r | c).

This is a property of the context's continuations, so it is the same for any two contexts with the same meaning
(Prop 4.2). It is an observable of the meaning state. The 82% of locked contexts say it is nearly 0 or 1 most of
the time.

**The claim to test.** This one number is carried by one coordinate of the realization:

  z_r(c) = v_r · ĥ_ℓ(c).

Here ĥ_ℓ is the residual stream after layer ℓ, at the **last prompt token** (the position that emits the first
reply token), divided by its RMS. A unit vector v_r is an **intent direction** for r if, in held-out chats:

- **D1, readable.** z_r ranks the good-history context above the bad-history one within a group.
- **D2, more than memory.** D1 still holds in the 142 same-label groups. Without D2, z_r is a copy of the last
  reply's label: still a direction, but one the checker already sees.
- **D3, needed.** Setting z_r in the good context to the bad context's value removes most of the history's bits.
- **D4, enough.** Setting z_r in the bad context to the good value recovers most of them, and raises the own pass
  rate when sampling, without a cost in base tests.
- **D5, not the output.** v_r is not the unembedding difference of the rule's tokens. Its effect survives when
  only layers well below the last are edited.

D5 matters because at late layers, and at the token where a reply commits (`#` vs `def` for R17), every contrast
collapses to "the next token differs". That direction passes D1–D4 trivially and says nothing about intent.

**Unit of effect: bits per reply (Thm 2.11).**
- *Pool.* For a group, pool the stored draws of its contexts (≥ 3 meeting r, ≥ 3 breaking r).
- *Push of a context c:* push(c) = mean over breaking replies of ℓ_w(y | c) − mean over meeting replies of
  ℓ_w(y | c). This is the code-length advantage c gives to meeting r, in bits.
- *History gap:* Δ = push(c_good) − push(c_bad).
- *Shares:*
  - m_need = [push(c_good) − push(c_good with z_r set to z_bad)] / Δ;
  - m_enough = [push(c_bad with z_r set to z_good) − push(c_bad)] / Δ.

## 4. Extraction and tests

### Estimators (from cheap to causal)

**E1, paired difference of means (the main one).**
- *Per group:* Δĥ_g = mean of ĥ over the good contexts − mean over the bad ones. Pairing within the group removes
  the task.
- *Rules that move together.* A loop history tends to meet several rules at once, so the rules' outcomes move
  together. Fit all rules jointly: Δĥ_g = Σ_r Δp_{g,r} · u_r + e_g, by ridge regression over all groups. Δp_{g,r}
  is the change in own pass rate of every rule of the chat. Then v_r = u_r / ‖u_r‖.
- *Validation.* Leave one chat out (24 folds). Choose ℓ inside the training folds only.

**E2, the swap's label direction** (the plan's d_label, 37 units). Compare cos(v_r, d_label,r) and cos(v_r, d_rule,r).
d_rule,r is the direction of the rule's own line, from runs_v8 §7.
- *v_r ≈ d_label:* the model decides with the same coordinate it uses to remember.
- *v_r ≈ d_rule:* the history pushes along the instruction's own direction (M2 in the plan).
- *Neither:* a separate habit coordinate (M3).

**E3, a learned one-dimensional swap** (DAS; optional, only if E1 passes D1).
- *What it is:* learn v_r so that swapping z_r from c_good into c_bad transfers the bits of the pool.
- *Why it is cheap:* the edit is at one position, so gradients run only over the last prompt token and the reply,
  on top of a frozen cache.
- *Guard:* subspace swaps can work through dormant pathways (the "interpretability illusion"). So E3 counts only if
  it agrees with E1 on held-out chats.

**Which estimator.** Both E1's joint fit (the main one) and the plain difference of means (dm) are reported. A class
passes the gate if either reaches the bar and beats its own permutation null at the 97.5th percentile. Two
estimators are tried, so each gets half of the 5%.

Neither estimator won everywhere on synthetic vectors (§10):
- *Small dimensions:* dm was pulled toward rules whose outcomes move together. On fading rules it scored 0.37,
  below chance, against 0.74 for the joint fit.
- *d = 2048:* dm had less variance, 0.75 against 0.68 overall.

### Tests

| test | measure | baselines | bar |
|---|---|---|---|
| **T1 read** (D1) | paired accuracy: share of held-out pairs with z_good > z_bad; z_r by own k/4 within the task | (a) **track record**, the share of earlier replies that met r (a token observer); (b) a random unit vector; (c) v_r refitted with the outcomes permuted within each (chat, turn) cell (95th percentile). The turn index is constant within a group, so it is null by design. | ≥ 0.75 and above (c), in ≥ 2 rule classes |
| **T2 memory vs decision** (D2) | T1 on the 142 same-label groups (76 if own histories only) | same | ≥ 0.65, CI above 0.5 |
| **T3 needed** (D3) | m_need, with z_r set in two ways: (i) at the last prompt token only, (ii) also at every reply position. Also the change in push for the chat's other rules, and for replies that pass vs fail the base tests | random direction with the same edit size; another rule's v | m_need ≥ 0.5; random ≤ 0.1 |
| **T4 enough** (D4) | m_enough, same two placements; clamp vs additive dose γ·v_r (γ = 0.5, 1, 2); then generation in held-out groups' bad contexts: 4 draws, common seeds, own k/4, base tests, other rules | as T3; the rule's own top-up (U4) | own pass +0.3; base tests within −0.05 |
| **T5 not the output** (D5) | cos(v_r, W_U differences of the rule's commit tokens after the final norm); logit-lens top tokens of v_r; T3/T4 with edits only at layers ≤ ℓ | — | the effect holds with edits below the last 6 layers |
| **T6 transfer** | v_r fitted on own histories, tested on: repaired and 4B histories (oracle, teach); the swap's age-1 H+ vs H−; **turn 1** (no history), where z_r is checked against the turn-1 own pass rate | — | paired accuracy ≥ 0.7 on each |

**The clamp.** ĥ ← ĥ + v_r·(z* − v_r·ĥ), with z* the mean z_r of good contexts in the training chats. It sets
the coordinate to a target, so a context that is already good is left alone.

The additive dose is different: it pushes every context, and U4 showed what that costs. The inverted U went from
+0.09 at γ = 1 to −0.13 at γ = 4, and base tests fell by 0.26 to 0.73.

**Placement (i) vs (ii) is itself a mechanism test.**
- If editing the last prompt token alone works, the plan is formed before the reply. In the hybrid, the GDN layers
  above ℓ carry a one-token edit forward in their state.
- If only (ii) works, the reply re-reads the earlier reply at each decision token through attention: copying, M1
  in the plan.

## 5. Use: a written precedent at turn 1

The earlier runs say every switch happens at the first reply and then holds (14–15 of 15). They also say a
corrected start persists: oracle1 gains +0.30 per rule, and a 4B start (teach1) +0.23 at ×1.25 FLOPs. So the
direction is needed only once, where no history exists yet.

- **clamp1.** Set z_r to z* at turn 1 for the chat's rules, sample, then run open loop. Cost: one vector edit per
  rule, ×1.00 FLOPs.
- **clamp1 + check.** Run the same edit inside the turn-1 verify-and-retry loop (Thm 5.5). The clamp raises the
  per-attempt success ρ, and the checker keeps correctness. Expected work is t/ρ, so a doubled ρ halves the
  turn-1 budget. This is the honest comparison, because an unchecked clamp is open loop (Thm 6.2: it buys speed,
  not correctness).
- **clampS.** Read z_r before every reply and clamp only when it is below a threshold set on training chats. This
  is the "defend" policy without redraws.
- **Compare with:** open, oracle1, teach1 and teach-defend on the 12 u-chats × 10 turns, with 2 rollouts. The
  reseed baseline flips about 1 in 5 (chat, rule) pairs, so 1 rollout is not enough. Report rules, base tests and
  FLOPs, as in runs_v9–v11.

## 6. Predictions (stated before running)

1. **D1 passes for the template rules** (R10, R17, R18/R18p, R9, R3) at middle layers, with paired accuracy
   ≥ 0.8. It is weaker for rules that depend on the task (R1 line length, R13/R13p empty input). Reason: templates
   are what carried over from a corrected start (runs_v9).
2. **No shared direction.** v_r is per rule, with cosines between rules ≈ 0. Two results point this way:
   runs_v8 §7 found other-rule cosines ≈ 0, and Heo et al. found their direction does not transfer across
   instruction types.
3. **D2 is weak.** Same-label paired accuracy ≤ 0.6 for most rules, because `observer_vs_chain.py` found the
   state adds nothing beyond the last label. So z_r mostly re-encodes the track record. This makes it a poor
   sensor, but it can still be an actuator.
4. **m_need > m_enough.** Removing is easier than writing, consistent with the gap between detection and actuation
   (inference-time control survey).
5. **Placement differs by rule kind.** For templates, placement (i) is weak and (ii) strong (copying). For French
   (R6), (i) is enough (GDN-borne, E1 share 0.88). R6 has only 11 groups, so this is descriptive.
6. **cos(v_r, d_rule,r) is high only for R6** (≈ 0.5, as with its own trace in runs_v8). It is low for templates.
7. **clamp1 helps templates and little else.** The gain is below teach1, about +0.1 per rule, at ×1.00 FLOPs.

## 7. Pitfalls and how the design handles them

- **A controlled history vs an intent for r.** Four safeguards:
  - fit on own histories only (no repair, no 4B);
  - check on the 108 open-vs-early groups, where neither side was selected after turn 1;
  - use the joint fit over rules and the 241 rule-specific groups;
  - test transfer to oracle/teach histories (T6).
- **Home advantage** (the runs_v8 lesson). Meeting replies come mostly from good contexts and fit them better in
  content, which inflates Δ.
  - Where a group has a mixed context (1–3 of 4; 977 such pairs in all), compute push within each source context.
  - Otherwise, report m as a lower bound.
- **k/4 is noisy.** Only ≥ 3/4 vs ≤ 1/4 enter. The 82% locked rate makes the ends reliable.
- **Different lengths.**
  - The last prompt token is the same token in every context.
  - RoPE covers 64 of 256 head dims, with θ = 1e7.
  - The GDN has no positions.
  - RMS normalization keeps a few large residual dims from dominating the cosines.
- **Multiple comparisons.** 24 layers × 18 rules. The layer is chosen in the training folds. Results are pooled by
  class, with a bootstrap over chats, not over contexts.
- **First-token rules.** R12 (sentence before the code) and R17 (first code line) commit within the first few
  tokens. For them, D5 is checked at layers ≤ ℓ only, and they are reported apart.

## 8. Cost and order

| step | what | code | compute |
|---|---|---|---|
| 0 | group table | done: `scripts/intent_groups.py` (`--out` writes the table) | none |
| 1 | prefill the 1,191 contexts; keep ĥ at the last prompt token, all 24 layers (≈ 120 MB fp16); T1, T2, T5 logit lens, T6; E2 cosines | `scripts/intent_direction.py`, ~0.5 day; reuses `routed_loop.hidden`, `push_analysis.bits` | L4 fp32, ~30–40 min (1.66 M prompt tokens; less if turn t's prompt extends turn t−1's) |
| gate | stop if T1 fails in every class; then the answer is "no readable direction", and S2's attention numbers carry the write-up | | |
| 2 | T3/T4 in bits: ~120 held-out groups × ~10 replies × ~10 edit conditions | `scripts/intent_clamp.py`, ~0.5 day; the clamp is a forward hook | ~40 min (runs_v8 scored ~20k replies in 70 min) |
| 3 | T4 generation, then §5: clamp1, clamp1 + check, clampS vs open on the u-chats, 2 rollouts | new conditions in `routed_loop.py`, ~2 h | ~2 h on an L4 |
| opt. | E3 (DAS), only if E1 passes | ~0.5 day | ~30 min |

Steps 1 and 2 need no sampling. Step 3 runs only for classes that pass D1, D3 and D4.

## 9. Course framing and prior work

**In the handout's terms.**
- intent_r is a functional of the continuation distribution, so it is defined on the meaning quotient
  (Prop 4.2).
- Asking whether it is one coordinate of the realization is an observability question (can we read it?) and a
  controllability question (can we set it?), for one scalar output.
- The conversation feeds the model's replies back as input: the closed loop of Lecture 2.
- Every effect is a code-length difference for a given reply (Thm 2.11; Prop 6.1). A mediation share is a ratio of
  two such differences. Nothing is an expectation over a data distribution.
- Reading z_r is a probe observer; checking the last reply is a token observer (Def 4.3). D2 asks whether the probe
  observer sees more than the token observer.
- Rem 6.3 expects a steering edit to be evicted. The turn-1 clamp does not need to persist: if it tips the reply,
  the reply itself becomes the precedent, written as tokens.
- With a checker, the clamp only raises ρ inside the Thm 5.5 loop, and correctness still comes from the check.

**From outside the course; flag it as such.** The search was at abstract level.
- **Heo et al., "Do LLMs 'know' internally when they follow instructions?"**
  ([2410.14516](https://arxiv.org/abs/2410.14516), ICLR 2025). The closest work.
  - A probe direction predicts whether a reply will follow the instruction (IFEval, single turn).
  - It generalizes across tasks, but not across instruction types.
  - Moving along it raises success more than a random shift.
  - It tracks prompt phrasing more than task difficulty.
  - Here the variation comes from the model's **own history** with the task fixed, in a multi-turn closed loop.
- **Directions from demonstrations.** In-context vectors, Liu et al.
  ([2311.06668](https://arxiv.org/abs/2311.06668)); function vectors, Todd et al.
  ([2310.15213](https://arxiv.org/abs/2310.15213)). Here the "demonstrations" are the model's own replies, and
  the target is a standing rule.
- **The instruction's own direction:** Stolfo et al. ([2410.12877](https://arxiv.org/abs/2410.12877)). This is our
  d_rule.
- **Ablation plus addition of one direction** as the causal test: Arditi et al.
  ([2406.11717](https://arxiv.org/abs/2406.11717)).
- **DAS** ([2303.02536](https://arxiv.org/abs/2303.02536)) and its illusion
  ([2311.17030](https://arxiv.org/abs/2311.17030)).
- **AxBench** ([2501.17148](https://arxiv.org/abs/2501.17148)): difference of means is the best detector, and
  prompting beats steering. This predicts T1 is easy and T4 is hard.
- **Steering losing force over turns** (seen through search summaries only): GCAD
  ([2605.10664](https://arxiv.org/abs/2605.10664)); contrastive covariance subspaces
  ([2610.14025](https://arxiv.org/abs/2610.14025)).
- **Precedent:** Sinha et al. ([2509.09677](https://arxiv.org/abs/2509.09677)); Turn Surgery
  ([2609.05882](https://arxiv.org/abs/2609.05882)).

**Not found:**
- a direction fitted on a model's own histories with the task held fixed and the next reply's outcome as the
  target;
- a comparison of that direction with the instruction's direction for the same rule;
- a one-time write at turn 1 whose effect the precedent chain carries, priced against a stronger-model start.

## 10. Build status (2026-12-06)

Step 1 is built and has not been run on the GPU yet.

| piece | what it does |
|---|---|
| `hid/intent.py` | rebuilds every context of the loop, routed and swap runs from the stored replies; groups and pair flags |
| `scripts/intent_direction.py` | prefills each context once and keeps the residual stream after every layer at the last prompt token, plus the top-10 first reply tokens |
| `scripts/intent_report.py` | fits the directions and runs T1, T2, T5, T6 and E2; writes `report.md`, `results.json` and `directions.pt` (directions and set-points for step 2) |
| Colab cell | `handoff/03_running_experiments.md` |

**Checks so far:**
- **Prompts.** All 1,315 rebuilt prompts that have a recorded length match it exactly (tokenizer only). The 240
  rule-dropped prompts have no record.
- **Hooks.** On Qwen3.5-0.8B (CPU), the last layer's hooked vector, passed through the final norm and the tied
  unembedding, reproduces the stored first-token log-probs to fp16 rounding. So the hooks read the last prompt token.
- **Synthetic vectors, planted direction.** Real contexts and outcomes, fake vectors: an outcome direction planted at
  one layer, plus a memory direction on the previous label.
  - The joint fit finds the planted layer in every class.
  - Paired accuracy is 0.93 overall, and 0.83 on same-label pairs.
  - The swap transfers at 0.96 where its outcome flipped.
- **Synthetic vectors, pure null.** All classes come out at 0.42–0.57, and none passes the gate.
  - The interval from resampling chats is too narrow under the null (exact 0.57 [0.53, 0.63]). The fitted
    directions share most of their training chats, so their errors are correlated across folds.
  - So the **permutation null is the test**. The interval only describes chat-to-chat spread.
- **Full size (24 layers × 2048), planted at layer 12.**
  - Every class chose layer 12.
  - Paired accuracy: joint 0.68, dm 0.75.
  - Same-label pairs: 0.69.
  - Cost: 1.5 min and 1.3 GB on the laptop CPU with 20 permutations.
  - In 2048 dimensions an effect of this size is only partly recovered from about 400 groups. A null result in
    step 1 therefore bounds the effect size; it does not prove there is no direction.
- **Power.** Rules seen in ≤ 3 chats (R1p, R2p, R6, R9p, R18) are fitted from 1–2 chats when one is held out. On
  synthetic data their per-rule accuracies were erratic, so read them as descriptive.
