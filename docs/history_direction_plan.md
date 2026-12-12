# How a good history helps, inside the model: a plan (2026-12-05)

**Question.** A compliant earlier reply raises the next reply's compliance far more than the rule's own line does.
What does that reply change inside the model? Is there a per-rule "direction of intent" that the history pushes
along?

**Short answer to "can we get a direction".** Probably yes for some rules and no for others, and the plan is built
to tell them apart. The data already in hand (the precedent swap) is enough for the first and most informative
stage. No new sampling is needed.

## 1. What we already know, and what it predicts

| finding (source) | what it implies for the activations |
|---|---|
| History effect +0.55 [0.38, 0.69] at age 1; 47 bits from the history vs 6 from the rule (runs_v3) | the history moves the state much more than the rule line does |
| Same +0.55 on the attention-only Qwen3-1.7B (runs_v4) | the main mechanism need not involve the DeltaNet (GDN) state |
| Age 8: swapping reply 1 alone +0.03, the last reply alone +0.23 (runs_v3) | the state mostly reflects the most recent reply |
| A corrected start carries templates (tag, `# end`, `# reply N`, annotations), not per-task rules (runs_v9) | the history could work by copying form |
| A rule's own GDN trace moves the residual stream along the rule line's direction: cosine ≈ 0.5 for fading rules, 0.25–0.3 deep for exact ones, ≈ 0 for other rules (runs_v8 §7) | per-rule directions exist for the *rule line*; the open question is whether the *history* uses the same ones |
| The rule's GDN footprint adds nothing beyond the previous reply's label (`observer_vs_chain.py`: MSE 0.0886 → 0.0887) | a state sensor is expected to add nothing beyond the checker |
| Draws within a context are locked: after a failure 83% of contexts pass 0/4; after a pass 77% pass 4/4 (classical controls) | compliance is decided by the context, before sampling; so it should be readable from the state at the start of the reply |

**Three candidate mechanisms**, each with distinct signatures:

- **M1, copying.** Attention reads the previous reply and copies its form. No rule-level representation is needed.
  Signature: the habit is carried by the KV cache; attention at the reply's decision tokens lands on the matching
  span of the previous reply; the history's direction is not consistent across chats and cannot be injected.
- **M2, a shared intent direction.** The history moves the state along the same per-rule direction as the rule
  line, only much further (6 bits vs 47). Signature: cos(history direction, rule direction) clearly above the
  baselines; consistent across chats; injectable.
- **M3, a separate habit state.** The history writes its own compact per-rule state, unlike the rule's.
  Signature: consistent across chats and injectable, but not aligned with the rule direction.

Prediction from the table: M1 for the exact-text templates (R10 `# end`, R17 `# reply N`, R18 tag, R9 "Return");
M2 for French comments (R6) and perhaps annotations (R3); behaviour rules (R13 raise, R13p return None) uncertain.

## 2. Objects

Unit u = (chat, rule r, age k). Contexts differ only in the earlier reply (H+ meets r, H− breaks it) and in whether
the rule's line is present (R1) or dropped (R0): the swap's 2×2.

- **State.** Qwen3.5-2B after the prompt: KV cache of the 6 attention layers, GDN states S_ℓ (16 heads × 128 × 128)
  of the 18 GDN layers, conv states.
- **Effect in bits.** For a fixed reply y, ℓ_w(y | H−) − ℓ_w(y | H+): the Thm 2.11 code-length difference with the
  history swap as the extra data. *Push toward r* = the mean over replies breaking r minus the mean over replies
  meeting r, as in `push_analysis.py`.
- **Directions (three readouts):**
  1. *decision point*: the residual stream h_ℓ at the last prompt token, the position that emits the first reply token;
  2. *along a fixed reply*: h_ℓ at every token of a teacher-forced reply y. The tokens are the same in both
     contexts, so the difference is due only to the context. This is the convention of runs_v8 §7.
  3. *GDN state*: ΔS_ℓ at the end of the prompt. It has a fixed size, so H+ and H− are comparable even though the
     histories differ in length.
- **Rule direction** d_rule = h(R1, H) − h(R0, H), on the same history (already computed in `push_analysis.py`).

**The label contrast (the key design choice).** H+ and H− differ in much more than the label: different code,
different length, other rules. A raw h(H+) − h(H−) mixes "met r" with "is a different reply". Each age-1 unit has
several candidate turn-1 replies with each label in `candidates.jsonl`. So:

- d_label(u) = mean over compliant candidate histories − mean over violating ones;
- d_null(u) = mean over one half of the compliant candidates − the other half (and likewise for violating),
  rescaled to the same number of histories.

d_null estimates how far two histories that agree on r differ. A direction belongs to the rule only if
|d_label| clearly exceeds |d_null|.

Availability (counted 2026-12-05): of the 50 age-1 units (12 chats, 12 rules, 1–6 units per rule), 37 have ≥ 2
finished candidates of each label, 20 also pass the base tests on both sides, and 11 have ≥ 4 of each.

**Decision tokens.** Most reply tokens are unaffected by the history. Its bits concentrate at a few tokens (the
intent-steering demo found the same for rule lines). Report every direction measure twice: over all reply tokens,
and over the top-k tokens by |Δℓ_t| between H+ and H−.

## 3. Stages

### S1. Read the history's direction (the core; teacher-forced, no sampling)

For each of the 37 units: prefill every candidate history under R1 and R0. Record the decision-point h, the GDN
state, and h along 8 fixed probe replies (balanced across the swap's 4 cells), plus their bits.

| analysis | measures | baseline |
|---|---|---|
| A1 *Is there a label signal?* | ‖d_label‖ / ‖d_null‖ per layer, per readout | 1 (no signal) |
| A2 *Is it the rule's direction?* | cos(d_label, d_rule) per layer, R1 and R0 cells | cos with another rule's d_rule in the same chat; cos(d_null, d_rule) |
| A3 *Is it the same across chats?* | leave-one-chat-out: cos(d_label(u), mean d_label of the same rule in the other chats) → μ_r | the same with labels randomly flipped per unit (95th percentile) |
| A4 *Is there one "good history" direction for all rules?* | leave-one-rule-out consistency of the sign-aligned mean over all rules | as A3 |
| A5 *Does the direction carry the effect?* | rank correlation over units between the projection on μ_r (fitted on the other chats) and the history's push in bits | permuted labels |

- **Pool by rule class** (E1's prediction column): fading (R1, R2, R6), mixed (R3, R9p), exact (R9, R10, R13, R18),
  unclassed (R13p, R15, R17). With 1–6 units per rule, per-rule numbers are descriptive only. Bootstrap over
  chats, not units.
- **Report on all 37 units and on the 20 matched on base tests.** Drop the 4 units whose violating reply has more
  than one code block (dataset note).
- **Decision gate.** If A1 shows no label signal in any class, stop the direction work. The answer is then M1, and
  S2's attention measures carry the write-up.

### S2. Where the habit lives (N2 in `novelty_options.md`)

- **Four-context transplant on the history contrast.**
  - F = the H+ context, A = the H− context;
  - G = A's KV cache with F's GDN and conv states;
  - K = F's KV cache with A's GDN and conv states.
- **Shapley share.** φ_G(habit) = ½[(G − A) + (F − K)] / (F − A), on the history's push in bits.
- **Comparison.** Set φ_G(habit) against φ_G(rule) from E1, per rule class. Does the habit live where the rule
  lives?
- **Attention.** At the decision tokens, in each of the 6 attention layers:
  - the attention mass on three spans: the previous reply's rule span (the lines the checker reads: comment lines
    for R6, the last line for R10, the first line for R17, docstrings for R9/R9p/R18, the empty-input guard for
    R13/R13p), the rest of the previous reply, and the rule's line;
  - compared between H+ and H−.
  M1 predicts a high mass on the rule span for template rules.
- **Only a hybrid allows this.** G and K are well defined although the two histories differ in length. Run the
  attention part on Qwen3-1.7B as well (the 33 runs_v4 pairs).

### S3. Can the direction be written? (actuation)

Add the direction to an H− context, then measure push, collateral and correctness on fixed replies, as in
`push_analysis.py`.

- **Actuators.**
  - **GDN form:** S ← S + γ·μ^S_r, where μ^S_r is the mean ΔS_label over the *other* chats. γ is scaled to the
    typical per-unit size, with doses 0.5, 1, 2 and 4. This reuses `inject`.
  - **Residual form:** add γ·μ^h_{r,ℓ} at the layers where A2 or A3 is strongest, at every reply position (the
    ActAdd/CAA style).
  - **Upper bound:** the unit's own ΔS_label. This is the best any direction can do in that chat.
- **Baselines.**
  - the rule's own top-up (known push: French +8.4 bits per unit γ);
  - a random edit of the same norm (known to be catastrophic, +855 bits per reply);
  - d_rule.
- **Readouts.**
  - push toward r;
  - γ_match, the dose that equals the real history's push F(H+) − F(H−);
  - collateral on the chat's other rules;
  - correctness on ordinary replies;
  - total disturbance.
- **Generation check.** Only for rules with γ_match ≤ 2 and small collateral: open vs open + μ_r on the t-chats,
  with ≥ 2 rollouts (the reseed baseline flips about 1 in 5 chat-rule pairs).

### S4. Can the direction be read? (the sensor; cheap)

- **Contexts.** Open-loop contexts with the model's own draws k/4: E4 open (runs_v5) and the open arm of runs_v9–v11.
- **Score.** The projection of the decision-point state on μ_r.
- **Target.** That context's own pass rate.
- **Baselines.**
  - the previous reply's label (the chain);
  - the turn index. On the teammates' trace the turn index alone gave AUROC 0.83–0.86.
- **Bar.** A within-cell AUROC (previous reply passed, previous reply failed) ≥ 0.65, leave-one-chat-out, with a
  CI above 0.5.
- **Expected:** a null, as in `observer_vs_chain.py`. That null is itself a result: the state holds no intent beyond
  what the checker already sees in the last reply.

### S5. Why the chain is Markov (dynamics)

Use the age-8 units: reply-1-only swaps (50 units) and last-reply-only swaps (16 units). Compare ‖d_label‖, its
projection on μ_r, the GDN ΔS size |ΔS|/|S|, and the attention mass on reply 1 vs reply 8.

- **Forgotten:** reply 1's direction is gone from the state.
- **Present but unused:** reply 1's direction is still there but buys no bits. The footprint result points this
  way: the effect per unit of footprint fell 4× after one reply.

The behavioural numbers (+0.03 vs +0.23) cannot tell these apart; the state can.

### S6 (optional). A good start, seen from inside

At turns 2–10, project teach1 and oracle1 chats (runs_v9/v10) and open chats on μ_r.

- **Prediction:** the gap holds for template rules and closes for per-task rules, as the carry-over did.
- **Why it matters:** it would give the proposed policy (4B start, then defend) a mechanism.

## 4. What counts as a direction of intent

A rule has an intent direction only if it passes all four:

1. *label-specific*: ‖d_label‖ > ‖d_null‖ (A1);
2. *consistent across chats* (A3);
3. *carries the effect*: the projection predicts the bits (A5);
4. *causal*: injecting it into held-out chats moves the bits toward compliance. It must beat the random and
   same-norm controls, without a correctness cost (S3).

| outcome | statement for the write-up |
|---|---|
| passes 1–4 | the history steers along a per-rule direction; the rule line is a weak push along it (M2 if aligned with d_rule, M3 if not) |
| passes 1–3, fails 4 | readable but not writable: the known gap between detection and actuation |
| fails 2 | the signal is specific to each chat: the history works by copying (M1); S2's attention numbers say where |
| A4 passes | a rule-independent "following the instructions" direction exists; not expected, since other-rule cosines are ≈ 0 in runs_v8 |

## 5. Pitfalls and how the design handles them

- **History content vs label.** Handled by the label contrast and its null, and by the matched subset.
- **Different lengths and positions.** The GDN has no positions. RoPE covers only 64 of the 256 head dims, with
  θ = 1e7, so a shift of a few tokens is small. The decision-point readout compares the same token.
- **A few huge residual dimensions can dominate cosines.** Report cosines on the residual stream *after* the next
  layer's input norm (what the layer actually reads), as well as raw ones for comparison with runs_v8.
- **The readout RMSNorm discards size.** Report GDN sizes as |ΔS|/|S|, as before.
- **Fitting and testing on the same chat.** μ_r is always fitted leave-one-chat-out (12 chats).
- **Home advantage.** Probe replies sampled under H+ fit H+ better. Push compares breaking with meeting replies, and
  the probe set is balanced over the 4 cells.
- **Power.** 1–6 units per rule, so results are pooled by class. If S1 is underpowered, the fix is S0b: sample 6
  turn-1 candidates per (chat, rule) for the 16 u-chats of the routed runs. That gives about 80 more units for about
  30 min on an L4.

## 6. Course framing

- **The loop.** The conversation feeds the model's own replies back as input: the closed loop of Lecture 2.
- **How much a history matters.** Measured in the handout's own unit: a per-string code-length difference
  (Thm 2.11).
- **Where it acts.** A state difference in one realization (KV + GDN). Only differences that change continuations
  matter (the meaning quotient, Prop 4.2), so every activation measure here is paired with its bits.
- **Reading a direction** is a probe observer; **reading the last reply's label** is a token observer (Def 4.3).
  S4 asks whether the probe observer sees more than the checker.
- **Writing a direction** is a state actuator. The handout expects steering to be evicted within a window
  (Rem 6.3). Here it is not evicted: in the GDN it decays and is overwritten (D1/D2).
- **From outside the course** (flag it as such):
  - difference-of-means directions and steering vectors (ActAdd; CAA);
  - instruction-following directions from with- vs without-instruction runs, Stolfo et al.
    [2410.12877](https://arxiv.org/abs/2410.12877): this is our d_rule;
  - function vectors from in-context demonstrations, Todd et al. [2310.15213](https://arxiv.org/abs/2310.15213);
  - persona vectors monitored by projection during deployment, Chen et al.
    [2507.21509](https://arxiv.org/abs/2507.21509);
  - residual steering losing coherence over turns, GCAD [2605.10664](https://arxiv.org/abs/2605.10664).
- **Not found in a quick search:** a comparison of a history's direction with the instruction's direction for the
  same rule, or a pathway split of a habit in a hybrid. The search was at abstract level only.

## 7. Cost and order

| stage | code | L4 time | needs |
|---|---|---|---|
| S1 + S2 (one pass) | ~0.5 day: `scripts/history_direction.py`, reusing `push_analysis.hidden/bits`, `measure.Caches` and the swap files | ~1 h (~900 prefills plus ~7k teacher-forced replies; runs_v8 did ~20k in 70 min) | runs_v3 swap folder |
| S3 | ~0.5 day (reuses `inject` and a residual hook) | ~1 h | μ_r from S1 |
| S4 + S5 | ~2 h | ~40 min | runs_v5/v9–v11 open; runs_v3 age-8 units |
| S6, S0b | ~2 h each | ~30 min each | optional |

**Storage.**
- Keep the decision-point vectors per context (≈ 90 MB in fp16).
- Keep per-unit means for the reply readout and the GDN state, not every context: a GDN state is 19 MB in fp32.

**Order.**
1. S1, then the decision gate.
2. S2 and S4: cheap, and informative whichever way the gate goes.
3. S3 only if A1–A3 pass for some class.
