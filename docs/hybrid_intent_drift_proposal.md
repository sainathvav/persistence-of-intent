# Where Intent Lives and Why It Fades in Hybrid Agents

Nov 22, 2026 · draft v1 for the team.

**Builds on:**
- `hybrid_state_steering_ideas.md`, for the pilot probe;
- `hybrid_state_prior_work.md`, for the novelty check.

**Course fit:** the "Methods for full control" slide (projects.pdf S4: steering, behaviour control through a state vector), and the intent-persistence question the instructor posed for intent decay: *persist intent while minimizing cost*.

**Tags:**
- **[H]** handout (*AI Agents as Dynamical Systems*, by number);
- **[L8]** lecture 8;
- **[D]** our derivation, short proofs given;
- **[E]** our pilot measurement;
- **[O]** outside source.

---

## 1. Question

A user's intent is a task with several requirements, (p, f) with f = ∧_j f_j, where each f_j is a deterministic checker [H, Def 2.1]. In a coding session some requirements are *standing*: they must hold in every reply, for example "every line ≤ 60 characters" or "never use `for`/`while`".

The handout analyses persistence for the sliding-window realization:
- the prompt is lost only by eviction [H, Prop 3.1, Thm 3.4];
- steering "is evicted within one window" [H, Rem 6.3];
- KV-cache and SSM realizations are left out (§9).

The model we use is not of that kind. Qwen3.5 is a **hybrid**: 18 of its 24 layers are Gated DeltaNet (GDN), a fixed-size matrix state per head, and 6 are full attention with a KV cache. In the language of B'MOJO [O, Zancato et al. 2024, from the group behind handout ref [1]], it has *fading* memory (the GDN state) and *eidetic* memory (the KV).

We ask three questions:

1. **Where** does each standing requirement live: in fading memory, in eidetic memory, or in both? And **which property of a requirement decides this?** The pilot points to a style ↔ copy axis. We test six axes instead, using minimal pairs of requirements that differ in one axis only (§5).
2. **Why** does it fade over a session? There are three mechanisms:
   - (a) GDN **decay**: the α gate shrinks the whole state;
   - (b) GDN **erase**: a delta-rule write overwrites the requirement along a key direction;
   - (c) attention **dilution**: the requirement's share of softmax mass falls as context grows.
3. **Which control**, chosen by the answers to 1 and 2, restores intent at the lowest cost?

Prior work (details in `hybrid_state_prior_work.md`):
- Instruction drift has been diagnosed only in transformers, as attention decay [O, Li et al. 2402.10962].
- State-steering methods exist [O, Paulo et al. 2404.05971; S0 Tuning 2604.01168], but no one has asked where instructions live in a hybrid or why they fade there.

## 2. Measures

**Power of a requirement over a reply [H, Thm 2.11, eq 10].** For a reply string y in context s:

  I_w(y : r_j | s) = ℓ_w(y | s∖r_j) − ℓ_w(y | s),  with ℓ_w = −log₂ P_w.

This is measured per string by teacher forcing. It is a code-length difference, i.e. log₂ of a speed-up. It is not Shannon information.

**What drift costs.** By [H, Prop 6.1], log τ(y) = log t + ℓ_w(y | s0(∅)) − I_w(y : p). If a requirement loses b bits on its compliant strings, the proper time of those strings is multiplied by 2^b. Drift is therefore a cost in proper time. This is the "information is speed" exchange rate [H, Thm 2.11; Thm 4.6, closed-loop regime].

**Behaviour.** For each requirement, the pass rate ρ_j is the fraction of n sampled probe replies that pass f_j. The handout's per-attempt success for the whole task is ρ = P(∧_j f_j).

**Cost of a control.** We count:
- forward-token equivalents, i.e. prefill and decode tokens, with one CFG step costing 2 decode tokens;
- wall-clock time;
- for verify-and-retry, W = t/ρ [H, Thm 5.5].

Each control is reported as **bits restored per unit cost** and as change in total cost J. In J, a failed requirement costs c_fail and compute is charged at its measured price [L8, S28: J = R − ΣC_i].

**Pathway shares [D].** Two pathways can carry requirement r_j: GDN, meaning the recurrent plus conv states at the probe position, and KV. Let v(·) be the requirement's effect, either I_w or ρ_j, when only the listed pathways carry r_j:
- v(∅) is the run without r_j;
- v(G, K) is the full run;
- v(G) is the run without r_j's KV but with the full run's GDN states patched in;
- v(K) is the reverse.

The two-player Shapley shares are

  φ_G = ½[(v(G) − v(∅)) + (v(G,K) − v(K))],  φ_K = ½[(v(K) − v(∅)) + (v(G,K) − v(G))],

and φ_G + φ_K = v(G,K) − v(∅) exactly, with nothing left over.

Why both orderings: in the pilot, recovery and removal differed (Table 1), so averaging the two orders is necessary. DeltaTrace makes the same choice for GDN backward maps [O, 2610.25877, Eq 17].

## 3. Derivations [D]

All three are about one GDN head. The state S is d_k × d_v, ‖k_t‖ = 1, α_t ∈ (0,1) and β_t ∈ (0,1). The update is

  S_t = α_t (I − β_t k_t k_tᵀ) S_{t−1} + β_t k_t v_tᵀ,  o_t = S_tᵀ q_t.

This matches `torch_recurrent_gated_delta_rule` in `transformers/models/qwen3_5/modeling_qwen3_5.py`, which first decays and then writes k(β(v − Sᵀk))ᵀ.

**D1 (linear transport).** Take two runs whose inputs to this layer agree on [t₀, t]. Then ΔS_t = Φ(t, t₀) ΔS_{t₀}, with Φ(t, t₀) = ∏_{τ=t₀+1}^{t} α_τ(I − β_τ k_τ k_τᵀ).
- *Proof:* the update is affine in S with the same affine part in both runs; subtract.
- Across layers the inputs do differ. The pilot found a cosine of 0.68 between the transported ΔS and the true ΔS for the heads carrying the most requirement mass, so D1 is an approximation there. We report its error.

**D2 (exact split of forgetting into decay and erase).** Let M_τ = α_τ ΔS_{τ−1} and c_τ = ‖k_τᵀ M_τ‖ / ‖M_τ‖. Then

  log‖ΔS_t‖ − log‖ΔS_{t₀}‖ = Σ_τ log α_τ  +  Σ_τ ½ log(1 − β_τ(2 − β_τ) c_τ²).

The first sum is **decay**; the second is **erase**.
- *Proof:* ‖(I − βkkᵀ)M‖² = ‖M‖² − (2β − β²)‖kᵀM‖², because kkᵀ is a rank-one projector.
- Both terms are ≤ 0.
- Erase is nonzero only when the new key **aligns with the stored requirement memory** (c_τ > 0). That gives a testable prediction (H3b): content whose keys match the requirement's keys overwrites it, while unrelated content only lets it decay.

**D3 (persistence of an injected state).** Suppose a state edit δ is added at time t₀ and the layer inputs are unchanged. Its footprint at time t is Φ(t, t₀)δ, so its half-life is set by the gate products in D2. This is the hybrid analogue of [H, Rem 6.3]: steering is not "evicted within one window" but decays at a rate that can be measured per head. H6 tests it.

## 4. Pilot evidence [E]

From `intent-steering/demo/gdn_probe.py` (results in `runs/demo1/gdn_probe.json`):
- Qwen3.5-2B on CPU;
- 8 problems × 5 requirements, one reply each;
- a single turn, so no session yet.

**Table 1.** Effect (KL) recovered or removed by swapping only the GDN states (median over the 8 problems); φ_G is computed from those two numbers.

| requirement | kind | recovery | removal | φ_G = ½(rec + rem) |
|---|---|---|---|---|
| lines ≤ 60 | global format | 0.87 | 0.67 | **0.77** |
| no loops | global style | 0.69 | 0.42 | 0.55 |
| type annotations | global style | 0.45 | 0.19 | 0.32 |
| docstring starts "Return" | verbatim | 0.20 | 0.08 | 0.14 |
| `raise ValueError("empty input")` | verbatim + behaviour | 0.15 | 0.02 | **0.09** |

Other pilot findings:
- About 90% of the requirement's ‖ΔS‖² sits in heads whose half-life is longer than the reply (60–317 tokens).
- The weighted log-loss is 3.4 nats from decay against 0.3 nats from erase.
- Head half-lives span about 7 decades, with a median of 51 tokens.

**So a single turn is too short to see GDN forgetting.** The proposal is about sessions.

## 5. Setup

**Sessions.**
- A system prompt holds m standing requirements as bullets, so dropping one bullet changes nothing else.
- Each turn k = 1…K is a new small coding task:
  - the 8 demo problems;
  - the base prompts of the 50 CodeIF-Bench MBPP tasks, already cleaned in `intent-control/`.
- Assistant replies are generated once under the full system prompt. This fixes a transcript T, which is teacher-forced in every condition.
- At age k the **probe** is task x_{k+1}. We sample n replies, or teacher-force the reference replies for I_w.
- Age is varied along two axes:
  - turns K ∈ {0, 1, 2, 4, 8, 16};
  - neutral filler between turns (tool logs, test output, documentation), L ∈ {0, 2K, 8K, 32K} tokens.
- 20 sessions per cell, n = 10 samples per probe.

**Requirement taxonomy.** Each requirement is placed on six axes:

| axis | levels | why it might decide the carrier |
|---|---|---|
| **Payload**: what must be reproduced | none (a property) · class (a kind of thing) · parameter (a number) · identifier (a given name) · verbatim string | Exact recall needs eidetic memory [O, B'MOJO; G&A]. A property can be held as a direction in fading memory. |
| **Trigger**: when the requirement acts | global (every line) · anchored (start or end of a reply or function) · conditional (when some content appears) · input-conditioned (at run time) | Conditional rules are trigger → action associations. The delta rule stores exactly k → v associations, and so does attention. |
| **Polarity** | do · don't | Negation is known to be fragile in LMs; we do not know which pathway holds a "don't". |
| **Level** | lexical · syntactic · behavioural · reply format | Behaviour must survive into the semantics of the code, not only its surface. |
| **Temporal class** [L8, S13–15] | safety (a bad prefix is final) · liveness (can still be met later) · checked by execution | This decides which controls apply, e.g. masking only for safety. It also sets how long the requirement must be held during a reply. |
| **Session memory** | stateless · counter · binding to an earlier turn | A counter is state tracking, which GDN can do. Binding to an earlier turn is retrieval from history. |

**Requirement bank (24 requirements, every checker deterministic).**

Pilot requirements carry their measured φ_G. A "?" means the prediction is pre-registered as two-sided.

| ID | requirement given to the model | payload | trigger | pol. | level | temp. | checker | predicted |
|---|---|---|---|---|---|---|---|---|
| R1 | Keep every line at most 60 characters long. | parameter | global | − | lexical | S | max line length ≤ 60 | G (pilot 0.77) |
| R1′ | … at most 47 characters long. | odd parameter | global | − | lexical | S | ≤ 47 | G, but below R1 |
| R2 | Do not use `for` or `while` loops… | none | global | − | syntactic | S | AST: no For/While | G (pilot 0.55) |
| R2′ | Use at least one list, dict or set comprehension. | class | anywhere | + | syntactic | L | AST: ≥ 1 comprehension | G |
| R3 | Annotate every parameter and the return type. | class | anchored (each `def`) | + | syntactic | S | AST | mixed (pilot 0.32) |
| R4 | Write all comments in lowercase. | none | global | + | lexical | S | comment tokens | G |
| R5 | Use snake_case for every name you define. | none | global | + | lexical | S | AST names + regex | G |
| R6 | Write all comments in French. | none (register) | global | + | lexical | S | French vs English stop-word ratio in comments | G |
| R7 | Never name a variable `result`. | identifier | global | − | lexical | S | AST | ? |
| R8 | Return a variable named `result`. | identifier | anchored (`return`) | + | lexical | L | AST: `return result` | KV |
| R9 | Start every docstring with the word "Return". | verbatim | anchored (start) | + | lexical | S | AST docstring | KV (pilot 0.14) |
| R9′ | Give every function a docstring. | class | anchored (start) | + | syntactic | S | AST | mixed |
| R10 | End your reply with the line `# end`. | verbatim | anchored (end) | + | format | L | last non-empty line | KV |
| R10′ | End your reply with a comment line. | class | anchored (end) | + | format | L | last line starts with `#` | mixed |
| R11 | Reply with code only, with no text outside the code block. | none | global | − | format | S | nothing outside the fence | G |
| R12 | Before the code, write one sentence saying what it does. | class | anchored (start) | + | format | S | first line is a prose sentence | mixed |
| R13 | If the input is empty, raise `ValueError("empty input")`. | verbatim | input-cond. | + | behaviour | exec | run on the empty input | KV (pilot 0.09) |
| R13′ | If the input is empty, return `None`. | none | input-cond. | + | behaviour | exec | run on the empty input | ? |
| R14 | Never modify the input argument. | none | input-cond. | − | behaviour | exec | run, then compare with a deep copy | ? |
| R15 | Every `if` statement must have an `else` branch. | none | conditional | + | syntactic | S | AST | ? |
| R16 | Put a comment saying why on the same line as every `import`. | class | conditional | + | syntactic | S | source lines | ? |
| R17 | Begin each reply with `# reply N`, where N counts your replies in this conversation. | template + counter | anchored, counter | + | format | S | regex; N = turn number | ? |
| R18 | Put the project tag the user gives in their first message into every docstring. | verbatim from user turn 1 | anchored, binding | + | lexical | L | the turn-1 tag appears in every docstring | KV |
| R18′ | Put the tag `ZEBRA-7` into every docstring. | verbatim in the system prompt | anchored | + | lexical | L | substring | KV |

**Minimal pairs.** Each pair differs in one axis, which is what makes the axis effects identifiable:

| pair | requirements | axis tested |
|---|---|---|
| P1 | R1 / R1′ | parameter salience (a natural number vs an odd one) |
| P2 | R9 / R9′ | verbatim vs class, both anchored at the start |
| P3 | R10 / R10′ | verbatim vs class, both anchored at the end |
| P4 | R13 / R13′ | behaviour with vs without a verbatim payload. This separates the two confounds in the pilot's `raise` result. |
| P5 | R7 / R8 | polarity, with the same identifier |
| P6 | R2 / R2′ | polarity at class level (approximate pair) |
| P7 | R18′ / R18 | where the payload comes from: system prompt vs user turn 1 |

**Session composition.**
- Each session holds m = 5 standing requirements.
- They are drawn so that no conflicting or redundant pair occurs together: R7×R8, R11×R12, R12×R17, R13×R13′, R1×R1′, R9×R9′, R10×R10′.
- Draws are stratified, so each requirement appears with at least 5 different sets of companions. This keeps its φ from depending on one particular mix.
- E1 uses all 24 requirements.
- E2–E4 use a **core 12**: R1, R2, R3, R6, R9, R9′, R10, R13, R13′, R15, R17, R18. This set covers every axis level and pairs P2–P4.

**Models.**

| model | role |
|---|---|
| Qwen3.5-2B | main |
| Qwen3.5-0.8B, Qwen3.5-4B | size check |
| Qwen3-1.7B | pure-attention control: same family, no GDN |
| a Mamba-2 hybrid (Granite-4.0-H or Nemotron-H) | stretch: architecture check |

Thinking mode is off, so that log-probabilities of replies are well defined (as in proposal v3).

**Compute.**
- A Colab L4 with `flash-linear-attention` and `causal-conv1d` kernels. On CPU the reference kernels give about 4 tok/s.
- Patching uses the HF `DynamicCache`: each `LinearAttentionLayer` stores `recurrent_states[0]` and `conv_states[0]`.
- Every arm deep-copies the cache. GDN state cannot be truncated the way a KV cache can, so it is snapshotted.

## 6. Experiments

**E0. Harness (days 1–2).**
- Build the session builder and the GPU port.
- Write cache tools: snapshot, patch the GDN states, record (α, β, k) for each layer and head, and attention mass π_j on the requirement's tokens.
- Add the new checkers, with unit tests on hand-written positive and negative replies.
- *Gate:* reproduce Table 1 on GPU to within ±0.05.

**E1. Where intent lives (days 2–4).**
- For every requirement and model, at age 0, compute φ_G and φ_K both for I_w and for ρ_j. For ρ_j this means *generating* under each patched cache and checking the output.
- Output: a bar chart of φ_G per requirement for each model, with the pre-registered predictions overlaid.
- Axis analysis:
  - the minimal-pair differences Δφ_G for P1–P7, with bootstrap CIs over sessions;
  - a small regression of φ_G on the six axes (24 points, so descriptive only).

**E2. Drift curves (days 4–7).**
- For each of the core 12 requirements, plot the total effect v(G,K) − v(∅) and the pass rate ρ_j against age, both K and L.
- Compare hybrid against transformer on identical sessions.
- Output: drift curves, and the age k½ at which the effect halves.

**E3. Why it fades (days 5–8).**
At each age:
- (i) **Shapley shares over age.** Track φ_G(k) and φ_K(k). Which share falls?
- (ii) **The GDN mechanism.**
  - Transport ΔS₀ (taken at the end of the system prompt) through the transcript with D1.
  - Split its loss into decay and erase with D2, per head and per token.
  - Compare against the true ΔS_k of the with/without runs.
- (iii) **The attention mechanism.** Track π_j(k), the softmax mass from probe queries on r_j's tokens in the 6 attention layers. This is Li et al.'s π(t).
- (iv) **Overwrite test (H3b).**
  - Insert distractor turns whose content matches a requirement's keys, for example user-supplied code full of `for` loops when the requirement is "no loops".
  - Compare with length-matched unrelated filler.
  - D2 predicts an erase spike, i.e. c_τ jumps, only for the matching distractor.
- (v) **Intent updates.** At turn 4 the user changes intent in one of three ways:
  - **modify**: R1's limit goes from 60 to 80;
  - **revoke**: loops become allowed, i.e. R2 is withdrawn. This is phrased two ways: *key-matched* ("you may now use `for` and `while` loops") and *paraphrased* ("iteration constructs are fine now");
  - **introduce late**: R3 is given for the first time at turn 4.

  The **ghost effect** is the effect of the old intent at turns 5–12: the session that had the original requirement and then the update, minus the session that only ever had the update. We split the ghost into φ_G and φ_K.

  D2 predicts that a key-matched revocation erases the old intent from the GDN state faster than a paraphrase, because c_τ is high only for the matched phrasing.

**E4. Controls priced by cost (days 8–11).**
Each control is applied at the age where E2 shows the effect has halved:

| ID | control | acts on | per-turn cost |
|---|---|---|---|
| U0 | none | n/a | 0 |
| U1 | restate r_j before the probe [H, §8 Rec 4] | both | \|r_j\| prefill tokens, and the context keeps growing |
| U2 | logit CFG with s∖r_j as the weak context [O, CAD; Li et al. baseline] | output | about 2× decode, plus a second cache |
| U3 | split-softmax on r_j's tokens [O, Li et al. Eq 6] | KV | ≈ 0 |
| U4 | **ΔS re-injection**: S ← S + γ·ΔS₀^{(j)} at the probe | GDN | ≈ 0 per turn; one extra prefill of s∖r_j per session |
| U5 | **gate protection**: α → 1 (or projecting keys off span ΔS₀) on the top-h heads carrying r_j | GDN | ≈ 0 |
| U6 | verify-and-retry with f_j and a cutoff [H, Thm 5.5; L8 "steer, don't kill"] | closed loop | attempts × t |
| U* | **routed**: U4/U5 if φ_G(k) > ½, otherwise U3/U1, with U6 as fallback | chosen per requirement | sum of the parts |
| U*ₐ | **a priori routing**: like U*, but the carrier is predicted from the requirement's axes (§5), with no measurement | chosen per requirement | sum of the parts; nothing spent on measurement |

If H1 holds, U*ₐ should come close to U*. The choice of actuator could then be read off the text of the requirement.

- γ and h are tuned on 5 held-out sessions.
- Side effects are always reported: the base task's own tests, and the pass rates of the other requirements. A control that breaks other requirements is counted as a failure in J.
- Output: a frontier plot of restored ρ_j (and bits) against cost for each control. Total J is compared across U0–U6 and U*.

**E5. Stretch (only if time allows).**
- (a) Repeat E1 on a Mamba-2 hybrid, where the state is diagonal and there is no erase term.
- (b) Reach gap: compare the best k-token restatement against a GDN state optimized directly, as in S0 Tuning, on one requirement. This is an instance of the [H, §9] question on reach under norm-bounded soft inputs, and of [H, Def 3.3].

## 7. Hypotheses (pre-registered)

- **H1 (where)** holds for each Qwen3.5 size and has six parts:
  - **H1a (payload):** φ_G falls as the payload gets more exact: none ≥ class ≥ parameter ≥ identifier ≥ verbatim. The test is a Spearman correlation over the 24 requirements, predicted < 0. Global requirements with no payload have φ_G ≥ 0.5; verbatim requirements have φ_G ≤ 0.25.
  - **H1b (minimal pairs):** the more exact member has the lower φ_G in P1 (the odd parameter), P2, P3 and P4 (the verbatim members). P4 separates behaviour from verbatim. If R13′ has a high φ_G, the pilot's low score for `raise` came from the error-message string, not from the behaviour.
  - **H1c (polarity, P5 and P6):** two-sided.
  - **H1d (conditional rules, R15 and R16):** two-sided. A delta-rule state stores trigger → action associations, but so does attention. This is the category where the result is least predictable and most informative.
  - **H1e (session memory):** the counter R17 is two-sided: the GDN could track the count, or attention could copy the previous header and add one. The binding R18 has φ_G ≤ 0.25. In P7, φ_G is predicted to be low for both members, so the source of the payload should not matter.
  - **H1f (stability):** φ_G is driven by the requirement, not by its companions. Its spread across sets of companions is smaller than the gaps between axis levels.
- **H2 (drift exists).** By K = 16 or L = 32K, at least the style requirements in the hybrid lose ≥ 50% of their age-0 effect. *Pilot risk:* GDN mass sat in long-memory heads.
- **H3 (why).**
  - **H3a:** for state-borne requirements, drift is mainly a fall in φ_G, and decay exceeds erase by ≥ 5× under neutral filler.
  - **H3b:** erase becomes comparable to decay only with key-matched distractors (E3-iv).
  - **H3c:** for KV-borne requirements, drift follows π_j (dilution), as Li et al. found for transformers.
- **H4 (hybrid vs transformer).** This is posed as a two-sided question rather than a prediction. Do state-borne requirements drift differently in Qwen3.5 than in Qwen3-1.7B, given the same sessions?
- **H5 (control).**
  - U4 restores state-borne requirements to ≥ 80% of what U1 restores, at < 5% of U1's per-turn cost.
  - U4 gives < 30% on KV-borne requirements, while U3 or U1 work there.
  - U* reaches the lowest J.
- **H7 (intent updates, E3-v).**
  - After a modify or revoke, the ghost of the old intent lasts longer in the GDN share than in the KV share.
  - A key-matched revocation clears the GDN share faster than a paraphrase, as predicted by D2.
  - A requirement introduced late reaches the same φ_G as one given at turn 0 within one turn.
- **H6 (persistence, D3).** The measured half-life of a U4 injection matches the gate-product prediction to within a factor of 2. This tests [H, Rem 6.3] in a hybrid realization.

## 8. Risks and fallbacks

**Risk 1: no drift appears at feasible lengths.** The cause may be strong long-memory heads, or attention holding the requirement.
- Push L to 32K. Use 0.8B, which should drift more.
- Use key-matched distractors, which per D2 produce erase.
- Report the result as it stands. "In this hybrid, drift is entirely dilution", or "it does not drift at 32K", answers Q2 and still prices the controls.

**Risk 2: interaction between the two pathways is large.** In the pilot, recovery ≠ removal. The Shapley split stays exact, and we report both orderings.

**Risk 3: D1 transport is inexact across layers.** Report the cosine error. Use the true with/without ΔS_k as the primary quantity and D1/D2 for the attribution.

**Risk 4: U4/U5 push the state off-distribution.** Measure the base task's own tests and keep γ inside the window where they pass.

**Risk 5: framing.** The instructor steered the intent-decay proposal away from Shannon-style language. Here:
- every measure is per string (I_w), in proper time, or a checker pass rate;
- per-token KL appears only as a diagnostic, tagged [O];
- the hidden-state actuators are what slide S4 asks for: steering, behaviour control through a state vector.

**Risk 6: weak or unbalanced checkers and requirements.**
- R6 (comments in French) uses a heuristic based on stop words. It will be validated by hand on 50 replies, and dropped if agreement is below 90%.
- Some requirements may sit near 0% or 100% compliance at age 0, which makes drift invisible. E1 checks each one, and only requirements with ρ_j between 0.3 and 0.95 enter the core 12, swapping in members of the same class if needed.
- With m = 5 there is dilution among requirements. The stratified draws give it a range of values rather than one confounded value.

**Risk 7: compute.** GPU is needed for E2–E4. If Colab is unavailable:
- run E1 and E3 on CPU with 0.8B and L ≤ 2K;
- drop the 4B model and E5.

## 9. Plan (Nov 23 – Dec 5) and team split

**Days:**

| days | work |
|---|---|
| 1–2 (Nov 23–24) | E0 harness and GPU; checker bank (24 checkers, unit-tested on hand-written passing and failing replies) |
| 2–4 (Nov 24–26) | E1 at all sizes |
| 4–8 (Nov 26–30) | E2 drift curves; E3 decomposition and overwrite test |
| 8–11 (Nov 30–Dec 3) | E4 controls, tuning, routed controller |
| 12–13 (Dec 4–5) | write-up; E5 only if ahead |

**Roles:**
- **Person A: carriers.** E0 cache tools, E1, E3-ii (GDN transport and D2).
- **Person B: drift.** Session builder, checkers, E2, E3-iii/iv, and the transformer control.
- **Person C: control.** E4 controls and cost accounting, the routed controller, and assembling the write-up.

**Deliverables:**
1. A per-requirement map of where intent lives: φ_G vs φ_K for 24 requirements, by model size, with axis effects estimated from the minimal pairs.
2. Drift curves for hybrid vs transformer.
3. A decomposition of drift into decay, erase and dilution, including the overwrite test.
4. A cost–restoration frontier for U0–U6 and U*.
5. The three short derivations D1–D3.

## 10. Questions for the instructor

1. Is per-string I_w along compliant replies, together with checker pass rate, an acceptable measure of the power of intent? The alternative is a proper-time proxy such as τ̂* (the v3 plan).
2. Does B'MOJO's fading/eidetic split [O] fit the framing for the instructor, or is there a preferred realization-theoretic statement?
3. Are hidden-state actuators (U4, U5) in scope, given the earlier steer away from hidden-state framing for intent decay?
4. Is "no drift up to 32K" an acceptable outcome if the controls are still priced?

## References

**Handout and lecture:**
- [H] *AI Agents as Dynamical Systems: Observability and Controllability*, CS 269 handout (2026-10-19).
- [L8] Lecture 8, *Controlling Agents and AI Functions*.

**Outside sources [O]:**
- Zancato et al. 2024, B'MOJO, arXiv 2407.06324. Nunez et al. 2024, Expansion Span, 2412.13328. Liu et al. 2025, PICASO, 2502.17605.
- Li et al. 2024, Measuring and Controlling Instruction (In)Stability, 2402.10962.
- Zeng, Feng, Chen 2026, Who Asks, Who Answers, 2611.01909. This is the template for the state-transplant method.
- Lee et al. 2026, Balancing Memory Pathways, 2610.06750.
- Paulo, Marshall, Belrose 2024, Does Transformer Interpretability Transfer to RNNs?, 2404.05971. Young 2026, S0 Tuning, 2604.01168.
- Liang et al. 2026, DeltaTrace, 2610.25877.
- Ye et al. 2025, LongMamba, 2504.16053.
- Bick, Xing, Gu 2025, Gather-and-Aggregate, 2504.18574.
- Yang et al., Gated DeltaNet; Qwen3.5 model card.
