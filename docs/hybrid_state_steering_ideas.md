# Steering through the hybrid architecture of Qwen3.5

Written 2026-11-22. This builds on the intent-steering demo: the same model, the same 8 tasks and the same 5 requirements.

## 1. What the architecture gives us

Facts below come from the `config.json` of Qwen3.5-2B and from `transformers/models/qwen3_5/modeling_qwen3_5.py`.

- **Layout.** There are 24 layers. Every 4th one is full gated attention, so 6 layers are attention layers: 8 query heads, 2 KV heads, head dim 256, with RoPE. The other **18 layers are Gated DeltaNet (GDN)**. Each GDN layer has 16 heads, each with a state matrix S of size 128×128, plus a short convolution with kernel size 4.
- **Update rule.** For each head, with normalized k:

  S_t = α_t (I − β_t k_t k_tᵀ) S_{t−1} + β_t k_t v_tᵀ,  output o_t = S_tᵀ q_t.

  - α_t = exp(−e^{A_log} · softplus(a·x + dt_bias)) lies in (0, 1). It is the *decay* gate.
  - β_t = σ(b·x) is the *write/erase* strength.
- **The whole GDN memory has a fixed size.** It is 18 × 16 × 128 × 128 floats, about 19 MB in fp32, and that size does not depend on the context length.
- **Linear in S for a fixed layer input.** Take two runs that feed the same inputs to a layer. Their state difference then evolves exactly as ΔS_t = α_t (I − β_t k_t k_tᵀ) ΔS_{t−1}.
  - So the requirement's footprint in a layer can be transported forward exactly, and every loss of it can be attributed to one of two causes:
    - **decay**, from α, which acts on the whole state;
    - **erase**, from the delta rule, which acts only along the key direction of the new write.
  - These are the "fade" and "override" failure modes from intent_steering_ideas.md.

**How this relates to the handout.** The handout models the agent as a sliding-window shift register.
- Prop 3.1: the shift A is nilpotent.
- Thm 3.4: the prompt is evicted after c steps.
- Rem 6.3: soft prompts and steering are evicted within one window.
- §9 leaves KV-cache and SSM realizations out of scope.

A hybrid model fits none of this.
- The attention layers never evict within the 262K context. The prompt is a marginally stable mode, which is the handout's "hidden context" case after Prop 3.2.
- The GDN layers are a contractive time-varying system whose forgetting rate is set by the gates, not by a window.

So "steering is evicted within one window" becomes something you can measure for each head. *(This framing is mine, not the handout's.)*

## 2. Measurement: where does each requirement live?

The script is `intent-steering/demo/gdn_probe.py`. Results are in `intent-steering/runs/demo1/gdn_probe.{json,log}`. It covers 8 problems × 5 requirements, using one full-prompt reply per problem, teacher-forced. Here F is the prompt with requirement r and A is the prompt without it.

- **Recovery.** Start from A's cache, but give it F's GDN states (both recurrent and conv). Recovery is 1 − KL(F‖patched)/KL(F‖A), summed over the reply tokens.
- **Removal.** Start from F's cache, but give it A's GDN states. Removal is KL(F‖patched)/KL(F‖A).

| requirement | KL F‖A (bits, median) | recovery by GDN state | removal by GDN state |
|---|---|---|---|
| lines (≤ 60 chars) | 2.2 | **0.87** | 0.67 |
| noloop | 5.1 | **0.69** | 0.42 |
| annot | 3.2 | 0.45 | 0.19 |
| doc ("Return…") | 11.1 | 0.20 | 0.08 |
| raise (`ValueError("empty input")`) | 25.0 | **0.15** | 0.02 |

The top-10 KL tokens give the same numbers to within ±0.05. The pattern holds in all 8 problems, with one exception: annot in `max_subarray_sum` scores 0.15.

**What the table shows:**
1. **Style constraints live in the recurrent state. Constraints that need text copied live in attention.**
   - `lines` and `noloop` are global properties of the output, and the 128×128 GDN states carry most of them.
   - `raise` and `doc` require reproducing exact strings, and attention carries them, since copying is retrieval. The same two requirements showed lexical echo in the earlier boost experiments.
2. **The two paths are redundant.** Recovery is larger than removal: with F's KV cache, attention can partly rebuild a requirement whose GDN state was removed.
3. **Over these replies of 60–317 tokens, the GDN state does not forget the requirement.**
   - About 90% of ‖ΔS₀‖² sits in heads whose median half-life is longer than the reply.
   - For the top 10% of heads by ‖ΔS₀‖, the true ‖ΔS_end‖/‖ΔS₀‖ is 0.90.
   - Of the loss that does occur, the mass-weighted log-loss is 3.4 nats from decay and 0.3 nats from erase. Most of that comes from fast heads, which carry little of the requirement.
   - The frozen-input transport matches the true end-of-reply ΔS with a cosine of 0.68 for the top heads and 0.56 weighted. That is a moderate fit: upstream changes matter.
4. **Head timescales cover about 7 decades.** The median half-life is 51 tokens, the lower quartile 5, and the upper quartile 1.7K. 10% of heads are above 6.7K tokens.
   - Layer 1 is almost memoryless, with a median half-life of 1.5 tokens.
   - Layers 0, 5, 12 and 18 are long-memory, with medians of about 800–1200 tokens.

**Caveats.**
- One reply per problem, one model, teacher-forced on F's reply.
- The KL here is a contrast measure. In course terms, the summed per-token log-ratio along the reply is I_w(y : r) (Thm 2.11).
- Of the 11,520 per-head transports, 17% underflowed to 0. These are fast heads, and they are excluded from the decay/erase split.

## 3. Approaches this suggests

**A. Requirement-state injection, a zero-cost actuator for style constraints.**
- ΔS_j = S(spec) − S(spec∖r_j) at the end of the prompt is a fixed-size "requirement memory".
- To steer, set S ← S + γ·ΔS_j once, or on a detected violation, and then decode normally.
- Every later token costs nothing extra. The contrast boost (CAD) needs a second forward pass at every step.
- **Dilution-matched** version: compute ΔS_j from the prompt that has *only* r_j, and add it to the joint state. This tests whether the measured 9× dilution of annot comes from GDN interference.
- Predicted to work for lines and noloop (recovery 0.7–0.9), and to fail for raise and doc.
- Baselines: CAD boost, monitor masking, and repeating the requirement in the prompt (handout §8, "re-inject persistent constraints").

**B. Route actuators by where the requirement lives.**
- The recovery score is one extra prefill plus one reply pass, and it classifies each requirement:
  - **state-borne** → state injection (A);
  - **attention-borne** → attention-side control: CAD on that requirement, monitor masking, or re-inserting the requirement text close to the decision point.
- This turns "which actuator?" from a guess into a measurement.

**C. Exact memory accounting as a fade/override diagnostic.** This one is theory plus a monitor.
- The transport ΔS_t = Φ(t₀, t)·ΔS₀ assigns each lost bit of requirement memory to decay or to erase, and names the token that caused it.
- §2 suggests short code replies do not exercise this.
- The test belongs in long horizons: multi-turn CodeIF-Bench L-2/L-3 and agent loops with tool output. There the GDN half-lives (≈50 tokens median) are much shorter than the context.
- The open question is whether instruction drift in long sessions is GDN forgetting (fixable in state) or attention dilution (not fixable there).

**D. Gate actuation, i.e. write-protecting the requirement.**
- Clamp α → 1 on the few heads that carry ΔS_j. Alternatively, project generation-time keys off the span of ΔS_j's row space, so later writes cannot erase it.
- This costs no extra passes. It only pays off if C finds real forgetting at long horizons.
- Risk: the hidden states become ones the model never saw in training.

**E. Compile the spec into a state: reachability.** This is the most theoretical option.
- State tuning means optimizing S₀ directly with the weights frozen (RWKV-7 state tuning, 2504.05097). It finds states that no short prompt reaches.
- The gap between "best k-token prompt" and "best injected state" is a concrete instance of the handout §9 open problem, reach under norm-bounded soft inputs, and of Def 3.3.
- In a hybrid model only the GDN part can be injected this way. The attention part still needs tokens.

**F. Practical: rollback is harder than in a pure transformer.**
- KV caches can be truncated, but GDN states cannot be rewound.
- Rollback therefore needs saved snapshots, about 19 MB each plus the conv states. Where to place them is a real cost decision, which ties back to the checkpointing in Thm 6.4.
- Any rollback-based steering in intent-steering must clone the cache. HF's `DynamicCache` stores `recurrent_states[0]` and `conv_states[0]` on each `LinearAttentionLayer`.

**Recommended first step: A plus B on the existing demo.**
- Inject ΔS_j for lines, noloop and annot, and measure the violation rate against the CAD boost, at equal cost.
- Then run C on a multi-turn setting.
- On CPU this takes hours, not days. Each probe pass above took about 15 s.

## 4. Prior art (abstract or search-summary level only, not read in full)

**Superseded by hybrid_state_prior_work.md (2026-11-22), which reads the papers in detail.** In short: contrastive state steering is prior art (Paulo et al. 2404.05971; S0 Tuning 2604.01168). Instruction-level pathway attribution and a decay/erase/attention account of drift in hybrids look new.

- **SSM steering.**
  - Delta-sensitive subspace steering in Mamba (2602.22719) reports IFEval gains.
  - "Residual streams read, recurrent states remember" (2609.32102): steering the state alone works better than steering the residual stream plus the state in Mamba-3.
- **Hybrid Qwen3.5.** Depth-aware persona steering on Qwen3.5-0.8B (2611.21655) uses residual-stream vectors, not GDN state.
- **State tuning / initial states.** RWKV-7 state tuning (2504.05097); Ruiz & Gu on length generalization via initial states (2507.02782).
- **GDN memory editing as architecture design.** Gated DeltaNet-2 (2605.22791), Kaczmarz LA (2605.08587), and a "hippocampus" exact cache for evicted state (2607.02303). The last reports GDN state saturating beyond its training length.
- **Not found:** contrast-derived per-requirement state deltas, state-vs-attention attribution of instructions, or gate write-protection for instructions. Absence in a search is weak evidence.
