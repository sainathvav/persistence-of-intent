# Prior work and novelty check: steering through the Gated DeltaNet state

Written 2026-11-22. This file goes with hybrid_state_steering_ideas.md, which contains the probe results and the ideas A–F.

**How the papers were read.** Each paper was fetched from its arXiv HTML page.
- About 40–80k characters of each paper were read word for word. The rest came back as a model-written summary. Points that depend on a summary are marked [s].
- S0 Tuning, Depth-Aware Steering, DeltaTrace and State Soup were read in full.
- Search cannot prove that something has not been done. The area is moving fast: four of the closest papers appeared between Oct and Nov 2026.

## 1. The papers that matter, grouped by the claim they touch

### Claim 1: which pathway carries a requirement (attention or GDN state)

**Zeng, Feng, Chen: "Who Asks, Who Answers", 2611.01909 (Nov 2026).**
- Models: Qwen3.5-0.8B and 9B, plus Granite4.
- Method: they run a donor prompt and a host prompt that differ only in the queried key. They copy the recurrent states of one block of linear layers from donor to host. This redirects in-context key–value retrieval in 0.99 of cases.
- Conclusion: "linear attention constructs the query, while softmax attention performs the lookup."
- Limits: the task is synthetic dictionary lookup. Nothing on instructions, format or style. They do not swap the attention KV.
- **This is the closest method to our probe.** Our patching design is the same as their transplant, applied to instructions.

**Lee et al.: "Balancing Memory Pathways", 2610.06750 (Oct 2026).**
- Models: Qwen3.5-4B and Nemotron-H-4B.
- Method: they restrict each pathway with masks: attention-only or recurrent-only.
- Results:
  - For retrieval QA, attention dominates. Ablating attention raises NLL by 5.3; ablating the recurrent layers raises it by 1.5.
  - For language modelling the order flips.
  - Verbatim facts survive attention-only restriction better than non-verbatim ones: 63% vs 46%.
- They do no patching between runs, no steering, and nothing on instructions. Their fix is a training-time auxiliary loss.

**Bick, Xing, Gu: Gather-and-Aggregate, 2504.18574 (ICML 2025).**
- Hybrids hand the "aggregate" retrieval role to their attention layers.

**Michalak & Abreu, 2510.19861.**
- In RecurrentGemma and Jamba, ablating attention makes needle retrieval fall to 0%.

**B'MOJO, 2407.06324 (Zancato, …, Achille, Soatto; NeurIPS 2024).**
- This is from the group behind handout ref [1].
- Its realization-theory view: a hybrid has *eidetic* memory (lossless, attention) and *fading* memory (lossy, the state).
- Its argument is that unpredictable tokens must be kept eidetically. It does **not** predict that verbatim content needs eidetic memory while style can live in the fading state.
- It does no patching on a pretrained model.
- Related papers from the same group: Expansion Span (2412.13328) and PICASO (see Claim 2).

**Verdict on Claim 1.** "Copy-type requirements live in attention" is *expected* from the four retrieval papers, so it is not a contribution on its own.

What we found no prior work on:
- attributing **instructions or constraints** to a pathway;
- the finding that **global style and format constraints are carried mostly by the GDN state** (lines 0.87, noloop 0.69);
- doing either with a with/without-requirement contrast.

In B'MOJO's terms the question becomes: *which kinds of intent live in fading memory and which in eidetic memory?* That framing comes from the instructor's own group, which is an asset for the course.

### Claim 2: injecting ΔS_j = S(spec) − S(spec∖r_j) into the state (idea A)

**Paulo, Marshall, Belrose: "Does Transformer Interpretability Transfer to RNNs?", 2404.05971 (EleutherAI, Apr 2024).** **Closest prior art.**
- Models: Mamba-2.8B and RWKV-v5-7B. RWKV-v5 has a matrix state but no delta rule.
- Method: "state steering" with Eq. (1), state_ℓ = E[s_ℓ | z] − E[s_ℓ | ¬z]. The vector is added "at the last token before the model's response", with multipliers between −3 and 3.
- Results:
  - The behaviours are the CAA multiple-choice set, where the effects were small.
  - There is one qualitative per-instruction demo, "(Use French.) − (Write in English.)".
  - State steering and residual steering are "not additive".
- They have no hybrids, no persistence analysis and no instruction-compliance metric.
- **Consequence: contrastive state steering as a method is not new.**

**Young: "S0 Tuning", 2604.01168 (Apr 2026).**
- Method: learns one initial state per GDN layer by gradient descent, with the weights frozen.
- Results:
  - Qwen3.5-4B HumanEval goes from 48.8% to 72.2% (+23.6 pp, 10 seeds), which beats LoRA by +10.8 pp.
  - Qwen3.5-2B gains +19.0 pp.
  - Spider gains nothing.
- Where the state goes: it is injected at **t = 0**. By the last prompt token, its direct influence has fallen to 0.03% of the KL. 23 of 27 fixed problems diverge at the first generated character.
- What it lacks: no prompt baseline, no prompt-derived states, no decay-vs-erase analysis, no reachability.
- **This shows state-side control is strong on exactly our model family.** It also means "a trained GDN state" is taken.

**State Soup, 2406.08423 (Pióro et al. 2024).**
- Mamba states built from in-context demonstrations are stored, retrieved and **averaged**.
- There are no differences and no extrapolation.

**PICASO, 2502.17605 (Liu, Achille, …, Soatto; ICLR 2025).**
- It composes context states through the decay: x = x(u_n) + Σ A(u_n)⋯A(u_{i+1}) x(u_i). The decay here is diagonal, not the delta rule.
- It is for retrieval context, on Mamba-2 only. The authors say hybrids would need KV composition.

**Soupability of documents, 2505.24033.** It pools Mamba2 states for multi-document QA by mean, sum or max.

**LoopCD, 2610.02185 (Apple, Oct 2026).**
- Method: h′ = h_R + ω(h_R − h_1). This is CFG-style extrapolation on a recurrent state, but the recurrence is over **loop depth** in looped transformers, not over tokens.

**Wang & Reid, 2609.32102 (Sep 2026).**
- Steering only the state of Mamba models beats steering the residual stream for concept edits.
- The directions come from a Jacobian lens. The paper says Nemotron's KV "unobserved". There is no GDN model and nothing on instructions.

**Mohan et al. (ASB), 2602.22719.**
- It scales Δ-sensitive subspaces in Mamba-130M by fixed factors.
- Caveat: the reported "+17.5% IFEval" does not match its own Table 6, where the steered score equals the baseline of 72.5. Do not cite that number.

**Zhao: depth-aware steering, 2611.21655.** It works on Qwen3.5-0.8B, but in the **residual stream** only. The GDN state is untouched.

**Verdict on Claim 2.** Adding a contrastive state difference is prior art: Paulo et al. 2024 for Mamba and RWKV, and S0 tuning for a trained GDN state.

What we found no prior work on:
1. delta-rule GDN states in a **hybrid**, where attention also holds the instruction;
2. a **per-requirement, same-prompt** with/without contrast, scored by exact instruction checkers rather than multiple-choice behaviour;
3. **dilution-matched** composition of several requirement deltas;
4. a matched-cost comparison against logit-space CFG/CAD, split-softmax, prompt repetition, and a trained S0.

This would be an incremental empirical contribution. Point 4 against S0 tuning is the most interesting: a training-free state from the prompt versus a state learned by gradient descent.

### Claim 3: choosing the actuator from a causal measurement (idea B)

**Bosco & Srinivasan, "Locating and Steering Refusal Beyond Attention", 2609.04721 (Sep 2026).**
- Models: Falcon-Mamba, Zamba2 and others.
- They choose the intervention site per architecture and then test it with ablations. In Zamba2, ablating the direction at the Mamba site gives 93.3%, against 16.7% at the attention site [s].
- Key line: "a direction estimated at the write site controls refusals, while one estimated in the summed stream does not."
- Limits: one behaviour (refusal). The direction sits at the block output, not in the recurrent state.

**Verdict on Claim 3.** Partly done. "Measure first, then site the actuator" exists for refusal. Routing **each requirement** between actuators of different *kinds* (state injection vs CAD vs masking) has not been done, but it is closer to engineering than to a research claim.

### Claim 4: exact accounting of forgetting (decay vs erase) and the cause of instruction drift (idea C)

**DeltaTrace, 2610.25877 (Oct 2026).**
- It attributes outputs to input tokens through Qwen3.5-9B, including the GDN layers.
- Its finite-difference rules (their Eq. 16) separate the α (decay) path from the β, k (erase/correction) path.
- But it reports **no** decay-vs-erase split, no steering and nothing on instructions.
- This is the algebra we would reuse, so cite it.

**S0 Tuning.** It writes S_T = S₀∏α_t(I − β_t k_t k_tᵀ), but says "our experiments do not isolate which part of the update drives" the effect.

**LongMamba, 2504.16053 (ICLR 2025).**
- It classifies Mamba channels as global or local from their cumulative decay ∏Ā.
- It sets (Ā, B̄) = (1, 0) for low-Δ tokens, which is content-agnostic and serves length extension.
- Our half-life spectrum is the GDN version of its channel classification, so it is not new.

**Li et al., "Instruction (In)Stability", 2402.10962 (COLM 2024).**
- Instruction drift appears within 8 rounds. The authors attribute it to the **decay of attention** on system-prompt tokens.
- Their fix is split-softmax. Baselines: prompt repetition, and CFG in logits.
- Transformers only.

**Lee et al. 2610.06750** looks at pathways in Qwen3.5 over long contexts, but for QA, not instructions.

**Verdict on Claim 4. This is the strongest gap we found.** Nobody has diagnosed instruction drift in hybrid or recurrent models, still less split it into three causes:
1. GDN **decay** forgetting;
2. GDN **delta-rule erase**, where new writes overwrite the instruction's key directions;
3. **attention dilution**, the mechanism Li et al. propose for transformers.

Li et al. supply the protocol and the baselines (split-softmax, repetition, CFG). DeltaTrace supplies the algebra.

**Risk.** Our probe found no GDN forgetting over 60–317 tokens. So the experiment must be multi-turn, with thousands of tokens. "Drift in hybrids is all attention dilution" would also be a publishable negative result.

### Claim 5: write-protecting the instruction through the gates (idea D)

The only gate edit we found is LongMamba's (Ā, B̄) = (1, 0) rule, which is content-agnostic and serves length extension. No paper protects a *specific* instruction, by gate or by key-subspace projection. **New, but only worth doing if Claim 4 finds real forgetting.**

### Claim 6: the gap between the best state and the best prompt (idea E)

Prior work:
- Galim et al. 2410.09016 prove that prefix tuning is upper-bounded by initial-state tuning in SSMs, so state reach ⊇ prompt reach is already known.
- State-offset tuning, 2503.03499.
- S0 tuning, which has no prompt baseline.
- Bhargava et al. on k-ε prompt controllability (handout ref [5]).

**Verdict on Claim 6. Partly new.** The containment is known. A measured *gap* in a GDN hybrid, in proper time or Levin cost, between the best k-token prompt and the best injected state is not. This is a concrete instance of handout §9, "reach under norm-bounded soft inputs".

## 2. Summary

| Idea | Status | Closest prior work |
|---|---|---|
| Copy-type requirements carried by attention | known (expected) | 2504.18574, 2510.19861, 2610.06750 |
| Style/format requirements carried by the GDN state; instruction-level pathway attribution | **apparently new** | 2611.01909 (method), B'MOJO (vocabulary) |
| Adding a contrastive state difference | **not new** | 2404.05971; S0 tuning 2604.01168 |
| …per requirement, GDN hybrid, scored by exact checkers, dilution-matched, vs CFG/S0 at matched cost | incremental | same |
| Per-requirement actuator routing | partly done | 2609.04721 |
| Half-life / timescale spectrum | known in spirit | LongMamba 2504.16053 |
| Decay vs erase vs attention-dilution account of instruction drift in hybrids | **apparently new** | 2402.10962 (protocol), DeltaTrace 2610.25877 (algebra) |
| Gate or key-subspace write-protection of an instruction | new, but depends on the row above | LongMamba (content-agnostic) |
| Measured state-vs-prompt reach gap | partly new | 2410.09016, S0 tuning |

## 3. Recommended framing if we pursue this

**"Where do intents live in a hybrid model, and why do they fade?"** In B'MOJO's terms: which requirements live in fading memory and which in eidetic memory.
1. **Attribution.** Run with/without-requirement patching of GDN state vs attention KV, scored by deterministic requirement checkers.
   - Data: IFEval-style constraints plus CodeIF-Bench.
   - Models: Qwen3.5 0.8B/2B/4B plus one Mamba-2 hybrid (Nemotron-H or Granite4) as a check across architectures.
2. **Drift.** Use the multi-turn protocol of Li et al. on the hybrid. Decompose the loss of each requirement's influence into decay, erase and attention dilution. Use exact GDN transport for the first two and patching for the third.
3. **Control, as the payoff.** Pick the actuator according to where the requirement lives:
   - ΔS injection for state-borne requirements;
   - split-softmax or CAD for attention-borne ones.

   Compare at matched cost against prompt repetition, CFG and a trained S0.

Contributions 1 and 2 are where novelty is likely. Contribution 3 is the usable result.

**Must cite:**
- Paulo et al. 2404.05971 and S0 Tuning 2604.01168, so we do not claim state steering itself;
- Zeng et al. 2611.01909, whose method we follow;
- Li et al. 2402.10962;
- DeltaTrace;
- B'MOJO, PICASO and Expansion Span, because of course fit.

## Sources
- Who Asks, Who Answers: https://arxiv.org/abs/2611.01909
- Balancing Memory Pathways: https://arxiv.org/abs/2610.06750
- Some Attention is All You Need for Retrieval: https://arxiv.org/abs/2510.19861
- Gather-and-Aggregate: https://arxiv.org/abs/2504.18574
- B'MOJO: https://arxiv.org/abs/2407.06324
- Expansion Span: https://arxiv.org/abs/2412.13328
- PICASO: https://arxiv.org/abs/2502.17605
- State Soup: https://arxiv.org/abs/2406.08423
- Soupability: https://arxiv.org/abs/2505.24033
- Does Transformer Interpretability Transfer to RNNs?: https://arxiv.org/abs/2404.05971
- S0 Tuning: https://arxiv.org/abs/2604.01168
- Depth-aware steering: https://arxiv.org/abs/2611.21655
- DeltaTrace: https://arxiv.org/abs/2610.25877
- Global workspace in Mamba: https://arxiv.org/abs/2609.32102
- Activation subspace bottlenecks: https://arxiv.org/abs/2602.22719
- Refusal beyond attention: https://arxiv.org/abs/2609.04721
- Instruction (in)stability: https://arxiv.org/abs/2402.10962
- LoopCD: https://arxiv.org/abs/2610.02185
- LongMamba: https://arxiv.org/abs/2504.16053
- PEFT of SSMs (Galim et al.): https://arxiv.org/abs/2410.09016
- State-offset tuning: https://arxiv.org/abs/2503.03499
