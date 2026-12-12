# 1. Project overview

The full proposal is `docs/hybrid_intent_drift_proposal.md` (Nov 22, draft v1). This page is the short version,
plus what changed once results came in.

## Questions (proposal §1)

1. **Where** does each standing rule live: in fading memory (the DeltaNet state), in exact memory (the
   attention KV cache), or both? Which property of the rule decides it?
2. **Why** does a rule fade over a session? The proposal named three mechanisms: DeltaNet *decay* (the gate
   shrinks the state), DeltaNet *erase* (a new write overwrites along a matching key), and attention
   *dilution* (the rule's share of attention falls as context grows).
3. **Which control** restores intent at the lowest cost?

What the results added: a fourth mechanism, **precedent**. After the first reply, the model's own previous
replies steer the next one more than the rule does (see `02_results.md`). Question 3 is now framed as "act
on the rule vs act on the history".

## Model

**Qwen3.5-2B** (text part, 1.88B parameters). 24 layers: 18 Gated DeltaNet (GDN) layers and 6 full-attention
layers at indices 3, 7, 11, 15, 19, 23.
- GDN: 16 heads, head dim 128; per head a state S of size 128 × 128 (18.9 MB for all heads in float32), plus
  a short-convolution state (kernel 4).
- Attention: 8 query heads, 2 KV heads, head dim 256, partial RoPE (64 of 256 dims), and an output gate.
- The GDN readout goes through a per-head RMSNorm, so what matters to the model is the *relative* size of a
  state difference, |ΔS| / |S|.
- Controls: **Qwen3.5-0.8B** (same layout, smaller) and **Qwen3-1.7B** (attention only; also differs in
  training data and tokenizer, so it is not a clean architecture comparison).
- Thinking mode is off. Sampling: temperature 0.8, up to 384 new tokens.

Full equations, verified against the HF code: `notes/qwen3_5_architecture.pdf`.

## Sessions

A session is one coding chat (`hid/sessions.py`):
- The first user message is `Project tag: <TAG>.` + the rules block (5 rules) + the first task. This is
  placement `"user"`, chosen after a comparison; placement `"system"` puts the rules in the system prompt.
- Each later user message is one small coding task (32 single-input problems in `hid/problems.py`).
- Optional filler: a synthetic CI log before each task from turn 2 on. The setting "2000" actually adds
  about 4,100 tokens per turn.
- E2 draws 12 sessions (seed 100) from the **core 12** rules, 5 per session, conflict-free and balanced.

**Age** k = number of earlier replies. The probe at age k is the reply to turn k+1.

## The 12 core rules (of a bank of 24, `hid/requirements.py`)

| id | rule | payload | trigger | memory | predicted carrier |
|---|---|---|---|---|---|
| R1 | Keep every line at most 60 characters long. | parameter | global | stateless | fading |
| R2 | Do not use `for` or `while` loops. | none | global | stateless | fading |
| R3 | Type annotations on every parameter and the return value. | class | anchored | stateless | mixed |
| R6 | Write every comment in French. | none | global | stateless | fading |
| R9 | Docstring whose first word is "Return". | verbatim | anchored | stateless | exact |
| R9p | Start every function body with a docstring. | class | anchored | stateless | mixed |
| R10 | Make `# end` the last line of the code. | verbatim | anchored | stateless | exact |
| R13 | If the input is empty, raise `ValueError("empty input")`. | verbatim | input | stateless | exact |
| R13p | If the input is empty, return `None`. | none | input | stateless | open |
| R15 | Every `if` must have an `else`. | none | conditional | stateless | open |
| R17 | First line `# reply N`, N counting replies. | verbatim | anchored | counter | open |
| R18 | Put the project tag from the first message into every docstring. | verbatim | anchored | binding | exact |

Minimal pairs (differ in one axis): P1 R1/R1p (60 vs 47 characters), P2 R9/R9p, P3 R10/R10p, P4 R13/R13p,
P5 R7/R8, P6 R2/R2p, P7 R18p/R18 (tag given in the system prompt vs by the user).

Every rule has a deterministic checker returning True, False, or None (the rule does not apply to this
reply). The 24 rules are organised by six axes (payload, trigger, polarity, level, temporal, memory) with
minimal pairs P1–P7 (proposal §5).

## Measures (proposal §2)

- **Effect of a rule on a reply y:** `v_c(y) = ℓ(y | A) − ℓ(y | c)` in bits, where ℓ is the code length
  (−log₂ probability) under context c. Per-string, by teacher forcing (handout Thm 2.11).
- **Four contexts** for rule r at one probe:
  - F = prompt with r (both memories carry r);
  - A = prompt without r (neither);
  - G = A's KV cache with F's DeltaNet and conv states patched in (only fading memory carries r);
  - K = F's KV cache with A's DeltaNet states (only exact memory carries r).
- **Shapley shares:** `φ_G = ½(v_G + v_F − v_K)`, `φ_K = ½(v_K + v_F − v_G)`; they add up exactly to v_F.
  "GDN share" = φ_G / v_F. A KL version (KL(F‖A) summed over the reply) is the diagnostic used in most tables.
- **Patch point:** the whole prompt is prefilled; states are swapped at its end. The reply's first token is
  decided before any patch, so it is never scored (see `05_decisions_and_lessons.md`).
- **Behaviour:** pass rate of the rule's checker over n sampled replies.

## Derivations (proposal §3), for one GDN head

Update (decay first, then write, as in the HF reference code):
`S_t = α_t (I − β_t k_t k_tᵀ) S_{t−1} + β_t k_t v_tᵀ`, with |k_t| = 1, α_t, β_t ∈ (0, 1).

- **D1 (linear transport).** If two runs' inputs to this layer agree on [t₀, t], their state difference evolves
  linearly: `ΔS_t = Φ(t, t₀) ΔS_{t₀}`, with `Φ = ∏ α_τ (I − β_τ k_τ k_τᵀ)`. Exact in layer 0 (its inputs
  are the token embeddings); an approximation deeper in, where the inputs themselves differ.
- **D2 (decay and erase).** `log|ΔS_t| − log|ΔS_{t₀}| = Σ log α_τ + Σ ½ log(1 − β_τ(2 − β_τ) c_τ²)`, with
  c_τ the cosine between the new key and the stored difference. First sum = decay, second = erase; both ≤ 0,
  and erase needs key alignment.
- **D3 (persistence of an injected state).** An edit δ added at t₀ survives as Φ(t, t₀)δ, so its half-life is
  set by the gate products. This is the hybrid analogue of handout Rem 6.3.

Implementation: `hid/transport.py`, which renormalises every step so long horizons don't underflow.

## Experiments: designed vs done

| id | design | what was run |
|---|---|---|
| E0 | rebuild the harness, reproduce pilot Table 1 | done |
| E1 | φ_G for 24 rules at age 0, by model size | 2B on CPU (system placement); 2B placement comparison on Colab. Not run for 0.8B / 4B (low value now) |
| E2 | effect and pass rate vs age (K turns, L tokens); hybrid vs transformer | 2B with and without filler; 0.8B; Qwen3-1.7B |
| E3 i–iii | shares over age; GDN decay / erase / refresh; attention mass | done inside E2 |
| E3 iv | overwrite test with key-matched distractors (H3b) | not run |
| E3 v | intent updates: modify, revoke, late introduction (H7) | not run |
| new | precedent swap: rewrite earlier replies (2×2 with the rule kept or dropped) | done for 2B |
| E4 | controls U0–U6 and routed U*, priced by cost | U0 open, U1 restate, U6 verify-and-retry (best of 4) and "early" run on 2B. U4 and U2 proposed (see `06_next_steps.md`); U3, U5 and U* judged low value |

## Glossary

- **Fading memory / exact memory:** the DeltaNet state vs the attention KV cache (B'MOJO's fading/eidetic split).
- **GDN share (φ_G):** the fraction of a rule's effect carried by the DeltaNet state.
- **Footprint:** ΔS = S(with rule) − S(without rule) for a DeltaNet head.
- **Refresh:** true footprint minus the D1-transported initial footprint; what attention keeps re-writing into the state.
- **Resolved head:** a head whose predicted footprint is above float32 resolution (|ΔS| / |S| ≥ 1e-6).
- **Precedent / track record:** whether the model's own earlier replies met the rule.
- **Lock-in:** a (session, rule) pair whose pass rate sits at ≤ 1/6 or ≥ 5/6 at every age ≥ 1.
- **f0 / f2000:** no filler / nominal "2000" filler (actually about 4.1k tokens per turn).
