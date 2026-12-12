# hybrid-intent-drift

> **Taking over this project? Start at [`handoff/README.md`](handoff/README.md)**: overview, results, how to run, code guide, decisions, next steps and a run index.

Code for `../hybrid_intent_drift_proposal.md`: *Where intent lives and why it fades in hybrid agents*.
Qwen3.5 interleaves Gated DeltaNet (GDN) layers (fading memory: a fixed-size state per head) with full
attention (eidetic memory: the KV cache). For each standing requirement we measure how much of its effect
is carried by each pathway, how that changes as a session ages, and which control restores it cheapest.

## Layout

| file | what |
|---|---|
| `hid/problems.py` | 32 single-input coding tasks (list or string), with base tests and an empty input |
| `hid/requirements.py` | the 24-requirement bank, its six axes, deterministic checkers, conflicts, minimal pairs, core 12 |
| `hid/checks.py` | code extraction, AST, comments, sandboxed execution (`prlimit`, no fs/network isolation) |
| `hid/sessions.py` | sessions: requirements in the system prompt, one task per user turn, optional CI-log filler, stratified draws |
| `hid/model.py` | model loading, chat prompts with token offsets, sampling (also from a patched cache), hybrid-cache ops, gate recorder |
| `hid/measure.py` | the four caches F, A, G, K and the two-pathway Shapley split (per string and KL) |
| `hid/transport.py` | derivations D1 (linear transport) and D2 (decay + erase split) |
| `scripts/gate_pilot.py` | E0 gate: reproduce the pilot's Table 1 with this harness |
| `scripts/e1_where.py`, `scripts/e1_report.py` | E1 at age 0 and its summary |
| `scripts/compare_runs.py` | paired comparison of two matched E1 runs (e.g. rule placement) |
| `scripts/build_transcripts.py`, `scripts/e2_drift.py` | E2/E3: transcripts once under the full prompt; drift by age with pathway shares, D1/D2 accounting, attention mass |
| `scripts/e2_report.py` | E2 summary: behaviour, lock-in and precedent, the rule's own effect, GDN decay / erase / refresh (resolved heads and all heads), attention mass |
| `scripts/feedback_loop.py`, `scripts/loop_report.py`, `hid/control.py` | E4 feedback control: fresh conversations under no control, verify-and-retry at every turn or the first only, or the rules restated each turn; cost of retries; two-state chain model check |
| `scripts/precedent_swap.py`, `scripts/precedent_report.py`, `hid/swap.py` | causal test of lock-in: earlier replies swapped to meet or miss a rule × rule bullet present or dropped (2×2), plus reply-1-only vs last-reply-only swaps |
| `build_notebook.py` → `colab_runner.ipynb` | Colab notebook: clones this repo (read-only token in Colab Secrets), GPU gate, placement, E1 per model, transcripts + E2, precedent swap, feedback loop; results to Drive |
| `data/` | the 8 pilot replies used by the gate, and the CPU gate reference numbers |
| `handoff/` | handoff documentation: start at `handoff/README.md` |
| `docs/` | copies of the proposal, the prior-work check and the ideas note (originals in `../`) |
| `notes/` | code-verified Qwen3.5-2B architecture write-up (md / tex / pdf) |
| `tests/` | checker cases for all 24 requirements, D1/D2 identities, session and token-level checks; `-m slow` runs real-model checks |

## Running

```bash
uv sync
uv run pytest                    # fast tests (~15 s)
uv run pytest -m slow            # real-model cache checks (CPU, minutes)
PYTHONPATH=. uv run python scripts/gate_pilot.py --threads 16
PYTHONPATH=. uv run python scripts/e1_where.py --sessions 24 --n 6 --threads 16 --out runs/e1_2b
PYTHONPATH=. uv run python scripts/e1_report.py runs/e1_2b
```

## Colab workflow

The repository is private on GitHub (`sainathvav/hybrid-intent-drift`).
1. Upload `colab_runner.ipynb` to Colab **once**, and add a fine-grained read-only token as the Colab secret
   `GH_TOKEN` (instructions are in the notebook).
2. Code changes: commit and push here, then run the notebook's **Update code** cell. No re-upload.
3. Results go to `MyDrive/hybrid_intent_drift_runs`. Each run's `config.json` records the code version
   (git commit, with `-dirty` if there were uncommitted changes).

## Conventions

- `prefill` caches the *whole* prompt; G and K swap the GDN states as they are at the end of the prompt
  (the pilot's definition). The reply's first token is decided before any patch, so it is never scored,
  and patched-cache sampling draws it from the KV owner's run. (Patching one token earlier instead
  shifted the line-length requirement's GDN share by ~0.2: part of that rule is written into the state at
  the last prompt token, by reading the rule through attention. Noted for E3.)
- Effects are code-length differences in bits, `v_c(y) = l(y|A) - l(y|c)` (handout Thm 2.11); KL is a
  diagnostic only.
- Checkers return `None` when a requirement does not apply to a reply (no comments, no `if`, string input
  for R14, a task whose natural empty answer is already `None` for R13').

## Status

See the bottom of this file, updated as runs finish.

### 2026-11-22
- Fast tests 43/43; slow real-model tests 4/4. These cover sampling from a prefilled or expanded cache (matches plain decoding), the identity patch, the Shapley sum, and gate-recorder shapes.
- **E0 gate passed.** `runs/gate/` reproduces the pilot's Table 1 to two decimals. Per-string GDN share of I_w (median): lines 0.86, noloop 0.45, annot 0.34, doc 0.15, raise 0.09.
- Earlier variant, kept in `runs/gate_v1_patch_before_last/`: it patched before the last prompt token, which moved only "lines" (by about 0.2). See Conventions.
- E1 smoke test (`runs/e1_smoke`, 1 session, n=3): about 3.5 min per session on CPU. With the rules in the system prompt, Qwen3.5-2B ignored R2, R10 and R15 in 3 of 3 first-turn replies. This is the floor effect anticipated as Risk 6.
- E1 full run started in `runs/e1_2b` (24 sessions × n=6, about 3 h on CPU).
- **E1 done** (`runs/e1_2b`; 24 sessions × n=6, 5 sessions per requirement, 2.9 h on CPU). Report: `runs/e1_2b/report.md`.
  - *H1a supported.* GDN share falls as the payload gets more exact: Spearman −0.55 over 24 requirements, on both measures.
  - *Most GDN-borne (KL share):* French comments 0.88, lines ≤ 47 0.71, lines ≤ 60 0.64, lowercase comments 0.47, code-only 0.40.
  - *Least GDN-borne:* `# end` 0.03, `raise ValueError` 0.05, return None 0.06, docstring "Return" 0.10, tags 0.11, `# reply N` 0.13.
  - *Minimal pairs (KL).*
    - P2 −0.19 [−0.20, −0.03] and P3 −0.08 [−0.13, −0.03]: verbatim is lower than class, as predicted.
    - P1 (60 vs 47): no difference.
    - P4 (raise vs return None): no difference. **The input-conditioned behaviour itself is attention-borne, not just its exact string.** This contradicts H1b's prediction for P4.
    - P7 (tag source): no difference, as predicted.
  - *Floor.* 8 requirements pass < 30% at turn 1 with the rules in the system prompt (R1p, R8, R10p, R15, R16, R17, R18, R18p). Per-string shares on compliant replies are unreliable for them; the KL share is not.
  - *Placement may matter.* No-loops has a share of 0.26 here vs 0.55 in the pilot, which put the rules in the user message.

### 2026-11-23
- **Placement switch.** Sessions take `placement="system"` or `"user"` (the rules go into the first user message). The system text is byte-identical to E1. Token-level clean deletion is tested for both placements.
- **Matched placement re-run started:** `runs/e1_2b_user`. Same 24 sessions, problems and seeds as `runs/e1_2b`. Compare with `scripts/compare_runs.py runs/e1_2b runs/e1_2b_user`.
- **GPU-ready.**
  - Device handling and `--dtype/--device` flags on every script.
  - Attention-only models are supported (Qwen3-1.7B control: no GDN layers, so φ_G ≡ 0).
  - `hid.model.attention_mass` gives π_j for E3-iii and is wired into `e2_drift.py`. Its slow test is not yet run, because RAM is in use by the placement run.
- **Colab notebook** `colab_runner.ipynb`. Its bundle was unpacked and every script imports.
  - The GPU gate (bf16) must match the CPU numbers to 0.03 before anything else is trusted.
  - Default config: E1 on 0.8B / 2B / 4B / Qwen3-1.7B with behavioural shares; E2 on 12 sessions × 16 turns, with and without 2K-token filler.
- **CPU placement run stopped** at the user's request after 8 of 24 sessions. The laptop was swapping: 12.5 GB RSS, swap full, and one session took 80 min instead of 5. The run moves to Colab.
  - *Partial comparison* (`runs/e1_2b_user/compare_partial_8sessions.md`, 1–2 sessions per requirement, preview only): GDN shares are largely unchanged by placement. Compliance changes are mixed, so moving the rules does not by itself fix the floor.
- **Notebook.**
  - Results persist to Google Drive (resumable).
  - Last-position-only logits in forwards that do not score (avoids about 17 GB of logits at 32K tokens).
  - D1/D2 transport rewritten to renormalize each step and to stack all 288 GDN heads in one pass over tokens (new 20k-step test).
  - New step 2a: matched placement comparison on 2B (system vs user), run before choosing PLACEMENT.

### 2026-11-24
- **Placement comparison on Colab** (T4, float32; 24 sessions × n=6; table in `runs/colab/placement_Qwen3.5-2B_compare.md`).
  - *Where rules live does not depend on placement.* Rank correlation of GDN shares between system and user placement is 0.95; every Δshare is ≤ 0.13.
  - *It also replicates the CPU E1 with independent samples:* rank correlation 0.94 (the GPU RNG gives different replies).
  - *Compliance is slightly better with the rules in the first user message:* mean Δpass +0.05 over 24 requirements.
    - `raise ValueError`: +0.27 [+0.17, +0.40].
    - Core 12: 8 up, 1 down, 3 the same.
    - "One sentence before the code" got worse: −0.27.
  - *Larger total effects* for several core rules with user placement (e.g. R13 87→125 bits).
  - **Decision: PLACEMENT = "user" for E2.**
  - R18 is at 0% in both placements: drift for it is measurable only through effects (54–81 bits), not behaviour.
- **Colab E2, filler 0, done on T4** (12 sessions × 16 turns; ages 0–16). The 72 measurements took 87 min after 29 min of transcripts. Results are in Drive and not yet downloaded.
  - *Two recoverable CUDA OOM warnings.* The allocator retried and both measurements completed.
  - *Pass rates as printed suggest "precedent lock-in."* Compliance jumps at age 1 to whatever the turn-1 transcript reply did, then stays. To be checked against `turns.jsonl`.
- **Long-context memory fixes for E2 with filler (L4)**:
  - gate records offloaded to CPU, with k in bf16;
  - one shared prefill of F per probe, with gates recorded during it;
  - replies sampled from that cache instead of re-prefilling the prompt n times;
  - one requirement's caches alive at a time;
  - A's end state reused from its prefill.
  - `causal-conv1d` is now opt-in in the notebook (its source build hung on the L4).
- **D1 check at age 2** (T = 1512, layer 0, R6): for every head whose predicted footprint is above float32 resolution (|ΔS|/|S| ≥ 1e-6), transport matches the true ΔS with cos ≥ 0.9999 and ≤ 1.2% error, with bf16 or float32 k alike.
  - 7 of 16 layer-0 heads decay the rule's footprint below resolution within 1.5k tokens (decay −15 to −5000 nats).
  - E2 now records `logn`, `pred_relT` and `resolved`. Analyses must drop unresolved heads, not weight them by n0.
- **Deeper layers: the footprint is refreshed.**
  - The true ΔS keeps 0.42–0.59 of its initial size at age 2, while transport of the initial footprint predicts about e^-34.
  - Attention keeps reading the rule from the KV cache, so deeper GDN layers get rule-dependent inputs and re-write the difference.
  - Fading memory is continually refreshed from eidetic memory. This is an E3 finding to quantify: true minus transported = refresh.

### 2026-11-24: first E2 analysis (T4, float32, no filler, 12 sessions × 16 turns)
Report: `runs/e2_Qwen3.5-2B_user_f0/report.md`, made with `scripts/e2_report.py`.
- **Lock-in.** Behaviour settles at age 1 instead of fading: 56% of (session, rule) pairs stay at an extreme for every age ≥ 1. Mean |Δpass| is 0.35 from age 0 to 1 vs 0.19 afterwards.
  - Pooled pass rates move both ways; e.g. R2 0.80→0.30, R18 0.03→0.40.
- **Precedent.** Only 4 transcripts are complete in the local copy. Probes pass 62% when transcript reply 1 met the rule vs 26% when it did not.
- **The rule's own effect collapses.** KL(F||A) on the same history, relative to age 0: 0.17 (age 1), 0.09, 0.03, 0.02, 0.01 (age 16).
  - After one reply the instruction is nearly redundant given the history: intent moves from the rule text to the model's own track record.
- **GDN footprint.** Share |ΔS|/|S| goes 0.10 → 0.026.
  - Decay −3.2, erase −1.0 nats at age 16; H3a's "≥ 5× erase" is not met.
  - Refresh +1.2 → +2.4 nats: attention keeps re-writing the footprint.
  - Of the small remaining effect, the GDN share grows 0.23 → about 0.4.
- **Attention dilution.** Mass on the bullet goes 0.030 → 0.0035 (9×).
- **Proposed next: a causal precedent test.** Swap transcript reply 1 for a compliant vs a violating version and compare later turns. E4 should target the precedent (fix the first reply) rather than only re-inject the rule.

### 2026-11-25: long-context fixes (E2 with filler on the L4)
- **Filler size.** `filler_tokens=2000` actually adds about 4,100 tokens per turn, because the fake CI-log lines tokenize to about 25 tokens, not 12. f2000 contexts reach about 62k tokens by turn 16.
  - `sessions.filler()` is deliberately unchanged: E2 rebuilds the exact filler text from it, so the existing transcripts stay valid. Read "2000" as a nominal label.
- **OOM at age 16 (62k tokens, fp32) fixed.** Memory is now bounded by the model, the F and A caches, and one scoring pass:
  - Chunked prefill (8,192 tokens per forward; exact up to float reassociation, about 1e-6 relative).
  - In-place scoring with rewind: crop the attention KV and restore the GDN states. No KV deep copies.
  - G and K are views: the other run's GDN states are swapped in temporarily.
  - Attention-mass span sums are taken inside the hook.
  - Sampling goes one reply at a time when n copies of the context would be large.
  - The F log-softmax rows live on the CPU.
  - `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set in `hid/model.py`.
- **Checks.**
  - New slow tests: chunked = single-pass, in-place scoring rewinds, the G/K views equal the copies, sequential sampling = batched.
  - Regression: one gate problem reproduces the stored gate numbers exactly (max diff 0).

### 2026-11-25: E2 with vs without filler (L4 float32 vs T4 float32, same 12 sessions)
Summary: `runs/runs_v1/compare_f0_f2000.md`; reports in `runs/runs_v1/hybrid_intent_drift_runs/e2_*/report.md`.
- **Turns, not tokens, are the clock.** With ~20× more context (66.8k vs 3.3k tokens at age 16), pass rates are the same (paired difference at age 16: −0.02, 95% CI [−0.15, +0.10]); on average behaviour barely drifts with age at all (0.48 → 0.44 without filler).
- **Precedent, now with all 12 transcripts.** Probe pass rate 0.75 when transcript reply 1 met the rule vs 0.18 (f2000: 0.74 vs 0.10). Still correlational: hence the precedent swap.
- **Attention ignores the filler.** Mass on the bullet at age 1: 0.0117 (312-token context) vs 0.0113 (4,325 tokens).
- **The GDN gates barely forget on the filler.** Median head: 2.3× the decay for 23× the tokens. On the whole footprint, decay at age 16 is −1.08 nats in both runs; the filler adds erase (−1.17 → −1.43).
- **H3a fails more clearly.** The resolved-heads table has survivor bias (51–57% of the footprint still resolved at age 16); the new all-heads table in `e2_report.py` shows erase ≈ decay in the heads that keep the footprint.
- **D1 exact in layer 0 over 66k tokens:** transported = true to 0.01 nats.
- The L4 float32 gate matches the CPU reference to 3 decimals.

### 2026-11-25: precedent swap (step 4 in the notebook)
`scripts/precedent_swap.py` on E2's transcripts. Per (session, rule, age k): replies 1..k are set, at every turn where the rule applies to the transcript reply, to replies that meet it (H+) or miss it (H−); the probe (turn k+1) is sampled with the rule's bullet present or dropped. Replacements are the model's own samples for that turn (the transcript reply when it already has the wanted label), matched to the original on the session's other rules, then base tests. Common random numbers across the four cells. Every probe reply is scored under all four cells (per-string bits, handout Thm 2.11). With `--split-age K`, reply-1-only and last-reply-only swaps at age K (rule present).

### 2026-11-25: precedent swap results (runs/runs_v3)
Summary: `runs/runs_v3/precedent_swap_summary.md`. At the second reply (50 pairs), the earlier reply's effect is +55 points [+38, +69] and the rule's +10 to +23; in bits, 47 vs 6. It reproduces E2's correlation, transfers both ways, and holds on perfectly matched pairs. At reply 9, swapping only reply 1 does nothing (+3); swapping only the latest does +23: a chain, not first-impression lock-in. Later ages are thin (16 and 4 pairs), because settled chats rarely produce the opposite label.

### 2026-11-25: feedback loop (E4), step 5 in the notebook
`scripts/feedback_loop.py` regenerates each session's conversation under `open`, `loop` (verify-and-retry each turn, K draws, keep the first meeting every rule), `early` (retry at turn 1 only) and `restate` (the rules block repeated in every user message). Every turn draws K replies with common random numbers across conditions, giving both the kept reply and the model's own compliance given that history; the loop's retry count and token cost are recorded. `scripts/loop_report.py` also fits the two-state chain (P(pass | previous passed / failed)) on `open` and predicts the long-run rate and how fast an `early` fix wears off.

