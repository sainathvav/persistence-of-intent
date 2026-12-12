# 5. Decisions and lessons

## Decisions (and why)

| decision | why |
|---|---|
| Main model **Qwen3.5-2B**; size check 0.8B; attention-only control **Qwen3-1.7B** | 2B fits in float32 on a T4 or L4 and follows rules reasonably. 1.7B is the closest attention-only Qwen, but it differs in training data and tokenizer, so H4 comparisons are suggestive only. 4B does not fit in float32 on an L4 and was dropped. |
| Thinking off, temperature 0.8, max 384 new tokens | Short, checkable replies; enough variety to estimate pass rates. |
| Rules in the **first user message** (placement "user") | The matched comparison showed slightly better compliance (+0.05 mean, R13 +0.27) with identical GDN shares (rank correlation 0.95). |
| **float32** everywhere | The L4 bf16 gate failed narrowly (lines removal 0.63 vs 0.67); float32 matches the CPU reference to 3 decimals. The notebook default was changed to float32 on 2026-11-25. |
| Patch after the **whole prompt**; first reply token never scored | Patching one token earlier moved "lines" by about 0.2: part of that rule is written into the state at the last prompt token, through attention. |
| **Per-string bits** as the primary measure; KL only as a diagnostic | Instructor framing: ground claims in handout theorems (Thm 2.11), with no Shannon / DPI / IB arguments. |
| Private GitHub repo + Colab `git pull` + results in Drive; only `*.md` from `runs/` in git | Avoids re-uploading the notebook for every change; Drive survives disconnects; raw outputs are too big for git. |
| `filler()` frozen; "2000" kept as a nominal label | E2 rebuilds the f2000 contexts from it. Changing it would invalidate the transcripts. |
| E2: 12 sessions (seed 100) from the core 12; ages 0, 1, 2, 4, 8, 16; 6 replies per probe | Covers every axis level and pairs P2–P4 within the GPU budget. |
| Precedent swap: replacements are the model's own samples, matched on the other rules and base tests; strict (skip a unit if any applicable turn can't be set); common random numbers | Keeps the histories natural and the contrast clean. The cost is thin coverage at later ages. |
| Feedback loop: fresh conversations; K = 4 draws per turn with seeds shared across conditions; the verifier is the same checker | Each turn gives both the kept reply and the model's own compliance given the history. Sharing the checker makes this a best case for the controller (state it). |
| E4 priorities: U6 (verify-and-retry), U1 (restate), plus "early"; then U4 and U2; U3, U5 and U* deprioritized | The results show the history, not the rule's fading signal, drives behaviour. Dilution doesn't matter (the filler result), and the fading trace isn't the bottleneck. |

## Bugs and surprises, with fixes

| problem | cause | fix |
|---|---|---|
| Gate mismatch on "lines" | patched before the last prompt token | patch after the full prompt; skip the first reply token |
| Rules block lost its final newline | the chat template strips trailing whitespace | added `SYSTEM_TAIL` to close the block |
| D1/D2 test failed at long horizons | float64 cancellation near e^-37 | transport renormalizes the direction every step |
| No `batch_repeat_interleave` for the hybrid cache | missing in transformers 5.20 for linear-attention layers | wrote `expand_batch` |
| Wrong samples from patched caches A/G | sampling needs the KV owner's token ids | sample with A's ids; first token from `first_lp` |
| Laptop swapping and OOM-killed during a CPU run | 2B float32 + long contexts on a 31 GB machine with other apps | all long runs on Colab |
| `causal-conv1d` build hung on the L4 | source build | made it opt-in (`INSTALL_CAUSAL_CONV1D`) |
| Layer-0 cosine only 0.86–0.94 at age 2 | heads whose footprint fell below float32 resolution | `resolved` flag; drop unresolved heads |
| E2 analysis on incomplete transcripts | local copy was a stale Drive snapshot | check `done.txt` counts; re-download |
| E2 out of memory at 62k tokens | full-copy caches and full logits | chunked prefill, in-place scoring with rewind, G/K state-swap views, CPU log-softmax rows, sequential sampling (commit 730a0ec) |
| "Decay ≈ 3× erase" looked like partial support for H3a | survivor bias: only slow heads stay resolved | all-heads norm accounting in `e2_report.py` |
| Report labels said "6 attention layers" for Qwen3-1.7B | hard-coded for 2B | labels computed from the data |
| Precedent swap built few histories at ages 4 and 8 | candidates sampled given the original, settled history | known; the feedback loop builds histories turn by turn |
| Lock-in percentage overstated | many rules are already at an extreme at age 0 (68%) | use the precedent split as the main statistic |
| Qwen3-1.7B's lock-in looked strongest | its 6 samples collapse to copies (36% distinct at age 16) | report the sample diversity next to it |
| New notebook steps didn't appear after Update code | Update code pulls scripts, not the uploaded notebook | re-upload the notebook, or paste the step's cell |
| A `pgrep` wait loop never ended | the pattern matched itself | use `pgrep -f "[p]ython scripts/..."` |

## Habits that paid off

- A gate before trusting any new GPU type or dtype.
- Resumable runs with `done.txt` and per-unit writes; config plus code version saved in every run folder.
- Common random numbers across the conditions of a comparison.
- A CPU smoke test with Qwen3-0.6B before any long GPU run.
- Checking a surprising result for selection effects before believing it: survivor bias, stale data, sample
  diversity.
