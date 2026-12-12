# Cross-Track Handoff: `hybrid-intent-drift` Guide for the `gravitational-intent` Agent

> **Audience:** An agent that has so far worked only on `gravitational-intent` (Regimes A–D, $\ker(W_K)$ steering, CUSUM context folding, LoRA shootout, verifier-guided debugging).  
> **Purpose:** Orient you to the restructured unified repository at `/Users/yajat/Projects/poi`, explain the `hybrid-intent-drift` (HID) half of the CS 269 project in full technical depth, show how both tracks connect (and where their assumptions differ), and flag the exact conventions and report state you must respect.

---

## 1. Repository Restructure: What Moved Where

The repository has been reorganized so that **`hybrid-intent-drift` is now the root git repository** (`sainathvav/hybrid-intent-drift`, branch `main`, HEAD `fc9ae3a`), and **`gravitational-intent/` now lives inside it as a subdirectory** (no nested `.git`).

```text
/Users/yajat/Projects/poi/               # Root git repo (hybrid-intent-drift)
├── hid/                                 # HID core Python library (models, caches, checkers, repair, intent)
├── scripts/                             # HID experiment, analysis, dashboard, and plotting scripts
├── tests/                               # HID pytest suite (106 fast unit tests + 8 slow real-model tests)
├── docs/                                # HID proposals, prior-work checks, and cross-track analysis
│   ├── topup_and_gravitational.md       # *** MUST READ: direct technical bridge between HID and GI ***
│   ├── intent_direction_proposal.md     # Next HID experiment (step 1 built, awaiting GPU run)
│   ├── history_direction_plan.md        # Mechanistic plan for history directions & habit attribution
│   └── classical_controls*.md           # Two-state Markov chain identification & control analysis
├── handoff/                             # Teammate handoff series (01–06 + run_index.md + this file)
├── report/                              # *** UNIFIED CS 269 FINAL REPORT (LaTeX, all 3 authors) ***
│   ├── main.tex                         # Includes 00–06 (HID) + 06b_gravitational (GI) + 07–09 + Appendix
│   └── sections/06b_gravitational.tex   # Already integrated GI section (Regimes A–C, 9B, Gemma-4, security)
├── deck/ & slides/                      # Presentation builds (PPTX builders + Beamer talk)
├── runs/                                # Local run snapshots (runs_v1..v11); raw *.jsonl gitignored, *.md tracked
├── figures/ & data/ & notes/            # Committed figures, E0 gate reference data, Qwen3.5 math notes
├── build_notebook.py / colab_runner.ipynb  # Colab runner for HID GPU jobs (edit build_notebook.py, not .ipynb)
├── gravitational-intent/                # *** YOUR TRACK (now a subdirectory) ***
│   ├── gravitational_intent/            # core/ (incl. new verifier_debugger.py), eval/ (incl. regime_d), models/
│   ├── notebooks/                       # 00..08 Colab notebooks
│   ├── paper/                           # Standalone GI paper draft
│   ├── results/                         # All GI JSONs, figures (incl. new regime_c_v4/, regime_d_debugging/)
│   └── tests/                           # GI unittest suite
└── lectures/ & ucla-cs269/              # Local CS 269 course materials (gitignored)
```

**Important git hygiene:**
- `runs/**` is gitignored **except** `runs/**/*.md` summaries. Raw `.jsonl` transcripts live on Google Drive (`MyDrive/hybrid_intent_drift_runs/`) and locally in `runs/runs_v11/`.
- Never print or commit `GH_TOKEN` or personal email addresses.

---

## 2. Project Framing & Course Ground Rules (CS 269)

Both tracks belong to the same UCLA CS 269 (Fall 2026) final project by **Hoang-Anh Vo, Sainath Vavilapalli, and Yajat Malhotra**:
> ***Persistence of Intent in Long-Horizon Agents: Controlling Conversation History and Internal State***

**Mandatory course framing rules for any shared writing or analysis (`handoff/README.md`, `report/main.tex`):**
1. **No Shannon-information, data-processing inequality (DPI), or information-bottleneck arguments.**
2. **Primary effect unit:** Per-string code-length difference in **bits** (teacher-forced, citing the course handout `[H, Thm. 2.11]`):
   $$I_w(y : r) = \ell(y \mid s \setminus r) - \ell(y \mid s)$$
   where $\ell(y \mid c) = -\log_2 P_w(y \mid c)$.
3. **KL divergence** is used only as a explicitly labelled diagnostic, never as the primary theoretical claim.
4. Citations to course material use the macros `\Hd{...}` (handout), `\Lec{k}{Sn}` (lecture), and `\Prj{...}` (project slides) in `report/`.

---

## 3. What `hybrid-intent-drift` Studies & What It Found

### 3.1 Testbed, Models, and Conventions
- **Main model:** `Qwen3.5-2B` (24 layers: 18 Gated DeltaNet "fading memory" layers + 6 full-attention "exact/eidetic memory" layers at indices `3, 7, 11, 15, 19, 23`).
  - **Precision:** **float32 everywhere** for HID measurements (`L4 bfloat16` failed the E0 gate on line-length removal: `0.63` vs `0.67`; `L4/A100 float32` matches CPU to 3–4 decimals).
  - **Decoding:** Thinking mode OFF, temperature `0.8`, max `384` new tokens.
- **Controls & Teacher:** `Qwen3.5-0.8B` (smaller hybrid), `Qwen3-1.7B` (attention-only control), and `Qwen3.5-4B` (bfloat16 teacher for `teach1`/`teach4`/`teach-defend`).
- **Benchmark (`hid/problems.py`, `hid/requirements.py`, `hid/sessions.py`):**
  - 32 single-input Python coding tasks with deterministic base unit tests (`hid/checks.py` via `prlimit` subprocess).
  - 24 standing rules organized on 6 axes (payload, trigger, polarity, level, temporal, memory) with minimal pairs `P1–P7` and a balanced `CORE12` subset. Every rule has a deterministic checker returning `True`, `False`, or `None` (not applicable).
  - Each chat assigns 5 conflict-free standing rules placed in the **first user message** (`placement="user"`, starting with `Project tag: <TAG>.`, closed by `SYSTEM_TAIL = "Apply all of these rules to every reply."`), followed by 10–16 turns of coding tasks.
  - Optional synthetic CI-log filler (`filler_tokens=2000`, which actually adds ~4,100 tokens/turn → `66.8K` tokens by age 16).

### 3.2 Experiment-by-Experiment Headline Results (`handoff/02_results.md`)

#### E1: Where Does Each Rule Live? (Age 0, Four-Cache Shapley Split — `hid/measure.py`)
For each rule $r$, HID constructs four caches at the end of the prompt:
- $F$: full prompt (with $r$); $A$: prompt without $r$;
- $G$: $A$'s KV cache + $F$'s DeltaNet/conv states (fading memory only);
- $K$: $F$'s KV cache + $A$'s DeltaNet/conv states (exact attention memory only).
- Shapley split: $\phi_G = \tfrac{1}{2}(v_G + v_F - v_K)$, $\phi_K = \tfrac{1}{2}(v_K + v_F - v_G)$, with $\phi_G + \phi_K \equiv v_F$.

**Findings:**
- **Content determines carrier:** GDN share falls with payload exactness (Spearman `-0.55` over 24 rules, placement-invariant at rank corr `0.95`).
  - **Most GDN-borne (fading memory):** French comments R6 (`0.88`), lines ≤ 47 R1p (`0.71`), lines ≤ 60 R1 (`0.64`), lowercase comments (`0.47`).
  - **Most KV-borne (exact memory):** `# end` last line R10 (`0.03`), `raise ValueError("empty input")` R13 (`0.05`), `return None` on empty R13p (`0.06`), docstring `"Return"` R9 (`0.10`), project tag in docstrings R18 (`0.11`), `# reply N` R17 (`0.13`).
- **Surprise (Minimal Pair P4):** `raise ValueError` (R13) and `return None` (R13p) have the same low GDN share (`0.05` vs `0.06`): **input-conditioned behavior itself lives in attention**, not just verbatim strings.

#### E2 / E3: Does Intent Fade Over 16 Turns, and Why? (`hid/transport.py`, `scripts/e2_drift.py`)
- **Behaviour barely drifts on average (`0.48 → 0.44`), yet the rule's own effect collapses:** `KL(F‖A)` on the same history drops to **17%** of its turn-1 value after 1 reply, and **1%** by age 16.
- **Turns, not tokens, are the clock:** Adding 20× more tokens (`66.8K` vs `3.3K` via CI-log filler) changes compliance by `-0.02 [-0.15, +0.10]`. Attention ignores filler (`0.0117` vs `0.0113` mass on the rule bullet at age 1), and median GDN heads decay at only ~6% per-token rate on filler vs conversation.
- **GDN linear transport (D1/D2):**
  - Layer-0 transport $\Delta S_t = \Phi(t, t_0)\Delta S_{t_0}$ is exact to `0.01` nats over `66K` tokens.
  - **Erase ≈ decay** (`-1.17` vs `-1.08` nats across all heads at age 16), **rejecting** hypothesis H3a (`decay ≥ 5× erase`).
  - **Attention refreshes GDN:** Deeper GDN layers retain `2.4–2.6×` more footprint than transport predicts (`+0.87` to `+0.95` nats refresh) because attention keeps reading the rule from the KV cache and re-writing it into deeper GDN layers.

#### Precedent Swap: The Causal Discovery (`hid/swap.py`, `scripts/precedent_swap.py`)
Why does compliance stay flat while the rule text's own effect collapses to 1%? **Because the model copies its own recent replies.**
- **2×2 Causal Swap** (replace earlier replies with the model's own matched compliant `H+` vs violating `H−` samples × rule line kept `R1` vs dropped `R0`):
  - At age 1 (`Qwen3.5-2B`, 50 pairs): `R1H+ = 0.74`, `R1H− = 0.19`, `R0H+ = 0.51`, `R0H− = 0.09`.
  - **History effect: `+55 pts` `[+38, +69]` (`+47` bits)** vs **Rule line effect: `+10` to `+23 pts` (`+6` bits)**.
- **Recency chain (not first-impression lock-in):** At reply 9 (age 8), swapping *only reply 1* gives `+0.03`; swapping *only reply 8* gives `+0.23`.
- **Not hybrid-specific:** Pure-attention `Qwen3-1.7B` shows the **exact same `+55 pts` history effect** (`0.71` vs `0.16`, 33 pairs).
- **Two-state Markov chain (`docs/classical_controls.md`):** Fitted on open loop, $a = P(\text{meet}\mid\text{met}) = 0.86$ and $b = P(\text{meet}\mid\text{broke}) = 0.10$ predict stationary compliance `0.41` (observed `0.40`) and predict every control condition's own compliance within `0.02`. Furthermore, **82% of contexts are locked** (`0/4` or `4/4` across draws): retries fail in bad histories (~10 draws needed) and succeed immediately in good histories (~1.2 draws).

#### E4: Open-Loop vs. Closed-Loop Control (`scripts/feedback_loop.py`, `scripts/routed_loop.py`, `hid/repair.py`)
1. **Open-loop controls fail and damage code correctness (original 12 `t`-chats, 16 turns):**
   - **Restating rules every turn (`U1`):** `+0.05` rules, **`-0.21` base tests** (longer replies, 12% hit token limit, copied stub habits).
   - **Raw GDN state top-up (`U4`, $S \leftarrow S + \gamma \Delta S_0$):** At $\gamma=1$, `+0.09` avg rules, **`-0.26` base tests**; inverted U at $\gamma=2, 4$ (`-0.52`, `-0.73` tests).
   - **Crucial mechanistic validation of E1:** Top-up selectively restores fading-memory rules — **French comments (R6) jump `0.16 → 0.93`** (`+8.4` bits/unit push in `push_analysis.py`), while exact-text rules move `+0.01`.
   - **Root cause of test loss (`docs/topup_and_gravitational.md`):** At low dose, turn-1 pass rate matches open loop, but unchecked side effects tip a few chats at turn 1 into `pass` or `return None` stubs, which the chat then **copies for 15 turns** (`56–73%` of extra failures sit in just 2 chats).
2. **Closed-loop history control & the Cost-Quality Frontier (12 fresh `u`-chats, core 12 + 6 held-out rules, 10 turns, `runs_v9–v11`):**

| Policy | Per-rule | Held-out rules | All 5 rules | Base tests | Compute (FLOPs) |
|---|---:|---:|---:|---:|---:|
| `open` (no control) | 0.38 | 0.38 | 0.00 | 0.61 | ×1.00 |
| `oracle1` (turn-1 search + deterministic fixer in `hid/repair.py`) | 0.68 | 0.56 | 0.18 | 0.72 | ×1.21 |
| `teach1` (`Qwen3.5-4B` writes turn 1, no fixer) | 0.61 | 0.68 | 0.10 | 0.68 | ×1.25 |
| `loop` (best-of-4 every turn) | 0.58 | 0.42 | 0.05 | 0.82 | ×1.47 |
| **`teach-defend` (`4B` start + defend held rules & tests)** | **0.66** | **0.70** | **0.20** | **0.91** | **×1.49** |
| `oracle4` (turns 1–4 search + fixer) | 0.80 | 0.66 | 0.38 | 0.74 | ×1.57 |
| `monitor` (defend *all* rules every turn) | 0.61 | 0.55 | 0.05 | 0.93 | ×1.90 |

- **Key asymmetry:** A corrected start carries over **visible templates** (`+0.26` to `+0.98`: annotations, tag, `# reply N`, `# end`, docstrings), which are precisely the rules raw GDN top-up cannot reach. It does **not** carry over per-task decisions (line length, no loops, empty input, `if/else`) or code correctness — hence pairing a strong start (`teach1`) with `defend` (redraw ≤ 4 only when tests fail or a held rule drops).
- **Recommended no-repair policy:** `teach-defend` beats per-turn checking (`loop`) on tests (`0.91` vs `0.82`, 8–0–4 chats), all-5 rules (`0.20` vs `0.05`), and held-out rules (`0.70` vs `0.42`) at essentially identical compute (`×1.49` vs `×1.47`).

#### Active Unrun Experiment: Intent Direction (`hid/intent.py`, `scripts/intent_direction.py`, `scripts/intent_report.py`)
- Built 2026-12-06 (`docs/intent_direction_proposal.md`), **not yet run on GPU**.
- Uses 530 natural-experiment groups from `runs_v11` where the *same* `(chat, turn, rule)` gives `≥ 3/4` under one history and `≤ 1/4` under another (including 142 **same-last-label** groups that separate *memory of the last reply* from the *next-reply decision variable*).
- Tests whether a per-rule residual direction `v_r` is readable (T1/T2), causal (T3/T4), non-trivial (T5), and usable as a one-shot turn-1 set-point clamp (`clamp1`) whose effect the precedent chain then carries for free (`×1.00` FLOPs).

---

## 4. How `hybrid-intent-drift` and `gravitational-intent` Connect

Read `docs/topup_and_gravitational.md` in full — it is the team's direct cross-examination of both tracks. Here are the key bridges and tensions you must keep in mind:

### 4.1 The Unifying Mechanism: Self-Generated Precedent
Both tracks arrived at the same core phenomenon from opposite angles:
- **HID** proved causally (`+55 pt` swap) that self-generated history overrides instructions, and that unchecked open-loop pressure (`U4` top-up, `restate`) fails because turn-1 failure habits get copied across the chat.
- **GI's** strongest Tier-2 context-fold wins all work by **purging corrupted self-generated precedent**:
  - Rescuing the non-adopting seed in Regime A;
  - Turn-5 prompt-injection recovery (`0.20 → 0.79`) after folding away the model's poisoned turn;
  - Regime C `v1 → v2` SDK migration (`0/24 → 24/24` `Decimal` import recovery after purging import-free `v1` turns);
  - Your new **Regime D `verifier_debugger.py`** (dead-branch folding back to `[Spec] + [Best Checkpoint] + [Compact Failure Ledger]` to break failed-hypothesis self-conditioning).

### 4.2 Complementary Scope (Why the Final Report Needs Both)
| Dimension | `hybrid-intent-drift` (HID) | `gravitational-intent` (GI) |
|---|---|---|
| **Setting** | Static standing coding rules (`Qwen3.5-2B`, 10–16 turns, up to `66.8K` filler) | Long-horizon goal drift (`Qwen3.5-4B/9B` up to `120.6K`, `Gemma-4-E4B-it`), mid-session revisions, prompt injection, SQLite coding & debugging |
| **Mechanistic Tool** | Exact 4-cache `F/A/G/K` Shapley split + exact D1/D2 GDN transport + 2×2 precedent swap | Residual-stream contrastive attractor + $\ker(W_K)$ spherical projection + Full-Attention EWMA/CUSUM observer |
| **Control Philosophy** | **History control:** prevent bad precedent at turn 1 (`4B start`) + defend held rules & unit tests (`teach-defend`) | **Closed-loop internal + context control:** Tier-1 deadband steering in $\ker(W_K)$ + Tier-2 intent-anchored context fold + verifier repulsion |
| **Blind Spot Covered by the Other** | Assumes static rules, no untrusted tool outputs, no mid-session revocations | Cannot isolate GDN vs KV causal shares; Tier-1 steering alone matches no control on static coding (`0.22` vs `0.23` in Regime C v3) |

### 4.3 Critical Cross-Track Technical Caveats (Do Not Overclaim!)
When writing joint code, experiments, or report prose, respect these empirically verified constraints from `docs/topup_and_gravitational.md`:
1. **No $\ker(W_K)$ on `Qwen3.5-2B` DeltaNet:** `Qwen3.5-2B`'s DeltaNet key projections are **square**, so there is no non-trivial nullspace there (unlike GQA Full-Attention layers on `4B`/`9B` where $d_{\text{model}} > d_k$). Also, projecting into $\ker(W_K^{(\ell+1)})$ still moves *later* layers' keys by `10–20%` (measured on `0.8B`).
2. **Norm preservation vs. DeltaNet RMSNorm:** DeltaNet readouts are already RMS-normalized per head, so norm preservation buys less there than in unnormalized residual pathways.
3. **Drift observer vs. turn index & exact checkers:** On HID's coding tasks, deterministic AST/test checkers are exact (`Def 4.3` token observer). On GI's Regime A portfolio trace, GI's drift observer AUROC (`0.815`) was comparable to the turn index alone (`0.83–0.86`) — avoid claiming the observer universally outperforms deterministic verifiers when exact verifiers exist.
4. **Why GI's generic Tier-2 fold needed adaptation for HID (`teach-defend-prune`):** GI's `trigger_tier2_fold` keeps the *latest* exchange for format continuity and summarizes earlier turns. On HID's recency chain, keeping a *failing* last reply keeps the strongest bad precedent (`+0.23`), while summarizing away earlier compliant replies drops good precedent. HID's proposed adaptation (`teach-defend-prune`) drops *only* failing fallback exchanges while keeping compliant ones — closely echoing your new `verifier_debugger.py` best-checkpoint folding!
5. **Compute accounting:** Prefix-cached servers do not re-read the prompt every turn, so context-fold FLOP savings apply mainly under full-prefill accounting (not prefix-cached generation accounting).

---

## 5. Current State of the Unified Report (`report/`)

The team's final CS 269 LaTeX report is in `/Users/yajat/Projects/poi/report/main.tex`:
- **Written in full prose:**
  - `sections/00_abstract.tex` (integrates both HID and GI)
  - `sections/01_introduction.tex` (5 contribution bullets covering both tracks)
  - `sections/02_background.tex` (course mapping table covering both tracks)
  - `sections/03_setup.tex` (HID setup)
  - **`sections/06b_gravitational.tex`** (concise ~1.5–2 page GI section: why naive top-up fails, 4-component GI method with equations, Regime A low-carbon portfolio figure `figures/fig_gi_portfolio.png` + table, cross-regime summary of Regime B/LoRA/Regime C v3/9B 120.6K/Gemma-4/security, and explicit self-generated precedent bridge to HID)
  - `sections/A_appendix.tex` (HID mechanistic appendices)
- **Still in `\begin{planned}` outline boxes (teammates' active drafts — do NOT overwrite Sections 4–6 without asking the user):**
  - `sections/04_where_and_fade.tex`, `sections/05_precedent.tex`, `sections/06_control.tex`
  - `sections/07_discussion.tex` and `sections/08_conclusion.tex` (both already updated to include GI citations, boundary conditions, and unified synthesis inside their `\begin{planned}` blocks)
  - `sections/09_contributions.tex` (Yajat's bullet drafted; Hoang-Anh & Sainath `\todo{}` placeholders left intact)
- **Not yet reflected in `report/`:** Your newest uncommitted GI work in `gravitational-intent/` (`regime_c_v4/`, `regime_d_debugging/`, `core/verifier_debugger.py`, `notebooks/08_verifier_guided_debugging.ipynb`). Check with the user before adding Regime C v4 / Regime D to `report/sections/06b_gravitational.tex`.
- **Note on LaTeX builds:** `latexmk`/`pdflatex` is not installed locally on this Mac; rebuild `report/main.pdf` via Overleaf or on a machine with TeX Live (`cd report && latexmk -pdf main.tex`).

---

## 6. Code Guide, Invariants, and Quick Commands

### Key HID Modules (`hid/`)
| Module | Responsibility |
|---|---|
| `hid/problems.py` | 32 single-input Python tasks, base tests, empty inputs |
| `hid/requirements.py` | 24-rule bank, 6 axes, deterministic checkers, `CORE12`, `PAIRS`, `CONFLICTS` |
| `hid/checks.py` | Code extraction, AST/comment/docstring parsing, `prlimit` test runner |
| `hid/sessions.py` | Session generator, message formatting, CI-log `filler()`, `draw_sessions()` |
| `hid/model.py` | Model loader (`LM`), chunked `prefill`, in-place `score` with rewind, GDN state ops, `GateRecorder`, `attention_mass` |
| `hid/measure.py` | Four caches (`F, A, G, K`) as zero-copy views + per-string bits & KL Shapley splits |
| `hid/transport.py` | Step-renormalized D1 linear transport & D2 decay/erase split over all GDN heads |
| `hid/swap.py` | Precedent-swap candidate matching (`pick`) and `H+`/`H−` history construction |
| `hid/control.py` | Feedback-loop selection logic (`compliant`, `first_compliant`, `choose`) |
| `hid/repair.py` | Deterministic offline/online AST & text fixers (fixes 80–100% of violations for 10/12 core rules + 4 held-out rules) |
| `hid/intent.py` | Rebuilds contexts from `runs_v11` logs, forms natural-experiment groups & pair flags for Intent Direction Step 1 |

### Invariants That MUST NOT Be Changed
1. **Patch point:** Always patch GDN states after prefilling the *entire* prompt; never score the first reply token in patched comparisons (`F/A/G/K`).
2. **`hid/sessions.py:filler()`:** Must stay byte-identical so `f2000` transcripts remain reproducible.
3. **`SYSTEM_TAIL` & `Project tag: <TAG>.`:** Required for clean rule-block boundary spans and R18 tag binding.
4. **GDN resolution filter:** Always drop heads below float32 resolution (`resolved` flag) or use all-heads norm accounting to avoid survivor bias.
5. **Notebook edits:** Edit `build_notebook.py` and run `uv run python build_notebook.py`; do not hand-edit `colab_runner.ipynb`.

### Running Tests (Both Tracks)
```bash
# HID fast test suite (106 tests, ~18 s)
uv run pytest

# HID slow real-model tests (CPU, several minutes)
uv run pytest -m slow

# GI test suite
cd gravitational-intent && python3 -m unittest discover -s tests -v
```

### Where to Read More (in order)
1. `docs/topup_and_gravitational.md` — Best single document bridging both tracks.
2. `handoff/01_project_overview.md` & `handoff/02_results.md` — Complete HID definitions, tables, and hypothesis verdicts.
3. `handoff/04_code_guide.md` & `handoff/05_decisions_and_lessons.md` — Script map, JSONL schemas, and bug/gotcha history.
4. `docs/intent_direction_proposal.md` — Spec for the next HID GPU experiment.
5. `report/main.tex` & `report/sections/06b_gravitational.tex` — Current unified report structure.
