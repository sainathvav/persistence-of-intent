# Handoff: Where Intent Lives and Why It Fades in Hybrid Agents

CS 269 (AI agents as dynamical systems), Fall 2026. Project due about **December 5, 2026**. This folder is
written so a teammate can take over without the original conversation. State as of **2026-11-25**, code at
commit `2e630b5` plus this folder.

## The project in one paragraph

A user gives a coding assistant some standing rules at the start of a chat ("keep lines ≤ 60 characters",
"comments in French", "end with `# end`"). Does the assistant keep following them, why or why not, and
which part of the model carries them? The model is **Qwen3.5-2B**, a *hybrid*: 18 Gated DeltaNet layers
(a fixed-size state that fades: "fading memory") and 6 attention layers (a KV cache that can look back at
every token: "exact" or "eidetic memory"). We measure each rule's effect per memory pathway, how it changes
over 16 turns, the mechanics of the fading state (decay vs overwriting), and whether controls can keep a
chat on its rules.

## Status at a glance

| part | status |
|---|---|
| E0: harness and gate (reproduce the pilot) | done; CPU and GPU float32 gates match |
| E1: where each rule lives (age 0) | done (24 rules, CPU); placement comparison done (Colab) |
| E2: drift over 16 turns | done for 2B (with and without 60k-token filler), 0.8B and Qwen3-1.7B |
| E3: why it fades (decay / erase / refresh, attention mass) | done as part of E2; overwrite test (E3-iv) and intent updates (E3-v) not run |
| Precedent swap (causal test of lock-in) | done for 2B and for the attention-only Qwen3-1.7B (same +55-point history effect) |
| E4: controls | open / verify-and-retry (best of 4) / early / restate / **U4 state re-injection (γ = 1, 2, 4)** run on 2B: checking each reply +28 points; restating +5 and U4 +9, each with 21–26 points less correct code. U4 lifts the fading-memory rule R6 (French comments) from 0.16 to 0.93. U2 (CFG) proposed, not implemented |
| Write-up | not started; a technical Beamer deck with all results through runs_v9 (`slides/`) and a 16-slide lay findings deck exist (see below) |

**Headline so far:** the rules don't drift much on average. After the first reply, what the model does next is
driven by its own recent replies far more than by the rule's text. Rewriting the previous reply moves
compliance by 55 points; the rule's own line moves it by 10–23 points. The influence passes reply to reply,
like a chain. Distance in tokens does not matter. Steering the history works as control: checking each reply
(best of 4) lifts compliance by 28 points, while repeating the rules every turn adds 5 and hurts code correctness.
Re-injecting the rules' trace into the fading memory (U4) helps the rules that live there (French comments
0.16 → 0.93) but not exact-text rules, and it costs correctness at every dose.

## Reading order

1. [01_project_overview.md](01_project_overview.md): question, model, measures, derivations, experiment design, glossary.
2. [02_results.md](02_results.md): every finding with numbers, caveats, and the status of each pre-registered hypothesis.
3. [03_running_experiments.md](03_running_experiments.md): local setup, the Colab workflow, each step's config, run times, getting results back.
4. [04_code_guide.md](04_code_guide.md): module and script map, data formats, conventions that must not change, tests.
5. [05_decisions_and_lessons.md](05_decisions_and_lessons.md): why things are the way they are; bugs hit and how they were fixed.
6. [06_next_steps.md](06_next_steps.md): what to do next, in priority order, with time estimates and open decisions.
7. [run_index.md](run_index.md): every run folder, where it lives, and which report summarizes it.

## Where things live

| what | where |
|---|---|
| Code | private GitHub repo `sainathvav/hybrid-intent-drift`, branch `main` (teammates must be added as collaborators) |
| Proposal, prior-work check, ideas note | `docs/` in the repo (copies; the originals are in the course `Projects/` folder) |
| Qwen3.5 architecture write-up (equations, code-verified) | `notes/qwen3_5_architecture.{md,pdf}` |
| Raw run outputs (jsonl) | **not in git** (`runs/**` is ignored except `*.md`). They live in the owner's Google Drive, `MyDrive/hybrid_intent_drift_runs/`, with local copies in `runs/runs_v1..v11/` and `runs/runs.zip` on the owner's laptop. Ask the owner to share the Drive folder. |
| Reports (markdown) | in git under `runs/`; see [run_index.md](run_index.md) |
| Findings deck (16 slides, lay audience, speaker notes carry the details) | claude.ai artifact "Why Models Stop Following Rules", `https://claude.ai/artifact/FZv7yM5gi2iK9EB4GJ6g8T`. It is private to the owner until shared from its Share menu, and the cover still has a "[Team names]" placeholder. |
| Presentation for the talk (Google Slides, 14 slides + 23 appendix, through runs_v11): motivation, decay is not the problem, the first reply is, open vs closed loop, two recommendations (cost: fix the first reply; persistence + correctness: stronger-model start + defend), internal-state top-up last | `deck/hybrid_intent_drift_talk.pptx` (open with Google Slides); rebuild with `deck/make_figures.py` and `deck/build_deck.js` (see `deck/README.md`). No team names on the title slide yet. |
| Presentation (Beamer, 43 frames + appendix): motivation, real example chats, findings first, methods with the math, all results incl. negative ones, runs_v9 corrected start | `slides/hybrid_intent_drift_talk.{tex,pdf}`; build with `cd slides && latexmk -pdf hybrid_intent_drift_talk.tex`. The author line says "CS 269 project team": add names there. |
| Colab notebook | `colab_runner.ipynb`, built from `build_notebook.py` |

## Ground rules the course and the team set

- **Framing.** The instructor asked us to avoid Shannon-information, data-processing or information-bottleneck
  arguments. Effects are **per-string code-length differences** in bits, `I_w(y : r) = ℓ(y | s∖r) − ℓ(y | s)`
  (handout Thm 2.11), and claims cite the handout by theorem number. KL divergence appears only as a labelled
  diagnostic.
- **Privacy and secrets.** Never print or commit the Colab `GH_TOKEN`; the notebook masks it in errors. Commits
  use the GitHub noreply address, not a personal email.
- **Compute.** Long jobs run on Colab, not on a laptop: the owner's laptop swapped and hit the OOM killer
  during an early CPU run.
