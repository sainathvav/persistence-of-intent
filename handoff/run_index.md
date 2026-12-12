# Run index

**Source of truth:** the owner's Google Drive, `MyDrive/hybrid_intent_drift_runs/` (smoke runs go to
`hybrid_intent_drift_runs_smoke/`). Local copies on the owner's laptop: `runs/runs_v11/` is the most complete
(everything below); `runs_v1/`–`runs_v6/` and `runs/runs.zip` (= v3) are earlier snapshots. Raw outputs are not in git;
the `*.md` reports are.

## Colab runs (all float32, 12 sessions from seed 100 unless stated)

| folder (Drive / `runs/runs_v11/hybrid_intent_drift_runs/`) | experiment | model | code | status | report / summary in git |
|---|---|---|---|---|---|
| `gate_gpu_float32` | E0 GPU gate | 2B | – | matches CPU to 3 decimals (L4); re-run on an A100 on 2026-12-01 (file overwritten; largest deviation 0.0004, passed) | numbers in `handoff/02_results.md` |
| `gate_gpu_bfloat16` | E0 GPU gate | 2B | – | fails "lines" removal (0.63 vs 0.67) | same |
| `placement_Qwen3.5-2B_system`, `_user` | E1 placement comparison, 24 sessions × 6 | 2B | before git | complete (T4) | `runs/colab/placement_Qwen3.5-2B_compare.md` |
| `tx_Qwen3.5-2B_user_f0` | transcripts, 16 turns | 2B | before git | complete (T4) | – |
| `e2_Qwen3.5-2B_user_f0` | E2 / E3, no filler | 2B | before git | 72 / 72 (T4) | `runs/runs_v2/hybrid_intent_drift_runs/e2_Qwen3.5-2B_user_f0/report.md` |
| `tx_Qwen3.5-2B_user_f2000` | transcripts with filler (~4.1k tokens per turn) | 2B | 730a0ec | complete (L4); `turns.jsonl` lacks 4 log lines for t002, but `sessions.jsonl` is complete | – |
| `e2_Qwen3.5-2B_user_f2000` | E2 / E3 with filler | 2B | 730a0ec | 72 / 72 (L4) | `.../e2_Qwen3.5-2B_user_f2000/report.md`; comparison `runs/runs_v1/compare_f0_f2000.md` |
| `tx_Qwen3.5-0.8B_user_f0`, `e2_Qwen3.5-0.8B_user_f0` | E2 / E3 size check | 0.8B | 8d67164 | 72 / 72 | `.../e2_Qwen3.5-0.8B_user_f0/report.md`; `runs/runs_v2/compare_models_f0.md` |
| `tx_Qwen3-1.7B_user_f0`, `e2_Qwen3-1.7B_user_f0` | E2 attention-only control (no GDN rows) | Qwen3-1.7B | 8d67164 | 72 / 72 | `.../e2_Qwen3-1.7B_user_f0/report.md`; `runs/runs_v2/compare_models_f0.md` |
| `swap_Qwen3.5-2B_user_f0` | precedent swap, ages 1, 4, 8, split age 8, n = 8 | 2B | b7b00fc | 396 / 396 units (136 run, 164 skipped) (L4, 1 h 51 min) | `runs/runs_v3/hybrid_intent_drift_runs/swap_Qwen3.5-2B_user_f0/report.md`; `runs/runs_v3/precedent_swap_summary.md` |
| `swap_Qwen3-1.7B_user_f0` | precedent swap, same settings | Qwen3-1.7B | b7b00fc | 396 / 396 units (76 run, 224 skipped) (1 h 21 min) | `runs/runs_v4/hybrid_intent_drift_runs/swap_Qwen3-1.7B_user_f0/report_local.md`; `runs/runs_v4/precedent_swap_1.7B_summary.md` |
| `loop_Qwen3.5-2B_user_f0` | E4 feedback loop: open, loop, early, restate; 1 rollout, K = 4, 16 turns | 2B | 3d2a6b7 | 48 / 48 conversations (L4, 2 h 10 min) | `runs/runs_v5/hybrid_intent_drift_runs/loop_Qwen3.5-2B_user_f0/report_local.md` (per-rule report; the Colab `report.md` predates it); `runs/runs_v5/feedback_loop_summary.md` |
| same folder, added | U4: inject1, inject2, inject4 (same sessions, seeds, K, turns) | 2B | bc4efc2 | 84 / 84 conversations in all (L4, about 2 h for the three) | `runs/runs_v6/hybrid_intent_drift_runs/loop_Qwen3.5-2B_user_f0/report_local.md` (all seven conditions); `runs/runs_v6/u4_injection_summary.md` |
| same folder, added | U4 follow-up: inject0.5, inject1:R1+R2+R6 | 2B | ba87626 | 108 / 108 conversations in all (L4, about 70 min) | `runs/runs_v7/hybrid_intent_drift_runs/loop_Qwen3.5-2B_user_f0/report_local.md` (nine conditions); `runs/runs_v7/u4_followup_summary.md` |
| `push_Qwen3.5-2B_user_f0` | push analysis (teacher-forced; turns 1, 2, 4, 8, 16; pool ≤ 24) | 2B | f0855b2 | 60 / 60 units (L4, 70 min) | `runs/runs_v8/hybrid_intent_drift_runs/push_Qwen3.5-2B_user_f0/report_ordinary.md` (clean) and `report_local.md`; `runs/runs_v8/push_analysis_summary.md` |
| `routed_Qwen3.5-2B_user` | no-repair policies: open, loop, oracle1, oracle4, monitor; 12 fresh chats (seed 200, core 12 + 6 held-out) × 10 turns, K = 4 | 2B | ad0d79a | 60 / 60 conversations (T4, 2 h 20 min); `done.txt` lists monitor under a wrong key (fixed in code) | `runs/runs_v9/hybrid_intent_drift_runs/routed_Qwen3.5-2B_user/report.md`; `runs/runs_v9/prefix_policies_summary.md` |
| same folder, added | stronger-model start: teach1, teach4 (Qwen3.5-4B in bfloat16, best of ≤ 8 draws) | 2B + 4B | 29b781c | 84 / 84 conversations in all (A100, 44 min) | `runs/runs_v10/hybrid_intent_drift_runs/routed_Qwen3.5-2B_user/report.md` (all seven conditions); `runs/runs_v10/teacher_start_summary.md` |
| same folder, added | defend, teach-defend (redraw only on failed tests or a dropped held rule; one draw at a time, ≤ 4) | 2B + 4B | 3f9e392 | 108 / 108 conversations in all (defend 46 min, teach-defend 39 min; GPU not recorded, turn 1 not replayed) | `runs/runs_v11/hybrid_intent_drift_runs/routed_Qwen3.5-2B_user/report.md` (all nine conditions); `runs/runs_v11/defend_summary.md` |

The f0 transcripts and E2 run predate the repository, so their `config.json` has no `code_version`. The code was
functionally the same for these measurements; later commits changed memory use only, and the gate regression was
exact.

## Local-only runs (owner's laptop, CPU)

| folder in `runs/` | what | status |
|---|---|---|
| `gate/` | E0 CPU gate (`gate.jsonl`); the reference numbers are in `data/gate_cpu_reference.json` | done |
| `gate_v1_patch_before_last/` | earlier gate variant that patched one token too early | superseded (kept for the patch-point finding) |
| `e1_2b/` | **E1**, 24 rules, 24 sessions × 6, system placement, 2.9 h | done; `report.md` |
| `e1_2b_user/` | E1 user placement, stopped at 8 of 24 sessions (laptop swapping) | partial; superseded by the Colab placement run |
| `e1_smoke/`, `smoke_e2/` | smoke tests | – |
| `e2_Qwen3.5-2B_user_f0/`, `tx_Qwen3.5-2B_user_f0/` (top level of `runs/`) | early, **stale** copies of the T4 E2 run (only 4 transcripts complete) | superseded by `runs_v1`–`v3`; do not analyze |
| `runs_v1/`–`runs_v11/`, `runs.zip` | snapshots of the Drive folder (v11 = everything above; the zip = v3) | use v11 |
