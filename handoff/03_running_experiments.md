# 3. Running experiments

## Local setup (for tests, reports, and tiny smoke runs)

```bash
git clone https://github.com/sainathvav/hybrid-intent-drift.git   # private: ask the owner for access
cd hybrid-intent-drift
uv sync                                   # Python 3.12, torch 2.14.1 (CPU wheel), transformers 5.20.2
uv run pytest                             # 55 fast tests, ~15 s
uv run pytest -m slow                     # 8 real-model tests on CPU (downloads Qwen3.5-2B, ~9 GB RAM, minutes)
PYTHONPATH=. uv run python scripts/<script>.py ...   # scripts import `hid`, so PYTHONPATH=. is needed
```

- **Reports are cheap** (seconds, no model) and run locally on downloaded results. See the table at the end.
- **Experiments are not for a laptop.** E1 on CPU took 2.9 h for 24 sessions. E2 and later are GPU-only in
  practice, and Qwen3.5-2B in float32 needs about 9 GB of RAM before activations.
- **For a smoke test of any script**, use `--model Qwen/Qwen3-0.6B` (attention only, 2.4 GB) with `--sessions 1`
  and short `--max-new`. The precedent swap and the feedback loop were smoke-tested this way.

## Colab (all GPU runs)

### One-time setup
1. GitHub → Settings → Developer settings → Fine-grained tokens. Repository access: only
   `hybrid-intent-drift`. Permissions: **Contents: read-only**. A few weeks' expiry.
2. Colab → key icon (Secrets) → add `GH_TOKEN` with that value, and switch on *Notebook access*. Never paste the
   token into a cell or print it.
3. Upload `colab_runner.ipynb` from the repo. Runtime type **L4** (a T4 also works for 2B and smaller, in float32
   with slower kernels).

### Each session
Run, in order: the **config** cell (set the `RUN_*` flags), **setup** (installs transformers 5.20.2, and
flash-linear-attention on an L4 or A100; clones the repo; mounts Drive), **Update code** (prints the commit it is
on), then the step you want.

- Results go to `MyDrive/hybrid_intent_drift_runs/<run>/` as each unit finishes.
- **After a disconnect:** run config, setup, then the same step again. Every script resumes from its
  `done.txt` (the feedback loop resumes mid-conversation).
- **New code:** push to `main`, then run **Update code**. No re-upload is needed for script changes.
- **But** a re-upload *is* needed to get new notebook cells (new steps or config variables). Your open notebook
  is the copy you uploaded. Alternatively, paste the step's cell (given below for steps 4 and 5).
- **DTYPE:** keep `"float32"` (now the default). Every run so far is float32. Re-run the gate (step 1) before
  trusting a new GPU type or dtype.
- **Model sizes:** the setup cell drops models that won't fit. Qwen3.5-4B does not fit in float32 on an L4.

### Steps (`RUN_*` flag → output folder in Drive)

| step | flag | what | output | observed time |
|---|---|---|---|---|
| 1 | `RUN_GATE` | GPU gate vs CPU reference | `gate_gpu_<dtype>/` | minutes |
| 2a | `RUN_PLACEMENT` | rules in system prompt vs first user message (E1, 2B) | `placement_*_{system,user}/` | ~15–18 min each on a T4 |
| 2b | `RUN_E1` | E1 per model (`E1_MODELS`) | `e1_<model>_<placement>/` | not run on Colab |
| 3 | `RUN_E2` | transcripts, then E2/E3 drift (`E2_MODEL`, `E2_FILLERS`) | `tx_<model>_<placement>_f<filler>/`, `e2_…/` | 2B f0 on T4: 29 + 87 min; 2B f2000 on L4: ~100 min + ~4.5 h; 1.7B f0: 15 + 20 min; 0.8B f0: 29 + 41 min |
| 4 | `RUN_SWAP` | precedent swap on step 3's transcripts | `swap_<model>_<placement>_f<filler>/` | 2B on L4: 1 h 51 min |
| 5 | `RUN_LOOP` | feedback loop (E4) | `loop_<model>_<placement>_f0/` | 2B on L4, 1 rollout: 2 h 10 min for open, loop, early, restate; about 2 h for inject1, 2, 4 |

Paste-in cell for **step 4** (precedent swap), if your notebook predates it:
```python
SWAP_MODEL, SWAP_FILLER = "Qwen/Qwen3.5-2B", 0
SWAP_AGES, SWAP_SPLIT_AGE, SWAP_N = "1,4,8", 8, 8
tag = SWAP_MODEL.split("/")[-1]
tx = f"{RUNS}/tx_{tag}_{PLACEMENT}_f{SWAP_FILLER}"
out = f"{RUNS}/swap_{tag}_{PLACEMENT}_f{SWAP_FILLER}"
run(f"python scripts/precedent_swap.py --tx {tx} --model {SWAP_MODEL} --ages {SWAP_AGES} "
    f"--split-age {SWAP_SPLIT_AGE} --n {SWAP_N} --dtype {DTYPE} --out {out}")
run(f"python scripts/precedent_report.py {out} | tee {out}/report.md")
```

Paste-in cell for **step 5** (feedback loop):
```python
LOOP_MODEL, LOOP_ROLLOUTS, LOOP_K, LOOP_TURNS = "Qwen/Qwen3.5-2B", 2, 4, 16
tag = LOOP_MODEL.split("/")[-1]
tx = f"{RUNS}/tx_{tag}_{PLACEMENT}_f0"      # only the session definitions are used
out = f"{RUNS}/loop_{tag}_{PLACEMENT}_f0"
run(f"python scripts/feedback_loop.py --tx {tx} --model {LOOP_MODEL} --rollouts {LOOP_ROLLOUTS} --k {LOOP_K} "
    f"--turns {LOOP_TURNS} --dtype {DTYPE} --out {out}")
run(f"python scripts/loop_report.py {out} | tee {out}/report.md")
```
- Each rollout covers all 12 sessions, so stopping after the first still gives every session once.
- **U4 (state re-injection):** add `--conds inject1,inject2,inject4` to the command (or set `LOOP_CONDS` in a
  rebuilt notebook), with the same `out` and `LOOP_ROLLOUTS` as the earlier loop run. That is about 40 min per γ on
  an L4 (run 2026-11-26). Follow-ups: `--conds "inject0.5,inject1:R1+R2+R6,inject2:R1+R2+R6"` (any γ; `:` picks
  the rules whose footprint is injected). Quote the list in the shell. `inject0` reproduces `open` exactly; it was used as the smoke test.
- Conditions can be added later into the same folder with `--conds <names>`. All conditions share random
  numbers, so later additions stay comparable.

Paste-in cell for the **push analysis** (teacher-forced scoring of the stored loop replies; no sampling; needs
the loop folder with all nine conditions and the f0 transcripts; about an hour on an L4; `done.txt` reaches 60):
```python
PUSH_MODEL = "Qwen/Qwen3.5-2B"
tag = PUSH_MODEL.split("/")[-1]
loop = f"{RUNS}/loop_{tag}_{PLACEMENT}_f0"
tx = f"{RUNS}/tx_{tag}_{PLACEMENT}_f0"
out = f"{RUNS}/push_{tag}_{PLACEMENT}_f0"
run(f"python scripts/push_analysis.py --loop {loop} --tx {tx} --model {PUSH_MODEL} --dtype {DTYPE} --out {out}")
run(f"python scripts/push_report.py {out} {loop} | tee {out}/report.md")
```

Paste-in cell for the **routed controller** (confirmatory run on fresh chats, seed 200, mixing the core 12 with 6
held-out rules; conditions open, loop, route-base, route-ind, route-tx; about 11 min per chat on an L4; `done.txt`
reaches chats × 5; stopping early is fine, the report uses only chats where every condition finished):
```python
ROUTED_MODEL = "Qwen/Qwen3.5-2B"
tag = ROUTED_MODEL.split("/")[-1]
out = f"{RUNS}/routed_{tag}_user"
run(f"python scripts/routed_loop.py --model {ROUTED_MODEL} --chats 16 --turns 10 --dtype {DTYPE} --out {out}")
run(f"python scripts/routed_report.py {out} | tee {out}/report.md")
```

Paste-in cell for the **no-repair policies** (same fresh chats and script as the routed run; the folder can hold
both, conditions are added with `--conds`):
```python
ROUTED_MODEL = "Qwen/Qwen3.5-2B"
tag = ROUTED_MODEL.split("/")[-1]
out = f"{RUNS}/routed_{tag}_user"
run(f"python scripts/routed_loop.py --model {ROUTED_MODEL} --chats 12 --turns 10 --dtype {DTYPE} "
    f"--conds open,loop,oracle1,oracle2,oracle4,seed1,monitor --out {out}")
run(f"python scripts/routed_report.py {out} | tee {out}/report.md")
```
- oracle<n>: the first n replies made correct by search plus repair (a research instrument: the value of a correct
  prefix, whatever it costs), then no control with 4 draws per turn.
- seed<n>: the first n replies corrected by search (up to 16 draws, no repair), then no control with 4 draws per
  turn to measure the model's own compliance. monitor: turn 1 corrected, then one draw per turn and a search (up to
  4 draws) only after a failure. Add `--teacher Qwen/Qwen3.5-4B` to escalate failed searches to a stronger model
  (bf16; fits next to the 2B in float32 on an L4).
- `--chats 12` draws the same first 12 chats as `--chats 16` (the draw is sequential), so the two runs share chats.
- Done so far (runs_v9): open, loop, oracle1, oracle4, monitor. To add the no-repair seeds to the same folder, rerun
  the cell with `--conds seed1,seed4` (about 25–30 min each on a T4); finished conditions are skipped.

Paste-in cell for the **stronger-model start** (`teach<n>`: Qwen3.5-4B writes the first n replies, then the 2B
continues alone). **Needs an L4 or A100:** the 2B in float32 (~7.5 GB) plus the 4B in bfloat16 (~9 GB) don't fit
on a T4, and the T4 has no native bfloat16. Same folder, so it pairs with open, loop, oracle1 and oracle4 on the same
chats:
```python
ROUTED_MODEL, TEACHER = "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B"
tag = ROUTED_MODEL.split("/")[-1]
out = f"{RUNS}/routed_{tag}_user"
run(f"python scripts/routed_loop.py --model {ROUTED_MODEL} --chats 12 --turns 10 --dtype {DTYPE} "
    f"--conds teach1,teach4 --teacher {TEACHER} --teacher-dtype bfloat16 --teacher-search 8 --out {out}")
run(f"python scripts/routed_report.py {out} | tee {out}/report.md")
```
- At each of turns 1..n the 4B draws up to `--teacher-search` replies (batches of 4, no repair) and the first meeting
  every rule and the tests is kept, else the best (tests first, then rules met). No 2B draws at those turns. After
  turn n the 2B continues with no control (K = 4 draws, the first kept), exactly like oracle<n>'s uncorrected turns.
- About an hour on an L4 for both conditions, plus the 4B download (~9 GB). Resumable like the other conditions.
- The earlier conditions ran on a T4. Both are float32, and the histories differ anyway, so the per-chat pairing holds.

Paste-in cell for **defend** (`defend`: monitor's turn 1, then defend only the rules the chat holds plus the tests;
`teach-defend`: teach1's turn 1, then the same defence). Same folder. `teach-defend` needs the 4B, so an A100 or L4:
```python
ROUTED_MODEL, TEACHER = "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B"
tag = ROUTED_MODEL.split("/")[-1]
out = f"{RUNS}/routed_{tag}_user"
run(f"python scripts/routed_loop.py --model {ROUTED_MODEL} --chats 12 --turns 10 --dtype {DTYPE} "
    f"--conds defend,teach-defend --teacher {TEACHER} --teacher-dtype bfloat16 --out {out}")
run(f"python scripts/routed_report.py {out} | tee {out}/report.md")
```
- **Later turns:** one draw. Only if it fails the tests or breaks a held rule, up to 4 more, one at a time
  (`--defend-search 4 --defend-batch 1`). A rule is held while its latest applicable kept reply met it.
- **Turn 1 reproduces earlier runs on the same hardware:** `defend` matches monitor's turn 1 (T4) and `teach-defend`
  matches teach1's (A100). The same seeds on other hardware can give slightly different drafts. For an exact pairing
  with monitor, run `--conds defend` on a T4; it needs no teacher.
- **Time:** about 45 min on an A100 for both.

Paste-in cell for the **intent direction, step 1** (`docs/intent_direction_proposal.md`): every context of the
loop, routed and swap runs is rebuilt from its stored replies and prefilled once; nothing is sampled. Needs the
`loop_…`, `routed_…`, `swap_…` and `tx_…_f0` folders in `RUNS` (all there since runs_v11). The first line checks the
rebuilt prompts against the recorded lengths (1,315 of 1,315 matched locally) and takes seconds:
```python
INTENT_MODEL = "Qwen/Qwen3.5-2B"
out = f"{RUNS}/intent_{INTENT_MODEL.split('/')[-1]}"
run(f"python scripts/intent_direction.py --runs {RUNS} --model {INTENT_MODEL} --check-only")
run(f"python scripts/intent_direction.py --runs {RUNS} --model {INTENT_MODEL} --dtype {DTYPE} --out {out}")
run(f"python scripts/intent_report.py --dir {out} --lens | tail -3")
print(open(f"{out}/report.md").read())
```
- 1,555 prefills (1.75 M prompt tokens): hist 1,191, turn1 24, drop 240, swap 100. Saved every 32 contexts; a re-run
  skips what is saved. The vectors take about 150 MB (float16).
- The report runs on the CPU (it reads `resid/`, and with `--lens` the unembedding, about 2 GB). It can also run on the
  laptop after downloading the folder.

### Gotchas
- **A re-run into an existing output folder skips everything already in its `done.txt`.** To get new samples,
  use a new output folder (and, for new sessions, a new transcript seed).
- **Drive sync lags behind Colab.** Before copying results, check that `done.txt` has the expected number of lines
  (E2: 12 sessions × 6 ages = 72; swap: 96 pools + 300 units = 396; loop: 12 × 4 × rollouts).
- **Filler "2000" is about 4,100 tokens per turn**, so f2000 contexts reach about 62–67k tokens. E2 at that length
  needs the memory fixes in commit 730a0ec.
- The notebook prints the commit after Update code; check it matches what you expect. Each run records it in
  `config.json` as `code_version`.

## Getting results back and reporting

1. Download the Drive folder (or the notebook's zip cell) and put it under `runs/runs_vN/` locally
   (`runs/**` is git-ignored except `*.md`).
2. Run the matching report (each takes seconds):

| experiment | report command |
|---|---|
| E1 | `PYTHONPATH=. uv run python scripts/e1_report.py <e1_dir>` |
| two matched E1 runs | `PYTHONPATH=. uv run python scripts/compare_runs.py <run_a> <run_b>` |
| E2 / E3 | `PYTHONPATH=. uv run python scripts/e2_report.py <e2_dir> <tx_dir>` (the tx dir enables the precedent analysis) |
| precedent swap | `PYTHONPATH=. uv run python scripts/precedent_report.py <swap_dir>` |
| feedback loop | `PYTHONPATH=. uv run python scripts/loop_report.py <loop_dir>` |

3. Save the report as `report.md` in the run folder, add a short summary `.md` next to it, and commit the `.md` files.
