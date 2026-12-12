# 4. Code guide

## Library (`hid/`)

| module | key contents |
|---|---|
| `__init__.py` | `CODE_VERSION`: git short hash (`-dirty` if tracked files differ), stored in every run's `config.json` |
| `problems.py` | 32 single-input coding problems: entry point, parameter, description, base tests, empty input, mutability flags. The first 8 are the pilot's. |
| `checks.py` | `extract` (code block), `comments_of`, `docstring`, `run_code` (a `prlimit` subprocess running base tests, the empty-input call and mutation detection: **not a security sandbox**), `analyze` → `Reply`, `base_pass` |
| `requirements.py` | `BANK` of 24 `Req` (id, text, six axes, checker, predicted carrier), `BY_ID`, `CONFLICTS`, `PAIRS`, `CORE12`, `Ctx(turn, tag)`, `evaluate(reply, problem, ctx, ids)` → {id: True/False/None} |
| `sessions.py` | `Session` (id, reqs, problems, tag, filler_tokens, replies, placement), `messages(turn, drop=rule)`, `rules()`, `bullet(rule)`, `filler()`, `draw_sessions()`, `load`/`save` |
| `model.py` | `load` → `LM` (tokenizer, model, eos, linear/attention layer indices); `prompt` (chat template, thinking off, token offsets, `span`); `sample` (batched, or from a given cache; draws the first token from `first_lp`); `prefill` (chunked, returns cache and first-token log-probs); cache helpers (`expand_batch`, `gdn_states`, `set_gdn`, `with_gdn`, `gdn_swapped`, `checkpoint` / `rewind` / `scratch`); `score` (in place, rewinds); `attention_mass`; `kl_rows`; `GateRecorder` (records α, β, k per GDN layer) |
| `measure.py` | `Caches` with views F, A, G, K; `four_caches`; `shapley`; `effects` (per-string bits, KL effects, shares, recovery and removal) |
| `transport.py` | `transport` (D1 with per-step renormalization; returns direction, log-norm, decay and erase sums per head); `halflife` |
| `swap.py` | precedent swap: `pick` (choose a replacement reply), `history` (build an H+ / H− transcript) |
| `control.py` | feedback loop: `compliant`, `first_compliant`, `choose` (verify-and-retry selection) |
| `intent.py` | intent direction (`docs/intent_direction_proposal.md`): `Context` (a prompt of an earlier run rebuilt from its stored replies, with each rule's own k/4, previous label and track record), `history_contexts` (loop + routed runs, deduplicated by history; restate/inject excluded), `drop_contexts` (rule line removed), `swap_contexts` (precedent swap, age 1), `messages`, `groups` (same chat, turn and rules; a ≥ 3/4 and a ≤ 1/4 history) with `Pair` flags (same last label, rule-specific, open-vs-early, own), `pair_acc` |

## Scripts (`scripts/`)

| script | experiment | inputs → outputs |
|---|---|---|
| `gate_pilot.py` | E0 | `data/pilot_samples.jsonl` → `gate.jsonl` |
| `e1_where.py` | E1 | draws sessions → `sessions`, `samples`, `effects`, `behaviour` (.jsonl) |
| `e1_report.py`, `compare_runs.py` | E1 reports | |
| `explain_share.py` | worked example of the fading-memory share (for slides and questions) | an E1 folder (default: the user-placement run in `runs/runs_v9/`) → for each rule: the three KL sums of one reply, the effects v_F, v_G, v_K, the Shapley split, each session's Σφ_G / Σv_F and the median (French 0.88, `# end` 0.03); then every rule. `--replies` lists every reply; `--live` recomputes the worked reply on the model |
| `explain_drift.py` | worked example of the rule text's own effect by age (E2) | an E2 folder + its transcripts (default: no-filler 2B in `runs/runs_v9/`) → the first message with the rule's line marked (deleted in A, same earlier replies), then per age: the previous transcript reply's label, probe replies met, KL(F‖A) of each reply, the mean, ÷ age 0, per token, fading share (default: French in t002, held by precedent, and t011, locked out); pooled curve (pass 0.48 → 0.44, effect ÷ age 0 0.17 → 0.01) and per rule. `--live` rescores one reply at the first and last age and lists the tokens the rule's text moves most |
| `build_transcripts.py` | E2 prep | draws sessions (seed 100) → `sessions.jsonl` (with replies), `turns.jsonl` |
| `e2_drift.py` | E2 / E3 | transcripts → `samples`, `effects`, `gdn`, `attn` (.jsonl) |
| `e2_report.py` | E2 report | §A behaviour and lock-in, §B precedent, §C the rule's own effect and GDN share, §D decay / erase / refresh (resolved heads, then all heads), §E attention mass |
| `precedent_swap.py`, `precedent_report.py` | causal test | transcripts → `candidates`, `histories`, `probes`, `skipped` (.jsonl) |
| `feedback_loop.py`, `loop_report.py` | E4 | session definitions → `turns.jsonl` |
| `push_analysis.py`, `push_report.py` | U4 mechanism | loop folder + transcripts → `push.jsonl` (code lengths of stored replies under F, A:r, all@γ, own:r@γ, rand@γ; residual-stream cosines; DeltaNet trace alignment) |
| `plot_persistence.py`, `plot_push.py`, `per_rule_table.py` | figures 1–6, 7–10; per-rule tables | run folders → `figures/`, markdown (run the plot scripts with `uv run --with matplotlib`) |
| `plot_prefix.py`, `plot_slides.py`, `slide_strips.py` | figures 11–13 (corrected start: persistence vs. the chain, compliance vs. cost, carry-over per rule); slide-sized figures 1, 4, 8; the per-turn ✓/✗ strips of the deck's example chats | routed folder → `figures/`; runs_v7 + push folders → `figures/slides/`; routed + loop folders → `slides/strips.tex` |
| `build_dashboard.py` (+ `dashboard_template.html`) | dashboard | loop folder + transcripts → `runs/runs_v8/dashboard.html`, or a routed folder passed twice → `runs/runs_v9/dashboard.html` (local, self-contained): every strategy's kept reply per chat and turn, why each rule fails (highlighted lines) and what kind of test failure (wrong answers, cut off, syntax, missing function, crash, with failing inputs), how the reply was produced (corrected / redrawn turns), offline repair, per-chat averages, a summary table with draws and policy TFLOPs per turn |
| `routed_loop.py`, `routed_report.py` | routed controller and no-repair policies (confirmatory) | fresh chats (core 12 + held-out rules) → `turns.jsonl` with every attempt, its source (sample / top-up / repair / teacher), the routing, and per-turn cost: analytic FLOPs (executed and policy-only; base and teacher), prompt / generated / sensor tokens, model-call and CPU seconds, wall time; paired per-chat report with sign tests and a cost table |
| `intent_groups.py` | intent direction, step 0 (no model) | loop + routed folders → counts of the natural experiment (groups, same-label pairs, conditions on each side) |
| `intent_direction.py` | intent direction, step 1 (prefill only, no sampling) | loop + routed + swap + tx folders → `contexts.jsonl` (outcome labels, first-token top 10) + `resid/shard_*.pt` (residual stream after every layer at the last prompt token). `--check-only` checks every rebuilt prompt's length against the run's record with the tokenizer alone |
| `intent_report.py` | intent direction, step 1 analysis (CPU) | that folder → `report.md`, `results.json`, `directions.pt`: per-rule directions (joint ridge within chat and turn = main; difference of means; with / without the previous label), nested leave-one-chat-out layer choice, paired accuracy on held-out chats with baselines and permutation nulls, same-label pairs (memory vs decision), alignment with the rule line, logit lens (`--lens`), transfer to repaired / 4B histories, the swap and turn 1 |
| `test_failures.py` | why replies fail their base tests | a loop or routed folder → `test_failures.md`: re-runs kept replies and no-control draws in the `hid/checks.py` sandbox, recording each case's output or exception; failure kinds per strategy, per task, rule-vs-tests within a turn, copied habits (stubs, the tag as code), cut-offs |
| `topup_diagnosis.py` | why the top-up underdelivers | the E4 loop folder (+ a routed folder) → markdown tables: tests by turn and after a pass/fail, extra failures per chat, stubs and sunk chats, French after a French vs English reply; output in `runs/runs_v7/topup_diagnosis.md` |
| `../build_notebook.py` | Colab | writes `colab_runner.ipynb`; edit this, not the notebook |

## Data formats (one JSON object per line)

- **E2 `samples.jsonl`:** session, age, j, ids, finished, reply, labels {rule: bool/None}, base_pass. `done.txt`
  keys look like `t003@8`.
- **E2 `effects.jsonl`:** session, age, ctx_tokens, req, j, label, n_tokens, ell {F, A, G, K}, v {F, G, K},
  phi_G, phi_K, v_kl {F, G, K}, phi_G_kl, phi_K_kl, recovery_kl, removal_kl and their top10 versions.
- **E2 `gdn.jsonl`:** session, age, req, layers = [{layer, T, n0, decay, erase, true_ratio, cos, halflife, rel0,
  relT, logn, pred_relT, resolved}], one value per head. Drop unresolved heads, or use the all-heads table.
- **E2 `attn.jsonl`:** session, age, req, j, mass_mean, mass_by_layer, prompt_mass_mean.
- **Swap `probes.jsonl`:** session, req, age, mode (all / first / last), rule (1/0), hist (+/−), cell
  (e.g. `R1H+`), j, ids, reply, labels, label, base_pass, ell {cell: bits}. `histories.jsonl` records which
  replies were swapped and how well they match. `done.txt` keys look like `pool|t003|5` and
  `probe|t003|R2|4|all`.
- **Loop `turns.jsonl`:** session, cond, rollout, turn, controlled, ctx_tokens, kept, first_compliant,
  draws = [{reply, n_tokens, finished, labels, base_pass, compliant}]. `done.txt` keys look like
  `t003|loop|0`.

## Conventions that must not change

- **Patch point:** caches cover the whole prompt; G and K swap states at its end. The first reply token is never
  scored in patched comparisons, and patched-cache sampling draws it from the run that owns the KV cache
  (`first_lp`). The swap and loop scripts don't patch, so they score the first token too.
- **`sessions.filler()` must stay byte-identical:** E2 regenerates the filler text from it to rebuild the f2000
  contexts.
- **`SYSTEM_TAIL`** ("Apply all of these rules to every reply.") closes the rules block. The chat template strips
  trailing whitespace, and the tail also marks the end of the rules block for the GDN footprint.
- **The first user message always starts with `Project tag: <TAG>.`**, so the tag rule (R18) works in both
  placements.
- **Effects are bits** (`l(y|A) − l(y|c)`); KL is a diagnostic.
- **Checkers return None when a rule does not apply** (no comments, no `if`, …). Rates are always computed over
  applicable replies.
- **GDN analyses must drop heads below float32 resolution** (`resolved` flag), or use the all-heads norm table.

## Tests (`tests/`)

- **Fast (106, ~18 s):**
  - `test_checkers` (all 24 rules: pass, fail, not applicable);
  - `test_transport` (D1 and D2 exact; erase for orthogonal vs aligned keys; a 20k-step horizon);
  - `test_sessions` (conflict-free balanced draws; clean token-level deletion in both placements);
  - `test_swap`; `test_control`; `test_repair`;
  - `test_intent` (contexts rebuilt from run rows, deduplication, own vs repaired histories, groups and pair flags,
    paired accuracy, the rule-dropped prompt).
- **Slow (8, real 2B model on CPU):**
  - cache sampling matches plain decoding;
  - the identity patch is exact;
  - the Shapley sum is exact;
  - gate-recorder shapes;
  - attention mass;
  - chunked prefill equals a single pass;
  - in-place scoring rewinds, and the views equal the copies;
  - sequential sampling equals batched.

## Adding things

- **Conditions `inject<γ>` (U4)** are implemented in `scripts/feedback_loop.py` (`rules_footprint`, `inject`):
  - ΔS₀ = recurrent states at the end of the first message's rules block, with the session's rules minus with
    `reqs=[]`;
  - S ← S + γ·ΔS₀ after each turn's prefill;
  - the first reply token comes from the unpatched prefill;
  - rows record `gamma` and `injected_share`.

  `inject<γ>:<R+R..>` (e.g. `inject1:R1+R2+R6`) injects only the named rules' footprint: states with all the
  session's rules minus with those dropped. Sessions holding none of them get no edit (rows equal open's); rows
  record `inject_rules`.

  The all-rules footprint is large: about 40% of the state in the median head at age 0 (0.8B measurement), so
  γ = 1 already restores its original size.
- **A new condition for the feedback loop:** add it to `CONDS` in `scripts/feedback_loop.py`, and branch on `cond`
  where the prompt is built or the reply chosen. Keep the per-turn seed `seed_of(seed, session, rollout, turn)`
  shared across conditions. For U4 (state re-injection), add γ·ΔS₀ to the recurrent states after `prefill` with
  `set_gdn` and sample with `first_lp` from the unpatched prefill. For U2 (CFG), write a manual decoding loop over
  two caches (with and without the rules). See `06_next_steps.md`.
- **A new notebook step:** add a config block and a cell string in `build_notebook.py`, add it to the `cells`
  list, run `uv run python build_notebook.py`, and commit both files.
- **Commits** use the repo's noreply identity, and run outputs stay out of git. Only `*.md` under `runs/` is
  versioned.
