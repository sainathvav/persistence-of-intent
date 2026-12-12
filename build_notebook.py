"""Build colab_runner.ipynb: the Colab notebook for the GPU runs. It clones this repository
(github.com/sainathvav/hybrid-intent-drift, private) with a read-only token from Colab's Secrets, so code
changes reach Colab by `git push` here and the notebook's "Update code" cell (git pull): no re-uploads.

Steps (each can be switched off in the config cell):
  1. gate on GPU (bf16 + fast kernels) vs the CPU reference in data/: must agree to 0.03;
  2a. placement comparison; 2b. E1 for the chosen models;
  3. transcripts + E2/E3 drift runs (optional filler for long horizons);
  4. precedent swap on step 3's transcripts (the causal test of lock-in);
  5. feedback loop (E4): verify-and-retry vs restating the rules, on fresh conversations;
  results go to Google Drive (resumable) and can be zipped and downloaded.

    uv run python build_notebook.py          # -> colab_runner.ipynb
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
REPO = "sainathvav/hybrid-intent-drift"


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


INTRO = f"""# Where intent lives and why it fades in hybrid agents: GPU runs

Runs the experiments of `docs/hybrid_intent_drift_proposal.md`. The code comes from the private repository
**`{REPO}`**: the setup cell clones it, the **Update code** cell pulls new commits. Never re-upload this
notebook to get new code.

**One-time setup: a read-only GitHub token in Colab Secrets**
1. GitHub → *Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token*.
   Repository access: *Only select repositories* → `{REPO.split('/')[1]}`. Permissions: *Contents: Read-only*.
   Expiration: a few weeks.
2. In Colab, click the **key icon** (Secrets) in the left sidebar → *Add new secret*. Name `GH_TOKEN`, value the
   token, and switch on *Notebook access*.

**How to run**
1. *Runtime → Change runtime type →* **L4 GPU** preferred. A **T4** works for the 2B runs: the setup cell
   switches to float32 and skips models that do not fit.
2. Set the config cell, run it and the setup cell, then the steps you need.
3. Results go to Google Drive (`MyDrive/hybrid_intent_drift_runs`) as each session finishes; every step resumes
   where it stopped. After a disconnect: run config and setup again, then the interrupted step.
4. **New code:** run the **Update code** cell. Each run records the code version (git commit) in its `config.json`.

The **gate** (step 1) must pass on a new GPU type or dtype before anything else is trusted.

*Model-written code is executed on this VM (that is what the checkers do); a throwaway Colab runtime is the
right place for that.*
"""

CONFIG = """# ---------------- config ----------------
SMOKE = False
USE_DRIVE = True            # write results to Google Drive so a disconnect loses nothing
INSTALL_CAUSAL_CONV1D = False  # optional speed-up; usually a long source build
PLACEMENT = "user"          # where the rules go: "user" (first user message; chosen 2026-11-24) or "system"
DTYPE = "float32"           # all runs so far are float32; the L4 bf16 gate failed narrowly (lines removal 0.63 vs 0.67)
BRANCH = "main"

RUN_GATE = False
RUN_PLACEMENT = False       # step 2a (done 2026-11-24 on a T4)
PLACEMENT_MODEL, PLACEMENT_N = "Qwen/Qwen3.5-2B", 6
RUN_E1 = False              # step 2b: where intent lives, per model
E1_MODELS = ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B", "Qwen/Qwen3-1.7B"]
E1_SESSIONS, E1_N, E1_BEHAVIOUR = 24, 8, True

RUN_E2 = False              # step 3: drift with session age
E2_MODEL = "Qwen/Qwen3.5-2B"
E2_SESSIONS, E2_TURNS, E2_AGES, E2_N = 12, 16, "0,1,2,4,8,16", 6
E2_FILLERS = [2000]         # nominal filler size: "2000" is ~4,100 actual tokens per turn (contexts reach ~62k by turn 16)
E2_REQS = "R1,R2,R3,R6,R9,R9p,R10,R13,R13p,R15,R17,R18"   # the core 12

RUN_SWAP = False            # step 4: precedent swap (causal test of lock-in) on E2's transcripts
SWAP_MODEL, SWAP_FILLER = "Qwen/Qwen3.5-2B", 0   # uses the transcripts tx_<model>_<placement>_f<filler>
SWAP_AGES, SWAP_SPLIT_AGE, SWAP_N = "1,4,8", 8, 8   # SWAP_SPLIT_AGE: reply-1-only vs last-reply-only swaps (0: off)

RUN_LOOP = False            # step 5: feedback loop (E4): open vs verify-and-retry vs early-only vs restating the rules
LOOP_MODEL, LOOP_ROLLOUTS, LOOP_K, LOOP_TURNS = "Qwen/Qwen3.5-2B", 2, 4, 16   # each rollout covers all sessions
LOOP_CONDS = "open,loop,early,restate"   # U4 state re-injection: "inject1,inject2,inject4" (same folder, shared seeds)

if SMOKE:
    PLACEMENT_MODEL, PLACEMENT_N = "Qwen/Qwen3.5-0.8B", 2
    E1_MODELS, E1_SESSIONS, E1_N = ["Qwen/Qwen3.5-0.8B"], 1, 2
    E2_SESSIONS, E2_TURNS, E2_AGES, E2_N, E2_FILLERS = 1, 2, "0,2", 2, [0]
    SWAP_AGES, SWAP_SPLIT_AGE, SWAP_N = "1", 2, 2   # needs the smoke E2 transcripts (step 3 with SMOKE)
    LOOP_ROLLOUTS, LOOP_K, LOOP_TURNS = 1, 2, 2
print("SMOKE" if SMOKE else "FULL", "run")
"""

SETUP = f"""import os, subprocess, sys
import torch
if not torch.cuda.is_available():
    raise SystemExit("No GPU attached: Runtime -> Change runtime type -> a GPU")
GPU, CAP = torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)
MEM_GB = torch.cuda.get_device_properties(0).total_memory / 2**30
print(f"{{GPU}}, compute capability {{CAP[0]}}.{{CAP[1]}}, {{MEM_GB:.0f}} GB")
!pip -q install "transformers==5.20.2"
if CAP[0] >= 8:   # L4 (8.9), A100 (8.0), H100 (9.0): bf16 and the fast DeltaNet kernels
    !pip -q install flash-linear-attention
    if INSTALL_CAUSAL_CONV1D:   # optional; often a 20+ minute source build
        !pip -q install causal-conv1d --no-build-isolation
else:             # T4 (7.5): no native bf16; use float32 with the reference kernels (slower, still correct)
    DTYPE = "float32"
    !pip -q uninstall -y flash-linear-attention fla-core causal-conv1d 2>/dev/null
    print("Older GPU: DTYPE = float32, reference kernels (slower).")
need = {{"0.8B": 0.8, "1.7B": 1.7, "2B": 2.0, "4B": 4.2}}   # drop models that will not fit
bytes_per = 2 if DTYPE == "bfloat16" else 4
fits = lambda m: next((v for k, v in need.items() if m.endswith(k)), 2.0) * bytes_per * 1.6 < MEM_GB
for m in [m for m in E1_MODELS if not fits(m)]:
    print("skipping (does not fit on this GPU):", m)
E1_MODELS = [m for m in E1_MODELS if fits(m)]
print("DTYPE =", DTYPE, "| E1 models:", E1_MODELS)

# ---- code: clone / update the private repository with the read-only token from Colab Secrets
CODE, REPO = "/content/hid", "{REPO}"
try:
    from google.colab import userdata
    TOKEN = userdata.get("GH_TOKEN")
except Exception as e:
    raise SystemExit(f"Add the GH_TOKEN secret (key icon, left sidebar) and enable notebook access ({{type(e).__name__}})")

def _git(*args):
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.replace(TOKEN, "***"))   # never print the token
    return r.stdout.strip()

def update_code():
    if not os.path.isdir(f"{{CODE}}/.git"):
        _git("clone", "-q", "--branch", BRANCH, f"https://{{TOKEN}}@github.com/{{REPO}}.git", CODE)
    else:
        _git("-C", CODE, "fetch", "-q", "origin", BRANCH)
        _git("-C", CODE, "reset", "-q", "--hard", f"origin/{{BRANCH}}")
    print("code version:", _git("-C", CODE, "log", "-1", "--format=%h  %cd  %s", "--date=format:%Y-%m-%d %H:%M"))

update_code()
os.chdir(CODE)
os.environ["PYTHONPATH"] = CODE

# ---- results: straight to Drive (absolute paths; the repo's own runs/ folder is left alone)
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    RUNS = "/content/drive/MyDrive/hybrid_intent_drift_runs" + ("_smoke" if SMOKE else "")
else:
    RUNS = "/content/runs"
os.makedirs(RUNS, exist_ok=True)
print("results go to", RUNS)

def run(cmd):
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if "falling back" not in line and "Loading weights" not in line:
            print(line, end="")
    if p.wait() != 0:
        raise RuntimeError(f"failed: {{cmd}}")
"""

UPDATE = """update_code()   # pulls the latest commit; later steps use it (each run records its code version)
"""

GATE = """if RUN_GATE:
    import json, statistics as st
    run(f"python scripts/gate_pilot.py --dtype {DTYPE} --out {RUNS}/gate_gpu_{DTYPE}")
    ref = json.load(open("data/gate_cpu_reference.json"))
    rows = [json.loads(l) for l in open(f"{RUNS}/gate_gpu_{DTYPE}/gate.jsonl")]
    ok = True
    for r, v in ref.items():
        rec = st.median(x["recovery_kl"] for x in rows if x["req"] == r)
        rem = st.median(x["removal_kl"] for x in rows if x["req"] == r)
        good = abs(rec - v["recovery"]) <= 0.03 and abs(rem - v["removal"]) <= 0.03
        ok &= good
        print(f"{r:7s} recovery {rec:.2f} (cpu {v['recovery']:.2f})  removal {rem:.2f} (cpu {v['removal']:.2f})  "
              f"{'ok' if good else 'MISMATCH'}")
    print("GPU GATE", "PASSED" if ok else "FAILED: do not trust later steps; try DTYPE = 'float32'")
"""

PLACE = """if RUN_PLACEMENT:
    tag = PLACEMENT_MODEL.split("/")[-1]
    for pl in ("system", "user"):
        run(f"python scripts/e1_where.py --model {PLACEMENT_MODEL} --sessions {E1_SESSIONS} --n {PLACEMENT_N} "
            f"--seed 0 --placement {pl} --dtype {DTYPE} --out {RUNS}/placement_{tag}_{pl}")
    run(f"python scripts/compare_runs.py {RUNS}/placement_{tag}_system {RUNS}/placement_{tag}_user "
        f"| tee {RUNS}/placement_{tag}_compare.md")
"""

E1 = """if RUN_E1:
    for m in E1_MODELS:
        tag = m.split("/")[-1]
        beh = "--behaviour" if E1_BEHAVIOUR else ""
        out = f"{RUNS}/e1_{tag}_{PLACEMENT}"
        # same session definitions for every model (seed 0), with the chosen placement
        run(f"python scripts/e1_where.py --model {m} --sessions {E1_SESSIONS} --n {E1_N} {beh} --seed 0 "
            f"--placement {PLACEMENT} --dtype {DTYPE} --out {out}")
        run(f"python scripts/e1_report.py {out} | tee {out}/report.md")
"""

E2 = """if RUN_E2:
    tag = E2_MODEL.split("/")[-1]
    for fill in E2_FILLERS:
        tx = f"{RUNS}/tx_{tag}_{PLACEMENT}_f{fill}"
        run(f"python scripts/build_transcripts.py --model {E2_MODEL} --sessions {E2_SESSIONS} --turns {E2_TURNS} "
            f"--filler {fill} --reqs {E2_REQS} --placement {PLACEMENT} --dtype {DTYPE} --out {tx}")
        run(f"python scripts/e2_drift.py --tx {tx} --model {E2_MODEL} --ages {E2_AGES} --n {E2_N} "
            f"--dtype {DTYPE} --out {RUNS}/e2_{tag}_{PLACEMENT}_f{fill}")
"""

SWAP = """if RUN_SWAP:
    tag = SWAP_MODEL.split("/")[-1]
    tx = f"{RUNS}/tx_{tag}_{PLACEMENT}_f{SWAP_FILLER}"
    out = f"{RUNS}/swap_{tag}_{PLACEMENT}_f{SWAP_FILLER}"
    run(f"python scripts/precedent_swap.py --tx {tx} --model {SWAP_MODEL} --ages {SWAP_AGES} "
        f"--split-age {SWAP_SPLIT_AGE} --n {SWAP_N} --dtype {DTYPE} --out {out}")
    run(f"python scripts/precedent_report.py {out} | tee {out}/report.md")
"""

LOOP = """if RUN_LOOP:
    tag = LOOP_MODEL.split("/")[-1]
    tx = f"{RUNS}/tx_{tag}_{PLACEMENT}_f0"     # only its session definitions are used
    out = f"{RUNS}/loop_{tag}_{PLACEMENT}_f0"
    run(f"python scripts/feedback_loop.py --tx {tx} --model {LOOP_MODEL} --conds {LOOP_CONDS} "
        f"--rollouts {LOOP_ROLLOUTS} --k {LOOP_K} --turns {LOOP_TURNS} --dtype {DTYPE} --out {out}")
    run(f"python scripts/loop_report.py {out} | tee {out}/report.md")
"""

DOWNLOAD = """# optional: everything is already in Drive; this zips it for a one-file download
run(f"cd {os.path.dirname(RUNS)} && zip -qr /content/runs.zip {os.path.basename(RUNS)}")
from google.colab import files
files.download("/content/runs.zip")
"""


def main() -> None:
    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4"},
                     "kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": [
            md(INTRO),
            code(CONFIG),
            md("## Setup (install, clone the code, mount Drive)"), code(SETUP),
            md("## Update code\n\nPulls the latest commit of the repository. No re-upload, no restart: every "
               "step runs the scripts as fresh processes."), code(UPDATE),
            md("## Step 1: GPU gate"), code(GATE),
            md("## Step 2a: placement comparison (system prompt vs first user message)"), code(PLACE),
            md("## Step 2b: E1, where intent lives (per model, chosen placement)"), code(E1),
            md("## Step 3: transcripts and E2/E3 drift"), code(E2),
            md("## Step 4: precedent swap\n\nThe causal test of lock-in: earlier replies are swapped for ones that "
               "meet or miss a rule, with the rule's bullet present or dropped (2×2), and the next reply is sampled. "
               "Needs step 3's transcripts for `SWAP_MODEL` and `SWAP_FILLER`."), code(SWAP),
            md("## Step 5: feedback loop (E4)\n\nFresh conversations under four conditions: no control, verify-and-"
               "retry at every turn, verify-and-retry at the first turn only, and the rules restated in every message. "
               "Uses step 3's session definitions for `LOOP_MODEL`."), code(LOOP),
            md("## Download results (optional)"), code(DOWNLOAD),
        ],
    }
    out = HERE / "colab_runner.ipynb"
    out.write_text(json.dumps(nb, indent=1))
    print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
