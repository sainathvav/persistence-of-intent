"""E0 gate: reproduce the pilot's Table 1 (proposal §4) with this harness.

Uses the pilot's own prompts (requirements inside the user message) and replies
(../intent-steering/runs/demo1/samples.jsonl, the first sample per problem), and reports the median
GDN-patch recovery / removal of the KL effect per requirement. Pass: every median within 0.05 of the pilot.

Differences from the pilot, both deliberate: the patch is applied before the last prompt token rather than
after it, and the reply's first token is included.

    uv run python scripts/gate_pilot.py --threads 16 --out runs/gate
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import time
from pathlib import Path

from hid.measure import effects, four_caches
from hid.model import load, prompt

PILOT = Path(__file__).resolve().parents[2] / "intent-steering" / "runs" / "demo1"
PILOT_TABLE = {"lines": (0.87, 0.67), "noloop": (0.69, 0.42), "annot": (0.45, 0.19), "doc": (0.20, 0.08),
               "raise": (0.15, 0.02)}
REQS = {  # verbatim from intent-steering/demo/tasks.py
    "annot": "Add type annotations to every parameter and to the return value.",
    "noloop": "Do not use `for` or `while` loops; use comprehensions, recursion, or built-in functions instead.",
    "lines": "Keep every line at most 60 characters long.",
    "doc": 'Start the function body with a docstring whose first word is "Return".',
    "raise": 'If the input is empty, raise `ValueError("empty input")`.',
}
PARAMS = {"second_largest": "(nums)", "count_vowels": "(s)", "running_mean": "(xs)", "flatten": "(nested)",
          "most_common_char": "(s)", "pairwise_diffs": "(xs)", "word_lengths": "(sentence)",
          "max_subarray_sum": "(nums)"}


def user_prompt(entry: str, desc: str, order: list[str], drop: str | None = None) -> str:
    bullets = "".join(f"- {REQS[r]}\n" for r in order if r != drop)
    return (f"Write a Python function `{entry}{PARAMS[entry]}` that {desc}\n\n"
            f"Requirements:\n{bullets}\n"
            "Reply with a single Python code block that contains only the function. "
            "Do not include tests or explanations.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", default="runs/gate")
    ap.add_argument("--pilot-samples", default=str(Path(__file__).resolve().parents[1] / "data" / "pilot_samples.jsonl"),
                    help="first pilot reply per problem (copied from ../intent-steering/runs/demo1)")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from hid.problems import BY_ENTRY
    lm = load(threads=args.threads, dtype=args.dtype, device=args.device)
    first = {}
    for line in open(args.pilot_samples):
        s = json.loads(line)
        first.setdefault(s["problem"], s)
    rows = []
    t0 = time.time()
    for entry, s in first.items():
        desc = BY_ENTRY[entry].desc
        pF = prompt(lm, [{"role": "user", "content": user_prompt(entry, desc, s["order"])}])
        for r in s["order"]:
            pA = prompt(lm, [{"role": "user", "content": user_prompt(entry, desc, s["order"], drop=r)}])
            e = effects(lm, four_caches(lm, pF, pA), s["reply_ids"])
            row = {"problem": entry, "req": r, **{k: e[k] for k in
                   ("n_tokens", "ell", "v", "phi_G", "phi_K", "v_kl", "phi_G_kl", "recovery_kl", "removal_kl",
                    "recovery_kl_top10", "removal_kl_top10")}}
            rows.append(row)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                              if k not in ("ell", "v", "v_kl")}), f"{time.time() - t0:.0f}s", flush=True)
    with open(out / "gate.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print("\nreq     recovery (pilot)   removal (pilot)   phi_G/I_w per-string   pass")
    ok_all = True
    for r, (prec, prem) in PILOT_TABLE.items():
        xs = [x for x in rows if x["req"] == r]
        rec = st.median(x["recovery_kl"] for x in xs)
        rem = st.median(x["removal_kl"] for x in xs)
        share = st.median(x["phi_G"] / x["v"]["F"] for x in xs if abs(x["v"]["F"]) > 1e-6)
        ok = abs(rec - prec) <= 0.05 and abs(rem - prem) <= 0.05
        ok_all &= ok
        print(f"{r:7s} {rec:5.2f} ({prec:.2f})       {rem:5.2f} ({prem:.2f})       {share:5.2f}"
              f"                 {'ok' if ok else 'FAIL'}")
    print("GATE", "PASSED" if ok_all else "FAILED")


if __name__ == "__main__":
    main()
