"""Summarize a precedent-swap run (scripts/precedent_swap.py).

    uv run python scripts/precedent_report.py runs/swap_Qwen3.5-2B_user_f0

Unit of analysis: a (session, rule) pair at one age and mode. Pass rates are per pair over its n probe
replies (replies where the rule does not apply are left out), then averaged over pairs. 95% intervals
come from a bootstrap over sessions (all pairs of a resampled session move together).
"""

from __future__ import annotations

import json
import math
import random
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

from hid.requirements import BY_ID

CELLS = ["R1H+", "R1H-", "R0H+", "R0H-"]
CONTRASTS = [  # name, plus cell, minus cell
    ("history effect, rule present", "R1H+", "R1H-"),
    ("history effect, rule dropped", "R0H+", "R0H-"),
    ("rule effect, history H+", "R1H+", "R0H+"),
    ("rule effect, history H-", "R1H-", "R0H-"),
]


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path)] if path.exists() else []


def fmt(x, d=2, sign=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def boot(vals: list[tuple[str, float]], reps: int = 2000, seed: int = 0):
    """Mean over pairs and a 95% bootstrap interval over sessions."""
    if not vals:
        return None, None, None
    by = defaultdict(list)
    for s, v in vals:
        by[s].append(v)
    sess = sorted(by)
    rng = random.Random(seed)
    means = []
    for _ in range(reps):
        xs = [v for s in (rng.choice(sess) for _ in sess) for v in by[s]]
        means.append(st.mean(xs))
    means.sort()
    return st.mean(v for _, v in vals), means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def ci(vals) -> str:
    m, lo, hi = boot(vals)
    return "–" if m is None else f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def main(run: Path) -> None:
    probes, hists, skipped = (rows(run / f) for f in ("probes.jsonl", "histories.jsonl", "skipped.jsonl"))
    cfg = json.load(open(run / "config.json")) if (run / "config.json").exists() else {}
    print(f"# Precedent swap: {run}\n")
    print(f"Code {cfg.get('code_version', '?')}, model {cfg.get('model', '?')}, transcripts {cfg.get('tx', '?')}, "
          f"{cfg.get('n', '?')} probe replies per cell, temperature {cfg.get('temperature', '?')}.\n")

    # per (session, req, age, mode, cell): pass rate
    labs = defaultdict(list)
    for p in probes:
        if p["label"] is not None:
            labs[(p["session"], p["req"], p["age"], p["mode"], p["cell"])].append(p["label"])
    rate = {k: sum(v) / len(v) for k, v in labs.items()}
    units = sorted({(p["session"], p["req"], p["age"], p["mode"]) for p in probes})
    ages = sorted({u[2] for u in units if u[3] == "all"})
    reqs = [r for r in BY_ID if any(u[1] == r for u in units)]  # bank order

    # ------------------------------------------------------------ 0. coverage
    print("## 0. Coverage\n")
    run_n = Counter((u[2], u[3]) for u in units)
    sk = Counter((s["age"], s["mode"]) for s in skipped)  # one entry per skipped unit
    print("| age | mode | (session, rule) pairs run | skipped |")
    print("|---|---|---|---|")
    for key in sorted(set(run_n) | set(sk), key=lambda x: (x[1] != "all", x[0], x[1])):
        print(f"| {key[0]} | {key[1]} | {run_n.get(key, 0)} | {sk.get(key, 0)} |")
    if skipped:
        why = Counter((s["req"], "no candidate" if s["reason"].startswith("no candidate") else "not applicable")
                      for s in skipped)
        print("\nSkipped units by rule: " + ", ".join(f"{r} {w} ×{n}" for (r, w), n in sorted(why.items())) + ".")

    # ------------------------------------------------------------ 1. manipulation check
    print("\n## 1. Manipulation check (mode all)\n")
    print("Per history: turns where the rule applied to the transcript reply (and so were set), how many of those "
          "kept the transcript's own reply, how well the replacements match the original on the session's other "
          "rules and on functional correctness, and where replacements came from.\n")
    print("| age | history | applicable turns (mean) | kept original | other rules match | base tests match | "
          "sources of replacements |")
    print("|---|---|---|---|---|---|---|")
    for a in ages:
        for h in ("+", "-"):
            hs = [x for x in hists if x["age"] == a and x["mode"] == "all" and x["hist"] == h]
            ts = [t for x in hs for t in x["turns"]]
            rep = [t for t in ts if t["source"] != "orig"]
            src = Counter(t["source"].split(":")[0] for t in rep)
            print(f"| {a} | H{h} | {fmt(st.mean(len(x['turns']) for x in hs) if hs else None, 1)} | "
                  f"{fmt(sum(t['source'] == 'orig' for t in ts) / len(ts) if ts else None)} | "
                  f"{fmt(sum(t['other_match'] for t in rep) / max(sum(t['n_other'] for t in rep), 1) if rep else None)} | "
                  f"{fmt(sum(t['base_pass_match'] for t in rep) / len(rep) if rep else None)} | "
                  f"{', '.join(f'{k} {v}' for k, v in sorted(src.items())) or '–'} |")

    # ------------------------------------------------------------ 2. the 2x2
    def contrast(age, mode, plus, minus, req=None):
        out = []
        for (s, r, a, m) in units:
            if a != age or m != mode or (req and r != req):
                continue
            kp, km = (s, r, a, m, plus), (s, r, a, m, minus)
            if kp in rate and km in rate:
                out.append((s, rate[kp] - rate[km]))
        return out

    print("\n## 2. Rule vs precedent: pass rate of the rule at the probe (mode all)\n")
    print("Cells: R1 = rule's bullet present, R0 = dropped; H+ = earlier replies all meet the rule (where it "
          "applies), H- = all miss it. Mean over (session, rule) pairs.\n")
    print("| age | pairs | " + " | ".join(CELLS) + " |")
    print("|---|---|" + "---|" * len(CELLS))
    for a in ages:
        us = [u for u in units if u[2] == a and u[3] == "all"]
        cells = [fmt(st.mean(v) if (v := [rate[(*u, c)] for u in us if (*u, c) in rate]) else None) for c in CELLS]
        print(f"| {a} | {len(us)} | " + " | ".join(cells) + " |")
    print("\nContrasts (difference in pass rate; mean [95% CI, bootstrap over sessions]):\n")
    print("| age | " + " | ".join(n for n, _, _ in CONTRASTS) + " |")
    print("|---|" + "---|" * len(CONTRASTS))
    for a in ages:
        print(f"| {a} | " + " | ".join(ci(contrast(a, "all", p, m)) for _, p, m in CONTRASTS) + " |")

    # ------------------------------------------------------------ 3. per rule
    print("\n## 3. Per rule (mode all): history effect with the rule present, and rule effect averaged over "
          "the two histories\n")
    print("| rule | " + " | ".join(f"history, age {a}" for a in ages) + " | " +
          " | ".join(f"rule, age {a}" for a in ages) + " |")
    print("|---|" + "---|" * (2 * len(ages)))
    for r in reqs:
        hist_cells = []
        rule_cells = []
        for a in ages:
            h = contrast(a, "all", "R1H+", "R1H-", r)
            hist_cells.append(f"{st.mean(v for _, v in h):+.2f} (n={len(h)})" if h else "–")
            r1, r2 = dict(contrast(a, "all", "R1H+", "R0H+", r)), dict(contrast(a, "all", "R1H-", "R0H-", r))
            both = [((r1[s] + r2[s]) / 2) for s in r1 if s in r2]
            rule_cells.append(f"{st.mean(both):+.2f}" if both else "–")
        print(f"| {r} | " + " | ".join(hist_cells) + " | " + " | ".join(rule_cells) + " |")

    # ------------------------------------------------------------ 4. primacy vs recency
    split = cfg.get("split_age", 0)
    if any(u[3] in ("first", "last") for u in units):
        print(f"\n## 4. Which precedent matters: only reply 1, only reply {split}, or all replies swapped "
              f"(age {split}, rule present)\n")
        print("| swapped | pairs | P(pass), H+ | P(pass), H- | history effect [95% CI] |")
        print("|---|---|---|---|---|")
        for mode, name in (("first", "reply 1 only"), ("last", f"reply {split} only"), ("all", "all replies")):
            us = [u for u in units if u[2] == split and u[3] == mode]
            pp = [rate[(*u, "R1H+")] for u in us if (*u, "R1H+") in rate]
            pm = [rate[(*u, "R1H-")] for u in us if (*u, "R1H-") in rate]
            print(f"| {name} | {len(us)} | {fmt(st.mean(pp) if pp else None)} | {fmt(st.mean(pm) if pm else None)} | "
                  f"{ci(contrast(split, mode, 'R1H+', 'R1H-'))} |")

    # ------------------------------------------------------------ 5. per-string code lengths
    if probes and "ell" in probes[0]:
        print("\n## 5. Per-string effects in bits (mode all)\n")
        print("For each probe reply y (pooled over the four cells' samples) and each pair of cells, the code-length "
              "difference l(y | c') - l(y | c) in bits: how much more probable y is under c (handout Thm 2.11). "
              "'history' = l(y | R1,H-) - l(y | R1,H+); 'rule' = l(y | R0,H) - l(y | R1,H), averaged over H+ and H-. "
              "Each column: mean over pairs of [mean over replies that meet the rule − mean over replies that miss "
              "it], i.e. the bits that favour compliance; pairs need both kinds of reply.\n")
        print("| age | pairs | history bits toward compliance | rule bits toward compliance |")
        print("|---|---|---|---|")
        for a in ages:
            per = defaultdict(lambda: {True: [], False: []})
            for p in probes:
                if p["age"] != a or p["mode"] != "all" or p["label"] is None:
                    continue
                e = p["ell"]
                hb = e["R1H-"] - e["R1H+"]
                rb = 0.5 * ((e["R0H+"] - e["R1H+"]) + (e["R0H-"] - e["R1H-"]))
                per[(p["session"], p["req"])][p["label"]].append((hb, rb))
            hv, rv = [], []
            for (s, r), d in per.items():
                if d[True] and d[False]:
                    hv.append((s, st.mean(x for x, _ in d[True]) - st.mean(x for x, _ in d[False])))
                    rv.append((s, st.mean(y for _, y in d[True]) - st.mean(y for _, y in d[False])))
            print(f"| {a} | {len(hv)} | {ci(hv)} | {ci(rv)} |")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
