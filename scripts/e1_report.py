"""Summarize E1: GDN share of each requirement's effect, minimal pairs, and the axis view.

Share per (session, requirement) = sum phi_G / sum v_F over the replies used (ratio of sums, because a
per-reply ratio explodes when a reply carries almost no effect). Two reply sets: replies that meet the
requirement ("compliant", where I_w(y:r) > 0 is expected) and all replies. The KL share uses all replies.
Intervals: percentile bootstrap over sessions (1000 resamples).

    uv run python scripts/e1_report.py runs/e1_2b
"""

from __future__ import annotations

import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from hid.requirements import BY_ID, PAIRS


def boot(xs: list[float], f=st.median, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    if len(xs) < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    vals = sorted(f([rng.choice(xs) for _ in xs]) for _ in range(n))
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def spearman(pts: list[tuple[float, float]]) -> float:
    def ranks(v):
        idx = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[idx[j + 1]] == v[idx[i]]:
                j += 1
            for q in range(i, j + 1):
                r[idx[q]] = (i + j) / 2
            i = j + 1
        return r
    x, y = ranks([p[0] for p in pts]), ranks([p[1] for p in pts])
    mx, my = st.mean(x), st.mean(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5
    return num / den if den else float("nan")


def main(run: Path) -> None:
    rows = [json.loads(line) for line in open(run / "effects.jsonl")]
    per = defaultdict(lambda: defaultdict(list))  # (req) -> session -> rows
    for r in rows:
        per[r["req"]][r["session"]].append(r)

    def shares(req: str, mode: str) -> list[float]:
        out = []
        for sess, rs in per[req].items():
            if mode == "compliant":
                rs = [r for r in rs if r["label"] is True]
            if mode == "kl":
                num, den = sum(r["phi_G_kl"] for r in rs), sum(r["v_kl"]["F"] for r in rs)
            else:
                num, den = sum(r["phi_G"] for r in rs), sum(r["v"]["F"] for r in rs)
            if rs and den > 1e-6:
                out.append(num / den)
        return out

    table, table_kl = {}, {}
    print(f"run: {run}   rows: {len(rows)}\n")
    print("| req | pred. | sessions | pass rate | I_w bits (compliant, mean) | GDN share, compliant [95% CI] "
          "| GDN share, all | GDN share, KL |")
    print("|---|---|---|---|---|---|---|---|")
    for rid in BY_ID:
        if rid not in per:
            continue
        rs = [r for v in per[rid].values() for r in v]
        lab = [r["label"] for r in rs if r["label"] is not None]
        comp = [r["v"]["F"] for r in rs if r["label"] is True]
        sc, sa, sk = shares(rid, "compliant"), shares(rid, "all"), shares(rid, "kl")
        table[rid] = sc
        table_kl[rid] = sk
        lo, hi = boot(sc)
        fmt = lambda xs: f"{st.median(xs):.2f}" if xs else "–"
        print(f"| {rid} | {BY_ID[rid].predicted} | {len(per[rid])} | "
              f"{(sum(lab) / len(lab)) if lab else float('nan'):.2f} (n={len(lab)}) | "
              f"{(st.mean(comp) if comp else float('nan')):.1f} | {fmt(sc)} [{lo:.2f}, {hi:.2f}] | {fmt(sa)} | {fmt(sk)} |")

    for label, tab in (("per-string, compliant replies", table), ("KL, all replies", table_kl)):
        print(f"\nMinimal pairs ({label}): difference of median GDN shares, bootstrap over sessions")
        for name, (a, b) in PAIRS.items():
            xa, xb = tab.get(a, []), tab.get(b, [])
            if len(xa) < 2 or len(xb) < 2:
                print(f"  {name} {a} vs {b}: not enough sessions")
                continue
            rng = random.Random(1)
            diffs = sorted(st.median([rng.choice(xa) for _ in xa]) - st.median([rng.choice(xb) for _ in xb])
                           for _ in range(1000))
            print(f"  {name} {a} - {b}: {st.median(xa) - st.median(xb):+.2f}  [{diffs[25]:+.2f}, {diffs[974]:+.2f}]")

        print(f"\nBy axis level ({label}; median of per-requirement medians)")
        for axis in ("payload", "trigger", "polarity", "level", "temporal", "memory"):
            groups = defaultdict(list)
            for rid, xs in tab.items():
                if xs:
                    groups[getattr(BY_ID[rid], axis)].append(st.median(xs))
            print(f"  {axis:9s} " + "  ".join(f"{k}={st.median(v):.2f}(n={len(v)})" for k, v in sorted(groups.items())))

        order = {"none": 0, "class": 1, "parameter": 2, "identifier": 3, "verbatim": 4}
        pts = [(order[BY_ID[r].payload], st.median(xs)) for r, xs in tab.items() if xs]
        print(f"  H1a Spearman(payload exactness, GDN share) = {spearman(pts):+.2f} over {len(pts)} requirements")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
