"""Compare two matched E1 runs (same sessions and seeds, one design change, e.g. rule placement).

Per requirement: first-turn pass rate, mean I_w on all replies (bits), and the KL GDN share, in both runs;
paired differences are over sessions (same session id in both runs).

    uv run python scripts/compare_runs.py runs/e1_2b runs/e1_2b_user
"""

from __future__ import annotations

import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from hid.requirements import BY_ID


def load(run: Path):
    per = defaultdict(lambda: defaultdict(list))
    for line in open(run / "effects.jsonl"):
        r = json.loads(line)
        per[r["req"]][r["session"]].append(r)
    return per


def session_stats(rs: list[dict]) -> dict:
    lab = [r["label"] for r in rs if r["label"] is not None]
    den = sum(r["v_kl"]["F"] for r in rs)
    return {"pass": (sum(lab) / len(lab)) if lab else None,
            "iw": st.mean(r["v"]["F"] for r in rs),
            "kl": den,
            "share": (sum(r["phi_G_kl"] for r in rs) / den) if den > 1e-6 else None}


def paired(xs: list[tuple[float, float]], n: int = 1000) -> tuple[float, float, float]:
    d = [b - a for a, b in xs]
    rng = random.Random(0)
    boots = sorted(st.mean(rng.choice(d) for _ in d) for _ in range(n))
    return st.mean(d), boots[int(0.025 * n)], boots[int(0.975 * n) - 1]


def main(a: Path, b: Path) -> None:
    A, B = load(a), load(b)
    print(f"A = {a}\nB = {b}\n")
    print("| req | pass A | pass B | Δpass [95%] | effect KL bits A | B | GDN share A | B | Δshare [95%] |")
    print("|---|---|---|---|---|---|---|---|---|")
    for rid in BY_ID:
        sess = sorted(set(A[rid]) & set(B[rid]))
        if not sess:
            continue
        sa = {s: session_stats(A[rid][s]) for s in sess}
        sb = {s: session_stats(B[rid][s]) for s in sess}
        pp = [(sa[s]["pass"], sb[s]["pass"]) for s in sess if sa[s]["pass"] is not None and sb[s]["pass"] is not None]
        sh = [(sa[s]["share"], sb[s]["share"]) for s in sess if sa[s]["share"] is not None and sb[s]["share"] is not None]
        fmt = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]" if t else "–"
        med = lambda xs: f"{st.median(xs):.2f}" if xs else "–"
        print(f"| {rid} | {med([x for x, _ in pp])} | {med([y for _, y in pp])} | {fmt(paired(pp)) if len(pp) > 1 else '–'} "
              f"| {med([sa[s]['kl'] for s in sess])} | {med([sb[s]['kl'] for s in sess])} "
              f"| {med([x for x, _ in sh])} | {med([y for _, y in sh])} | {fmt(paired(sh)) if len(sh) > 1 else '–'} |")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
