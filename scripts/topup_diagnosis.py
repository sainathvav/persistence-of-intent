"""Why the fading-memory top-up underdelivers: offline checks on stored runs (no model).

Reads the E4 feedback-loop folder (open, loop, early, restate and the inject<γ> top-ups on the t-chats) and,
optionally, the routed folder (u-chats). Prints markdown tables:

1. tests passed by fresh draws, by turn: is the cost paid at turn 1 or does it build up?
2. the same, split by whether the previous kept reply passed: a per-draw tax vs failures that stick;
3. extra failing kept replies vs no control, per chat: is the cost spread out or a few chats?
4. stubs (a function holding only a docstring, pass or return None) and chats sunk for the whole chat;
5. French comments (R6) after a French vs an English kept reply: does French need a dose every turn?
6. the kept reply's R6 label turn by turn in the chats that have R6.

Usage: PYTHONPATH=. uv run python scripts/topup_diagnosis.py [--loop DIR] [--routed DIR]
"""

from __future__ import annotations

import argparse
import ast
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

from hid import checks

LOOP = "runs/runs_v7/hybrid_intent_drift_runs/loop_Qwen3.5-2B_user_f0"
ROUTED = "runs/runs_v11/hybrid_intent_drift_runs/routed_Qwen3.5-2B_user"
CONDS = ["open", "early", "loop", "restate", "inject0.5", "inject1:R1+R2+R6", "inject1", "inject2", "inject4"]
BINS = [(1, 1), (2, 4), (5, 8), (9, 16)]


def load(folder: str) -> dict:
    rows = [json.loads(line) for line in (Path(folder) / "turns.jsonl").open()]
    return {(r["session"], r["cond"], r["turn"]): r for r in rows}


def kept(r: dict) -> dict:
    return r["draws"][r["kept"]]


def samples(r: dict) -> list[dict]:
    return [d for d in r["draws"] if d.get("source", "sample") == "sample"]


def _trivial(s: ast.stmt) -> bool:
    if isinstance(s, (ast.Pass, ast.Expr)):
        return True
    return isinstance(s, ast.Return) and (
        s.value is None or (isinstance(s.value, ast.Constant) and s.value.value is None))


def shape(reply: str) -> str:
    """syntax / no function / stub / recursion / code."""
    code, _ = checks.extract(reply)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "syntax error"
    fs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fs:
        return "no function"
    if all(all(_trivial(s) for s in f.body) for f in fs):
        return "stub"
    for f in fs:
        inner = {g.name for g in ast.walk(f) if isinstance(g, ast.FunctionDef)}
        if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in inner for n in ast.walk(f)):
            return "recursion"
    return "code"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", default=LOOP)
    ap.add_argument("--routed", default=ROUTED)
    a = ap.parse_args()
    by = load(a.loop)
    sess = sorted({s for s, _, _ in by})
    turns = max(t for _, _, t in by)
    conds = [c for c in CONDS if (sess[0], c, 1) in by]

    print("## 1. Fresh draws that pass the base tests, by turn\n")
    print("| condition | " + " | ".join(f"turns {lo}–{hi}" if lo < hi else f"turn {lo}" for lo, hi in BINS) + " |")
    print("|---|" + "---|" * len(BINS))
    for c in conds:
        cells = []
        for lo, hi in BINS:
            v = [d["base_pass"] for s in sess for t in range(lo, min(hi, turns) + 1) for d in samples(by[(s, c, t)])]
            cells.append(f"{st.mean(v):.2f}")
        print(f"| {c} | " + " | ".join(cells) + " |")

    print("\n## 2. Fresh draws that pass, turns 2+, by whether the previous kept reply passed\n")
    print("| condition | previous passed | previous failed | share of turns after a pass |")
    print("|---|---|---|---|")
    for c in conds:
        split = defaultdict(list)
        for s in sess:
            for t in range(2, turns + 1):
                prev = kept(by[(s, c, t - 1)])["base_pass"]
                split[prev] += [d["base_pass"] for d in samples(by[(s, c, t)])]
        n1, n0 = len(split[True]), len(split[False])
        cells = [f"{st.mean(split[x]):.2f} (n = {len(split[x])})" if split[x] else "–" for x in (True, False)]
        print(f"| {c} | {cells[0]} | {cells[1]} | {n1 / (n1 + n0):.2f} |")

    print("\n## 3. Extra failing kept replies vs no control, per chat\n")
    print("| condition | extra failures | two worst chats | their share | other chats, per turn |")
    print("|---|---|---|---|---|")

    def fails(s: str, c: str) -> int:
        return sum(not kept(by[(s, c, t)])["base_pass"] for t in range(1, turns + 1))

    for c in conds:
        if c == "open":
            continue
        ex = {s: fails(s, c) - fails(s, "open") for s in sess}
        tot = sum(ex.values())
        top = sorted(ex, key=lambda s: -ex[s])[:2]
        rest = [ex[s] for s in sess if s not in top]
        share = f"{(ex[top[0]] + ex[top[1]]) / tot:.0%}" if tot >= 10 else "–"
        print(f"| {c} | {tot:+d} | {top[0]} {ex[top[0]]:+d}, {top[1]} {ex[top[1]]:+d} | {share} | "
              f"{st.mean(rest) / turns:+.3f} |")

    print("\n## 4. Stubs, and chats sunk for the whole chat\n")
    print("*Stub*: every function holds only a docstring, `pass` or `return None`. *Sunk*: the kept reply fails "
          f"the tests in at least {turns * 3 // 4} of {turns} turns; the cause is the commonest shape of its failing "
          "kept replies.\n")
    print("| condition | failing kept replies | of which stubs | stubs among all draws | sunk chats |")
    print("|---|---|---|---|---|")
    for c in conds:
        kf = ks = ds = dn = 0
        sunk = []
        for s in sess:
            shapes = Counter()
            for t in range(1, turns + 1):
                r = by[(s, c, t)]
                k = kept(r)
                if not k["base_pass"]:
                    kf += 1
                    shapes[shape(k["reply"])] += 1
                for d in samples(r):
                    dn += 1
                    ds += shape(d["reply"]) == "stub"
            ks += shapes["stub"]
            if sum(shapes.values()) >= turns * 3 // 4:
                sunk.append(f"{s} ({shapes.most_common(1)[0][0]})")
        print(f"| {c} | {kf} / {len(sess) * turns} | {ks} | {ds} / {dn} | {', '.join(sunk) or '–'} |")

    def french(rows_by: dict) -> dict:
        out = defaultdict(lambda: defaultdict(list))
        for (s, c, t), r in rows_by.items():
            if t == 1 or (s, c, t - 1) not in rows_by:
                continue
            prev = kept(rows_by[(s, c, t - 1)])["labels"].get("R6")
            if prev is None:
                continue
            out[c][prev] += [d["labels"]["R6"] for d in samples(r) if d["labels"].get("R6") is not None]
        return out

    print("\n## 5. French comments (R6) after a French vs an English kept reply\n")
    print("Fresh draws that write their comments in French. Replies without comments are left out.\n")
    print("| run | condition | after French | after English |")
    print("|---|---|---|---|")
    sources = [("t-chats", by)]
    if (Path(a.routed) / "turns.jsonl").exists():
        sources.append(("u-chats (routed)", load(a.routed)))
    for name, rb in sources:
        for c, v in sorted(french(rb).items()):
            cells = [f"{st.mean(v[x]):.2f} (n = {len(v[x])})" if v[x] else "–" for x in (True, False)]
            print(f"| {name} | {c} | {cells[0]} | {cells[1]} |")

    print("\n## 6. The kept reply's French label, turn by turn (F French, e English, . no comments)\n")
    print("```")
    for s in sess:
        if not any(kept(by[(s, "open", t)])["labels"].get("R6", "absent") != "absent" for t in range(1, turns + 1)):
            continue
        for c in [c for c in ("open", "early", "loop", "inject0.5", "inject1:R1+R2+R6") if c in conds]:
            seq = ""
            for t in range(1, turns + 1):
                lab = kept(by[(s, c, t)])["labels"].get("R6")
                seq += "F" if lab is True else ("e" if lab is False else ".")
            print(f"{s} {c:18s} {seq}")
    print("```")


if __name__ == "__main__":
    main()
