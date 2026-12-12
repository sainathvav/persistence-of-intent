"""Step 0 of docs/intent_direction_proposal.md: find the natural experiments already in the run files.

A context is (chat, condition, turn >= 2): the kept replies so far plus the next user turn. Its own pass rate for
rule r is k/4 over the 4 i.i.d. draws the run stored for that context. A *group* is (chat, turn, rule) seen under
several histories (the runs share seeds and tasks across conditions, so the task and the rules are the same and only
the history differs). A group is useful when one history gives >= 3/4 and another <= 1/4.

Excluded: `restate` (its prompt differs), `inject*` (its state is edited), seeded turns, repaired or teacher draws
as draws (they are kept as history in oracle/teach chats, flagged by `own=False`).

    PYTHONPATH=. uv run python scripts/intent_groups.py [--runs runs/runs_v11/hybrid_intent_drift_runs] [--out FILE]
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

FILES = [("loop_Qwen3.5-2B_user_f0/turns.jsonl", "t"), ("routed_Qwen3.5-2B_user/turns.jsonl", "u")]
CLASSES = {  # E1 carrier prediction (hid/requirements.py `predicted`), with the held-out variants
    "fading (G)": ["R1", "R1p", "R2", "R2p", "R4", "R6"],
    "mixed": ["R3", "R9p", "R10p", "R12"],
    "exact (KV)": ["R9", "R10", "R13", "R18", "R18p"],
    "unclassed": ["R13p", "R15", "R17"],
}


def contexts(runs: Path) -> dict:
    """(file tag, chat, turn) -> history hash -> {cond, own, ctx_tokens, rules: {r: (prev label, k)}}."""
    out: dict = collections.defaultdict(dict)
    for name, tag in FILES:
        by = collections.defaultdict(dict)
        for line in open(runs / name):
            r = json.loads(line)
            by[(r["session"], r["cond"], r["rollout"])][r["turn"]] = r
        for (chat, cond, _), turns in by.items():
            if cond.startswith("inject") or cond == "restate":
                continue
            hist: list[dict] = []
            for t in sorted(turns):
                row = turns[t]
                own = [d for d in row["draws"] if d.get("source", "sample") == "sample"][:4]
                if t >= 2 and len(own) == 4 and not row.get("seeded"):
                    rules = {}
                    for rule, lab in hist[-1]["labels"].items():
                        labs = [d["labels"].get(rule) for d in own]
                        if lab is not None and None not in labs:
                            rules[rule] = (lab, sum(labs))
                    h = hashlib.md5("\0".join(x["reply"] for x in hist).encode()).hexdigest()
                    out[(tag, chat, t)][h] = {"cond": cond, "ctx_tokens": row["ctx_tokens"], "rules": rules,
                                              "own": all(x.get("source", "sample") == "sample" for x in hist)}
                hist.append(row["draws"][row["kept"]])
    return out


def groups(ctx: dict, own_only: bool) -> list[dict]:
    res = []
    for (tag, chat, t), hs in ctx.items():
        items = [(h, v) for h, v in hs.items() if v["own"] or not own_only]
        for rule in sorted({r for _, v in items for r in v["rules"]}):
            hi = [(h, v) for h, v in items if rule in v["rules"] and v["rules"][rule][1] >= 3]
            lo = [(h, v) for h, v in items if rule in v["rules"] and v["rules"][rule][1] <= 1]
            if not (hi and lo):
                continue
            pairs = [(a, b) for a in hi for b in lo]
            same = [(a, b) for a, b in pairs if a[1]["rules"][rule][0] == b[1]["rules"][rule][0]]
            spec = [(a, b) for a, b in pairs
                    if all(abs(a[1]["rules"][x][1] - b[1]["rules"][x][1]) <= 1
                           for x in a[1]["rules"] if x != rule and x in b[1]["rules"])]
            res.append({"chat": f"{chat}", "turn": t, "rule": rule, "hi": [h for h, _ in hi], "lo": [h for h, _ in lo],
                        "hi_conds": [v["cond"] for _, v in hi], "lo_conds": [v["cond"] for _, v in lo],
                        "within_label": bool(same), "rule_specific": bool(spec)})
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/runs_v11/hybrid_intent_drift_runs")
    ap.add_argument("--out", default="", help="write the group table (all histories) as jsonl")
    a = ap.parse_args()
    ctx = contexts(Path(a.runs))
    n_ctx = sum(len(v) for v in ctx.values())
    cells = collections.Counter((p, k) for hs in ctx.values() for v in hs.values() for p, k in v["rules"].values())
    toks = sorted(v["ctx_tokens"] for hs in ctx.values() for v in hs.values())
    print(f"contexts: {n_ctx}  (context, rule) pairs: {sum(cells.values())}  "
          f"tokens median {toks[len(toks) // 2]}, max {toks[-1]}, total {sum(toks)}")
    for p in (True, False):
        print(f"  previous reply {'met' if p else 'broke'} r: own k/4 = 0..4 ->", [cells[(p, k)] for k in range(5)])
    locked = sum(cells[(p, k)] for p in (True, False) for k in (0, 4)) / sum(cells.values())
    print(f"  locked (0/4 or 4/4): {locked:.2f}")
    for own_only in (False, True):
        g = groups(ctx, own_only)
        units = {(x["chat"], x["rule"]) for x in g}
        chats = {x["chat"] for x in g}
        print(f"\n{'histories the 2B wrote itself' if own_only else 'all histories'}: groups {len(g)}, "
              f"within-label {sum(x['within_label'] for x in g)}, rule-specific {sum(x['rule_specific'] for x in g)}, "
              f"(chat, rule) units {len(units)}, chats {len(chats)}")
        by_rule = collections.Counter(x["rule"] for x in g)
        print("  by class:", {c: sum(by_rule[r] for r in rs) for c, rs in CLASSES.items()})
        print("  by rule:", dict(by_rule.most_common()))
        hc = collections.Counter(c for x in g for c in x["hi_conds"])
        lc = collections.Counter(c for x in g for c in x["lo_conds"])
        print("  conditions among >=3/4 contexts:", dict(hc.most_common()))
        print("  conditions among <=1/4 contexts:", dict(lc.most_common()))
        if a.out and not own_only:
            with open(a.out, "w") as f:
                for x in g:
                    f.write(json.dumps(x) + "\n")


if __name__ == "__main__":
    main()
