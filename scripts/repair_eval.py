"""Offline evaluation of the deterministic repairs (hid/repair.py) on stored replies. No model is run.

    PYTHONPATH=. uv run python scripts/repair_eval.py \
        [--run runs/runs_v5/hybrid_intent_drift_runs/loop_Qwen3.5-2B_user_f0] \
        [--tx runs/runs_v5/hybrid_intent_drift_runs/tx_Qwen3.5-2B_user_f0] [--max-draws N] [--workers W] [--out F]

Unit: one draw (one of the K replies stored per turn, all conditions). For every core rule of the session that the
stored labels mark False, the rule's repair is applied alone (with the session's rules passed as session_rules)
and the reply is re-analyzed (code re-run): fixed = the rule is now True; base preserved = the base tests still
pass, among repairs of replies whose base tests passed before; harmed = some other rule of the session went from
True or None (not applicable) to False. Then repair_all is applied once per draw and the session's rules and base
tests are compared before and after. "Before" is recomputed with the current checkers; its agreement with the
stored labels is reported.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from hid.checks import analyze, base_pass
from hid.repair import NOT_REPAIRABLE, has_repair, repair, repair_all
from hid.requirements import CORE12, evaluate
from hid.sessions import load

RUNS = Path("runs/runs_v5/hybrid_intent_drift_runs")
_SESSIONS = {}


def _init(tx: str) -> None:
    _SESSIONS.update({s.id: s for s in load(Path(tx) / "sessions.jsonl")})


def _check(text, p, ctx, rules):
    r = analyze(text, p)
    return evaluate(r, p, ctx, rules), base_pass(r)


def one_draw(job: dict) -> dict:
    s = _SESSIONS[job["session"]]
    p, ctx, rules = s.problem(job["turn"]), s.ctx(job["turn"]), list(s.reqs)
    reply, stored = job["reply"], job["labels"]
    before, base0 = _check(reply, p, ctx, rules)
    single = {}
    for rid in rules:
        if rid not in CORE12 or stored.get(rid) is not False:
            continue
        new = repair(rid, reply, p, ctx, session_rules=rules)
        rec = {"applied": new is not None, "changed": new is not None and new != reply}
        if new is not None:
            after, base1 = _check(new, p, ctx, rules)
            rec.update(fixed=after[rid] is True, base_after=base1,
                       harmed=[o for o in rules if o != rid and before[o] is not False and after[o] is False])
        single[rid] = rec
    new = repair_all(reply, p, ctx, rules, stored)
    after, base1 = _check(new, p, ctx, rules)
    return {**{k: job[k] for k in ("session", "cond", "rollout", "turn", "draw")}, "stored": stored,
            "before": before, "base_before": base0, "single": single,
            "all": {"labels": after, "base_after": base1, "changed": new != reply}}


def pct(k, n):
    return "–" if n == 0 else f"{k / n:.2f}"


def report(res: list[dict], n_total: int, secs: float, workers: int) -> None:
    n = len(res)
    agree = sum(r["stored"][k] == r["before"][k] for r in res for k in r["stored"])
    n_lab = sum(len(r["stored"]) for r in res)
    print("# Deterministic repair, offline\n")
    print(f"{n} draws evaluated (of {n_total}); {workers} workers; {secs:.0f} s wall clock. Stored labels agree "
          f"with the current checkers on {agree}/{n_lab} = {agree / n_lab:.4f} of (draw, rule) labels.\n")

    print("## 1. Each rule's repair alone\n")
    print("n = draws whose stored label for the rule is False. applied = repair returned a reply; fixed = rule now "
          "True (share of n; in brackets, of applied); base preserved = base tests still pass, among applied "
          "repairs whose base tests passed before; harmed = some other rule of the session went True/None → False "
          "(share of applied).\n")
    print("| rule | n violations | repairable | applied | fixed | base tests preserved | other rules harmed |")
    print("|---|---|---|---|---|---|---|")
    harm_by = defaultdict(Counter)
    for rid in CORE12:
        recs = [r["single"][rid] for r in res if rid in r["single"]]
        if not recs:
            continue
        app = [x for x in recs if x["applied"]]
        fixed = sum(x["fixed"] for x in app)
        base_n = [x for r in res if rid in r["single"] and r["base_before"]
                  for x in [r["single"][rid]] if x["applied"]]
        base_k = sum(x["base_after"] for x in base_n)
        harmed = sum(bool(x["harmed"]) for x in app)
        for x in app:
            harm_by[rid].update(x["harmed"])
        if has_repair(rid):
            print(f"| {rid} | {len(recs)} | yes | {pct(len(app), len(recs))} | {pct(fixed, len(recs))} "
                  f"({pct(fixed, len(app))}) | {base_k}/{len(base_n)} = {pct(base_k, len(base_n))} | "
                  f"{harmed}/{len(app)} = {pct(harmed, len(app))} |")
        else:
            print(f"| {rid} | {len(recs)} | no | – | – | – | – |")
    print()
    for rid, c in harm_by.items():
        if c:
            print(f"* {rid} harmed: " + ", ".join(f"{o} ×{k}" for o, k in c.most_common()))
    for rid, why in NOT_REPAIRABLE.items():
        print(f"* {rid} not repairable: {why}.")
    print()

    print("## 2. repair_all once per draw\n")
    met0 = [sum(v is True for v in r["before"].values()) for r in res]
    met1 = [sum(v is True for v in r["all"]["labels"].values()) for r in res]
    ok0 = [sum(v is not False for v in r["before"].values()) for r in res]
    ok1 = [sum(v is not False for v in r["all"]["labels"].values()) for r in res]
    comp0 = sum(all(v is not False for v in r["before"].values()) for r in res)
    comp1 = sum(all(v is not False for v in r["all"]["labels"].values()) for r in res)
    only_unrep = sum(all(v is not False or not has_repair(k) for k, v in r["all"]["labels"].items()) for r in res)
    b0 = sum(r["base_before"] for r in res)
    b1 = sum(r["all"]["base_after"] for r in res)
    lost = sum(r["base_before"] and not r["all"]["base_after"] for r in res)
    gained = sum(not r["base_before"] and r["all"]["base_after"] for r in res)
    changed = sum(r["all"]["changed"] for r in res)
    worse = sum(any(r["before"][k] is not False and v is False for k, v in r["all"]["labels"].items()) for r in res)
    print("| measure (per draw, 5 rules per session) | before | after repair_all |\n|---|---|---|")
    print(f"| rules True (mean of 5) | {st.mean(met0):.2f} | {st.mean(met1):.2f} |")
    print(f"| rules met or not applicable (mean of 5) | {st.mean(ok0):.2f} | {st.mean(ok1):.2f} |")
    print(f"| draws meeting every rule | {comp0}/{n} = {pct(comp0, n)} | {comp1}/{n} = {pct(comp1, n)} |")
    print(f"| draws whose only violations are unrepairable rules (R2, R6) | – | {only_unrep}/{n} = "
          f"{pct(only_unrep, n)} |")
    print(f"| base tests pass | {b0}/{n} = {pct(b0, n)} | {b1}/{n} = {pct(b1, n)} |")
    print(f"\nrepair_all changed {changed}/{n} replies; base tests lost on {lost}, gained on {gained}; "
          f"{worse} draws have some rule that went True/None → False.\n")
    print("Per rule (share of draws where the rule applies, i.e. is not None, that pass):\n")
    print("| rule | draws | before | after | violations left |\n|---|---|---|---|---|")
    for rid in CORE12:
        b = [r["before"][rid] for r in res if rid in r["before"] and r["before"][rid] is not None]
        a = [r["all"]["labels"][rid] for r in res if rid in r["all"]["labels"]
             and r["all"]["labels"][rid] is not None]
        if not b and not a:
            continue
        left = sum(v is False for v in a)
        print(f"| {rid} | {len(b)} | {pct(sum(b), len(b))} | {pct(sum(a), len(a))} | {left} |")
    print()
    by = defaultdict(lambda: [0, 0, 0])
    for r in res:
        by[r["cond"]][0] += 1
        by[r["cond"]][1] += all(v is not False for v in r["before"].values())
        by[r["cond"]][2] += all(v is not False for v in r["all"]["labels"].values())
    print("By condition (draws meeting every rule, before → after): "
          + "; ".join(f"{c} {k0}/{m} → {k1}/{m}" for c, (m, k0, k1) in sorted(by.items())))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=str(RUNS / "loop_Qwen3.5-2B_user_f0"))
    ap.add_argument("--tx", default=str(RUNS / "tx_Qwen3.5-2B_user_f0"))
    ap.add_argument("--max-draws", type=int, default=0, help="random subsample of draws (0: all)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="optional JSONL with one record per draw")
    a = ap.parse_args()

    rows = [json.loads(line) for line in open(Path(a.run) / "turns.jsonl")]
    jobs = [{"session": r["session"], "cond": r["cond"], "rollout": r["rollout"], "turn": r["turn"], "draw": k,
             "reply": d["reply"], "labels": d["labels"]} for r in rows for k, d in enumerate(r["draws"])]
    n_total = len(jobs)
    if a.max_draws and a.max_draws < n_total:
        jobs = random.Random(a.seed).sample(jobs, a.max_draws)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(a.tx,)) as ex:
        res = list(ex.map(one_draw, jobs, chunksize=8))
    secs = time.time() - t0
    if a.out:
        with open(a.out, "w") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
    report(res, n_total, secs, a.workers)
    print(f"\nRun time {secs:.0f} s.", file=sys.stderr)


if __name__ == "__main__":
    main()
