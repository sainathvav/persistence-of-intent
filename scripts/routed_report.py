"""Report for scripts/routed_loop.py: does the routed controller beat no control and checking every reply, chat by
chat, at what cost, and does measuring the routing per chat (transductive) beat a cached table (inductive)?

    PYTHONPATH=. uv run python scripts/routed_report.py <routed_dir>

Conventions as in loop_report: a rule's pass rate is per (chat, rule) over the applicable kept replies, averaged over
pairs; "all rules met" and "Post met" (all rules met and base tests pass) are per kept reply. Paired comparisons are
per chat (and rollout): the difference in the chat's mean, a 95% bootstrap interval over chats, and the counts of
chats where the first condition is better / tied / worse with an exact two-sided sign test (ties dropped).
"""

from __future__ import annotations

import json
import math
import random
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from hid.requirements import BY_ID, CORE12

LABEL = {"open": "no control", "loop": "check every reply", "route-base": "routed, no top-up",
         "route-ind": "routed, cached table (inductive)", "route-tx": "routed, measured per chat (transductive)",
         "monitor": "seed + defend (no repair)", "defend": "seed + defend what the chat holds (no repair)",
         "teach-defend": "stronger-model start + defend what the chat holds"}
for _n in range(1, 17):
    _r = f"{_n} repl{'y' if _n == 1 else 'ies'}"
    LABEL[f"seed{_n}"] = f"first {_r} corrected by search, then no control"
    LABEL[f"oracle{_n}"] = f"first {_r} made correct (search + repair), then no control"
    LABEL[f"teach{_n}"] = f"first {_r} written by a stronger model, then no control"
ORDER = (["open"] + [f"oracle{n}" for n in range(1, 17)] + [f"teach{n}" for n in range(1, 17)]
         + [f"seed{n}" for n in range(1, 17)]
         + ["monitor", "defend", "teach-defend", "loop", "route-base", "route-ind", "route-tx"])
B = 2000


def rows(path: Path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def boot(per: dict) -> tuple[float, float, float]:
    keys = [k for k, v in per.items() if v is not None and not math.isnan(v)]
    if not keys:
        return math.nan, math.nan, math.nan
    vals = [per[k] for k in keys]
    rng = random.Random(0)
    bs = sorted(st.mean(per[rng.choice(keys)] for _ in keys) for _ in range(B))
    return st.mean(vals), bs[int(0.025 * B)], bs[int(0.975 * B) - 1]


def sign_test(diffs) -> tuple[int, int, int, float]:
    w = sum(d > 1e-12 for d in diffs)
    lo = sum(d < -1e-12 for d in diffs)
    t = len(diffs) - w - lo
    n = w + lo
    if n == 0:
        return w, t, lo, 1.0
    k = min(w, lo)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return w, t, lo, min(1.0, p)


def fmt(t, d=2, signed=False) -> str:
    e, lo, hi = t
    if math.isnan(e):
        return "–"
    s = "+" if signed else ""
    return f"{e:{s}.{d}f} [{lo:{s}.{d}f}, {hi:{s}.{d}f}]"


def kept(r):
    return r["draws"][r["kept"]]


def chat_metrics(rs, rules_filter=None) -> dict:
    """Per (chat, rollout) unit: per-rule pass rate (mean over rules of the rule's pass rate over applicable turns),
    all-rules-met rate, Post rate, tests rate, and cost per turn."""
    by_rule = defaultdict(list)
    allm, postm, tests, gen, samp, rep, top = [], [], [], [], [], [], []
    cost_keys = ("policy_flops", "flops", "flops_teacher", "prompt_tokens", "forward_tokens", "gen_tokens_run",
                 "gpu_s", "cpu_s", "wall_s")
    costs = {k: [] for k in cost_keys}
    for r in sorted(rs, key=lambda x: x["turn"]):
        d = kept(r)
        for rid, v in d["labels"].items():
            if (rules_filter is None or rules_filter(rid)) and v is not None:
                by_rule[rid].append(1.0 if v else 0.0)
        met = all(v is not False for v in d["labels"].values())
        allm.append(float(met))
        postm.append(float(met and d["base_pass"]))
        tests.append(float(d["base_pass"]))
        c = r.get("cost", {})
        gen.append(c.get("generated_tokens", d.get("n_tokens") or 0) + c.get("teacher_tokens", 0))
        samp.append(c.get("samples", 1) + c.get("teacher_samples", 0))
        rep.append(c.get("repairs", 0))
        top.append(c.get("topups", 0))
        for k in cost_keys:
            if k in c:
                costs[k].append(c[k])
    per_rule = st.mean(st.mean(v) for v in by_rule.values()) if by_rule else math.nan
    return {"rules": per_rule, "all": st.mean(allm), "post": st.mean(postm), "tests": st.mean(tests),
            "gen": st.mean(gen), "samples": st.mean(samp), "repairs": st.mean(rep), "topups": st.mean(top),
            **{k: (st.mean(v) if v else math.nan) for k, v in costs.items()},
            "by_rule": {k: st.mean(v) for k, v in by_rule.items()}}


def main(run: Path) -> None:
    allrows = rows(run / "turns.jsonl")
    cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    held = set(cfg.get("held_out", []))
    units = defaultdict(list)  # (cond, session, rollout) -> rows
    for r in allrows:
        units[(r["cond"], r["session"], r["rollout"])].append(r)
    conds = [c for c in ORDER if any(k[0] == c for k in units)]
    chats = sorted({(k[1], k[2]) for k in units})
    complete = [u for u in chats if all(len(units.get((c, *u), [])) == cfg.get("turns", 0) for c in conds)]
    print(f"# Routed controller: {run}\n")
    launches = []
    if (run / "configs.jsonl").exists():
        for line in (run / "configs.jsonl").read_text().splitlines():
            c = json.loads(line)
            launches.append(f"{c.get('code_version', '?')} ({c.get('conds', '?').replace(',', ', ')}"
                            + (f"; teacher {c['teacher']} in {c.get('teacher_dtype', '?')}" if c.get("teacher") else "")
                            + ")")
    code = "; ".join(launches) or cfg.get("code_version", "?")
    print(f"Model {cfg.get('model', '?')}, code {code}. {len(complete)} complete chats "
          f"(of {len(chats)} started) × {cfg.get('turns', '?')} turns; conditions {', '.join(conds)}. Held-out rules "
          f"(never used after E1): {', '.join(sorted(held))}. Routed budget: {cfg.get('budget_first', '?')} draws at "
          f"turn 1, {cfg.get('budget', '?')} later; open and loop draw K = {cfg.get('k', '?')}. Only complete chats "
          "are used below. [95% CI over chats.]\n")
    M = {c: {u: chat_metrics(units[(c, *u)]) for u in complete} for c in conds}
    MH = {c: {u: chat_metrics(units[(c, *u)], lambda r: r in held) for u in complete} for c in conds}
    MC = {c: {u: chat_metrics(units[(c, *u)], lambda r: r in CORE12) for u in complete} for c in conds}

    print("## 1. What each strategy delivers (kept reply) and what it costs\n")
    print("| strategy | rules followed, per rule | core rules | held-out rules | all rules met | all rules + tests | "
          "tests pass | generated tokens / turn | draws / turn | repairs / turn | top-ups / turn |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in conds:
        def g(key, src=M, c=c):
            return boot({u: src[c][u][key] for u in complete})
        print(f"| {LABEL[c]} | {fmt(g('rules'))} | {fmt(g('rules', MC))} | {fmt(g('rules', MH))} | {fmt(g('all'))} | "
              f"{fmt(g('post'))} | {fmt(g('tests'))} | {g('gen')[0]:.0f} | {g('samples')[0]:.2f} | "
              f"{g('repairs')[0]:.2f} | {g('topups')[0]:.2f} |")

    def n_of(c):
        return int(re.search(r"\d+$", c).group())

    if any(not math.isnan(M[c][u]["policy_flops"]) for c in conds for u in complete):
        print("\n## 1a. Cost per turn\n")
        print("Means over turns and chats. *Policy*: what the method itself needs (no control and the uncorrected "
              "turns of seed<n> keep one draw; the extra draws there only measure the model's own compliance). "
              "*Run*: everything executed. FLOPs are analytic estimates (see routed_loop.py); seconds are measured: "
              "model calls (GPU, synchronized), CPU work (checkers, tests, repair), and the turn's wall time. "
              "The last column is the policy FLOPs relative to no control.\n")
        print("| strategy | policy TFLOPs | run TFLOPs | of which a stronger model | generated tokens (policy / run) | "
              "prompt tokens | sensor tokens | model-call s | CPU s | wall s | policy FLOPs vs no control |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        ref = st.mean(M["open"][u]["policy_flops"] for u in complete) if "open" in conds else math.nan
        for c in conds:
            def mu(key, c=c):
                v = [M[c][u][key] for u in complete if not math.isnan(M[c][u][key])]
                return st.mean(v) if v else math.nan
            pf = mu("policy_flops")
            print(f"| {LABEL[c]} | {pf / 1e12:.2f} | {mu('flops') / 1e12:.2f} | {mu('flops_teacher') / 1e12:.2f} | "
                  f"{mu('gen'):.0f} / {mu('gen_tokens_run'):.0f} | {mu('prompt_tokens'):.0f} | {mu('forward_tokens'):.0f} | "
                  f"{mu('gpu_s'):.1f} | {mu('cpu_s'):.2f} | {mu('wall_s'):.1f} | ×{pf / ref:.2f} |")

    seeds = [c for c in conds if re.fullmatch(r"(seed|oracle|teach)\d+", c)]  # in ORDER
    if seeds:
        n_max = max(n_of(c) for c in seeds)
        print(f"\n## 1b. What a corrected prefix buys: the model's own compliance after it (turns > {n_max})\n")
        print("Share of the K fresh draws following each rule, before any selection, at the turns after the last "
              "corrected one (the same turns for every row); pair-mean over (chat, rule). Seeded turns: how often the "
              "search found a reply meeting every rule and the tests, and the draws it took.\n")
        print("| strategy | own compliance, per rule | all rules met (own) | seeded turns meeting Post | "
              "draws per seeded turn | teacher draws per seeded turn |")
        print("|---|---|---|---|---|---|")
        for c in ["open"] + seeds + (["loop"] if "loop" in conds else []):
            if c not in conds:
                continue
            per, allm, ok, dr, td = {}, {}, [], [], []
            for u in complete:
                rs = [r for r in units[(c, *u)] if r["turn"] > n_max]
                by_rule = defaultdict(list)
                am = []
                for r in rs:
                    for rid in r["draws"][0]["labels"]:
                        v = [d["labels"][rid] for d in r["draws"] if d["labels"][rid] is not None]
                        if v:
                            by_rule[rid].append(sum(v) / len(v))
                    am.append(st.mean(float(all(x is not False for x in d["labels"].values())) for d in r["draws"]))
                per[u] = st.mean(st.mean(v) for v in by_rule.values()) if by_rule else math.nan
                allm[u] = st.mean(am) if am else math.nan
                for r in units[(c, *u)]:
                    if r.get("seeded"):
                        d = r["draws"][r["kept"]]
                        ok.append(float(d["compliant"] and d["base_pass"]))
                        dr.append(r["cost"].get("samples", 0))
                        td.append(r["cost"].get("teacher_samples", 0))
            sd = f"{st.mean(ok):.2f} (n={len(ok)})" if ok else "–"
            print(f"| {LABEL[c]} | {fmt(boot(per))} | {fmt(boot(allm))} | {sd} | "
                  f"{(st.mean(dr) if dr else 0):.1f} | {(st.mean(td) if td else 0):.1f} |")

    guarded = [c for c in ("monitor", "defend", "teach-defend") if c in conds]
    if guarded:
        print("\n## 1c. Defending, turns 2 onward\n")
        print("A rule is *held* while its most recent applicable kept reply met it. *First draw accepted*: the turn's "
              "first draw met the condition's own target (monitor: every rule and the tests; defend: the tests and "
              "every held rule), so no search ran. *Lost* / *gained*: held rules the kept reply breaks / rules not held "
              "that it meets. Means over turns and chats.\n")
        print("| strategy | first draw accepted | draws / turn | rules held | held rules lost / turn | "
              "rules gained / turn | kept reply passes tests |")
        print("|---|---|---|---|---|---|---|")
        for c in guarded:
            acc, dr, nh, lost, gain, tp = [], [], [], [], [], []
            for u in complete:
                hold: set = set()
                for r in sorted(units[(c, *u)], key=lambda r: r["turn"]):
                    lab = r["draws"][r["kept"]]["labels"]
                    if r["turn"] >= 2:
                        d0 = r["draws"][0]
                        target = (all(v is not False for v in d0["labels"].values()) if c == "monitor" else
                                  all(d0["labels"].get(x) is not False for x in hold)) and d0["base_pass"]
                        acc.append(float(target))
                        dr.append(r["cost"].get("samples", 0))
                        nh.append(len(hold))
                        lost.append(sum(lab.get(x) is False for x in hold))
                        gain.append(sum(v is True and x not in hold for x, v in lab.items()))
                        tp.append(float(r["draws"][r["kept"]]["base_pass"]))
                    for x, v in lab.items():
                        if v is True:
                            hold.add(x)
                        elif v is False:
                            hold.discard(x)
            print(f"| {LABEL[c]} | {st.mean(acc):.2f} | {st.mean(dr):.2f} | {st.mean(nh):.2f} | {st.mean(lost):.2f} | "
                  f"{st.mean(gain):.2f} | {st.mean(tp):.2f} |")

    print("\n## 2. Paired, chat by chat\n")
    print("Difference in the chat's mean (first minus second), then the chats where the first is higher / tied / "
          "lower (higher is better for every measure except tokens), and the exact sign-test p (ties dropped).\n")
    pairs = [(a, b) for a, b in [("monitor", "open"), ("monitor", "loop"), ("oracle1", "open"), ("oracle2", "open"),
                                 ("oracle1", "loop"),
                                 ("oracle4", "open"), ("oracle4", "loop"), ("oracle4", "oracle1"), ("seed1", "open"),
                                 ("seed1", "loop"), ("teach1", "open"), ("teach1", "oracle1"), ("teach1", "loop"),
                                 ("teach4", "open"), ("teach4", "oracle4"), ("teach4", "loop"), ("teach4", "teach1"),
                                 ("defend", "monitor"), ("defend", "loop"), ("defend", "open"), ("teach-defend", "teach1"),
                                 ("teach-defend", "defend"), ("teach-defend", "loop"), ("teach-defend", "open"),
                                 ("route-tx", "monitor"),
                                 ("route-tx", "open"), ("route-tx", "loop"), ("route-ind", "open"), ("route-ind", "loop"),
                                 ("route-base", "open"), ("route-base", "loop"), ("route-tx", "route-ind"),
                                 ("route-tx", "route-base"), ("route-ind", "route-base"), ("loop", "open")]
             if a in conds and b in conds]
    print("| comparison | measure | difference | higher / tied / lower | sign test p |")
    print("|---|---|---|---|---|")
    for a, b in pairs:
        for key, name, src in (("rules", "rules followed, per rule", M), ("rules", "held-out rules", MH),
                               ("all", "all rules met", M), ("post", "all rules + tests", M), ("tests", "tests pass", M),
                               ("gen", "generated tokens / turn", M), ("policy_flops", "policy TFLOPs / turn", M)):
            diff = {u: src[a][u][key] - src[b][u][key] for u in complete
                    if not (math.isnan(src[a][u][key]) or math.isnan(src[b][u][key]))}
            if not diff:
                continue
            w, t, lo, p = sign_test(list(diff.values()))
            if key == "policy_flops":
                diff = {u: v / 1e12 for u, v in diff.items()}
            d = 0 if key == "gen" else 2
            print(f"| {LABEL[a]} − {LABEL[b]} | {name} | {fmt(boot(diff), d, True)} | {w} / {t} / {lo} | {p:.2g} |")

    print("\n## 3. Per rule (kept reply, share following the rule)\n")
    rules = sorted({rid for u in complete for c in conds for rid in M[c][u]["by_rule"]},
                   key=lambda r: (r in held, r))
    print("| rule | " + " | ".join(LABEL[c] for c in conds) + " |")
    print("|---|" + "---|" * len(conds))
    for rid in rules:
        cells = []
        for c in conds:
            v = [M[c][u]["by_rule"][rid] for u in complete if rid in M[c][u]["by_rule"]]
            cells.append(f"{st.mean(v):.2f} (n={len(v)})" if v else "–")
        mark = " (held out)" if rid in held else ""
        print(f"| {rid}{mark}: {BY_ID[rid].text[:48]} | " + " | ".join(cells) + " |")

    print("\n## 4. Routing: which rules each router sent to the top-up, and how often it was used\n")
    print("| chat | rules | cached table (inductive) | measured (transductive): rule cos/ratio → γ |")
    print("|---|---|---|---|")
    agree = tot = 0
    for u in complete:
        ri = next((r.get("route") for r in units.get(("route-ind", *u), []) if r["turn"] == 1), None)
        rt_row = next((r for r in units.get(("route-tx", *u), []) if r["turn"] == 1), None)
        rt = rt_row.get("route") if rt_row else None
        sens = rt_row.get("sensor", {}) if rt_row else {}
        rules_u = units[(conds[0], *u)][0]["draws"][0]["labels"].keys()
        for r in rules_u:
            if ri is not None and rt is not None:
                tot += 1
                agree += (r in ri) == (r in rt)
        tx = ", ".join(f"{r} {v['cos']:+.2f}/{v['ratio']:.2f}" + (f" → {rt[r]:g}" if rt and r in rt else "")
                       for r, v in sens.items())
        print(f"| {u[0]} | {', '.join(rules_u)} | {', '.join(f'{r}@{g:g}' for r, g in (ri or {}).items()) or '–'} | "
              f"{tx or '–'} |")
    if tot:
        print(f"\nThe two routers agree on {agree} of {tot} (chat, rule) decisions.")
    for c in ("route-ind", "route-tx"):
        if c not in conds:
            continue
        used = won = 0
        for u in complete:
            for r in units[(c, *u)]:
                used += r["cost"].get("topups", 0)
                src = kept(r)["source"]
                won += src.startswith("topup") or (src.startswith("repair of #") and
                                                   r["draws"][int(src.split("#")[1])]["source"].startswith("topup"))
        print(f"- {LABEL[c]}: {used} top-up draws; the kept reply came from a top-up draw in {won} turns.")

    print("\n## 5. Where the kept reply came from (routed strategies)\n")
    print("| strategy | first draw as is | first draw repaired | a redraw (plain) | a redraw with top-up | none met Post |")
    print("|---|---|---|---|---|---|")
    for c in ("route-base", "route-ind", "route-tx"):
        if c not in conds:
            continue
        cnt = defaultdict(int)
        n = 0
        for u in complete:
            for r in units[(c, *u)]:
                n += 1
                d = kept(r)
                ok = d["compliant"] and d["base_pass"]
                if not ok:
                    cnt["none"] += 1
                    continue
                src = d["source"]
                base_i = int(src.split("#")[1]) if src.startswith("repair of #") else r["kept"]
                first = base_i == 0
                base_src = r["draws"][base_i]["source"]
                if first:
                    cnt["first_repaired" if src.startswith("repair") else "first"] += 1
                else:
                    cnt["redraw_top" if base_src.startswith("topup") else "redraw"] += 1
        def f(k, cnt=cnt, n=n):
            return f"{cnt[k] / n:.2f}"
        print(f"| {LABEL[c]} | {f('first')} | {f('first_repaired')} | {f('redraw')} | {f('redraw_top')} | {f('none')} |")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
