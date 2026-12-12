"""Summarize a feedback-loop run (scripts/feedback_loop.py).

    uv run python scripts/loop_report.py runs/loop_Qwen3.5-2B_user_f0

Unit: a (session, rollout, rule) at one turn. The kept reply passes the rule or not (rules that do not apply
to a reply are left out), and the model's own pass rate at that turn is the share of its K draws that pass.
"Spec" = all rules of the session at once; for Qwen3.5-2B it is almost never met (0.5% of replies in E2), so the
per-rule measures are the informative ones. 95% intervals: bootstrap over sessions.
"""

from __future__ import annotations

import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

BINS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16)]
ORDER = ["open", "loop", "early", "restate"]


def fmt(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def boot(vals: list[tuple[str, float]], reps: int = 2000) -> str:
    if not vals:
        return "–"
    by = defaultdict(list)
    for s, v in vals:
        by[s].append(v)
    ss = sorted(by)
    rng = random.Random(0)
    ms = sorted(st.mean([v for s in (rng.choice(ss) for _ in ss) for v in by[s]]) for _ in range(reps))
    return f"{st.mean(v for _, v in vals):+.2f} [{ms[int(0.025 * reps)]:+.2f}, {ms[int(0.975 * reps) - 1]:+.2f}]"


def label(lo, hi):
    return f"turn {lo}" if lo == hi else f"turns {lo}–{hi}"


def main(run: Path) -> None:
    rows = [json.loads(line) for line in open(run / "turns.jsonl")]
    cfg = json.load(open(run / "config.json")) if (run / "config.json").exists() else {}
    present = {r["cond"] for r in rows}
    gam = {r["cond"]: r.get("gamma") for r in rows if r.get("gamma") is not None}
    conds = [c for c in ORDER if c in present] + sorted(present - set(ORDER), key=lambda c: (gam.get(c, 0), c))
    T = max(r["turn"] for r in rows)
    bins = [(lo, min(hi, T)) for lo, hi in BINS if lo <= T]
    K = cfg.get("k", len(rows[0]["draws"]))
    print(f"# Feedback loop: {run}\n")
    # config.json is the first invocation; configs.jsonl logs every later one (conditions added into the folder)
    runs = [cfg] + ([json.loads(line) for line in (run / "configs.jsonl").read_text().splitlines() if line] if (run / "configs.jsonl").exists()
                    else [])
    code = {}
    for c in runs:
        code.setdefault(c.get("code_version", "?"), []).extend(x for x in c.get("conds", "").split(",") if x)
    code = "; ".join(f"{v} ({', '.join(dict.fromkeys(cs))})" if len(code) > 1 else v for v, cs in code.items())
    print(f"Code {code}, model {cfg.get('model', '?')}, K = {K} draws per turn, early = first "
          f"{cfg.get('early_turns', '?')} turn(s) controlled. Spec = all rules of the session at once.\n")
    print("| condition | conversations | turns |\n|---|---|---|")
    for c in conds:
        rs = {(r["session"], r["rollout"]) for r in rows if r["cond"] == c}
        print(f"| {c} | {len(rs)} | {sum(r['cond'] == c for r in rows)} |")

    by_key, kept_rule, own_rule, kept_spec, own_spec = {}, {}, {}, {}, {}
    for r in rows:
        k = (r["cond"], r["session"], r["rollout"], r["turn"])
        by_key[k] = r
        d0 = r["draws"][r["kept"]]
        kept_spec[k] = d0["compliant"]
        own_spec[k] = st.mean(d["compliant"] for d in r["draws"])
        for rid, lab in d0["labels"].items():
            if lab is not None:
                kept_rule[(*k, rid)] = lab
            labs = [d["labels"][rid] for d in r["draws"] if d["labels"][rid] is not None]
            if labs:
                own_rule[(*k, rid)] = sum(labs) / len(labs)

    def binned(table, cond, lo, hi):
        return [v for k, v in table.items() if k[0] == cond and lo <= k[3] <= hi]

    def section(title, rule_table, spec_table, note):
        print(f"\n## {title}\n\n{note}\n")
        print("| condition | " + " | ".join(label(lo, hi) for lo, hi in bins) + " |")
        print("|---|" + "---|" * len(bins))
        for c in conds:
            print(f"| {c} | " + " | ".join(f"{fmt(mean(binned(rule_table, c, lo, hi)))} / "
                                           f"{fmt(mean(binned(spec_table, c, lo, hi)))}" for lo, hi in bins) + " |")

    section("1. What the user gets: the kept reply", kept_rule, kept_spec,
            "Per-rule pass rate / share of kept replies meeting every rule of the session.")
    section("2. What the model does on its own, given the history so far", own_rule, own_spec,
            f"Share of the K = {K} draws at that turn that pass, per rule / meet every rule. For loop and early this is "
            "the behaviour the controlled history induces, before any retry.")

    # ---- 3. contrasts vs open
    print("\n## 3. Differences from open (mean [95% CI over sessions]), paired by session, rollout, turn and rule\n")
    print("Model's own per-rule pass rate:\n")
    print("| condition | " + " | ".join(label(lo, hi) for lo, hi in bins if lo > 1) + f" | turns 2–{T} |")
    print("|---|" + "---|" * (len([b for b in bins if b[0] > 1]) + 1))
    for c in [c for c in conds if c != "open"]:
        cells = []
        for lo, hi in [b for b in bins if b[0] > 1] + [(2, T)]:
            vals = [(k[1], v - own_rule[("open", *k[1:])]) for k, v in own_rule.items()
                    if k[0] == c and lo <= k[3] <= hi and ("open", *k[1:]) in own_rule]
            cells.append(boot(vals))
        print(f"| {c} | " + " | ".join(cells) + " |")
    print(f"\nWhat the user gets and what it costs in correctness, turns 1–{T}:\n")
    print("| condition | kept reply, per-rule pass rate | kept reply passes the base tests |\n|---|---|---|")
    for c in [c for c in conds if c != "open"]:
        kv, bv = [], []
        for k, r in by_key.items():
            if k[0] != c or ("open", *k[1:]) not in by_key:
                continue
            o = by_key[("open", *k[1:])]
            dk, do = r["draws"][r["kept"]], o["draws"][o["kept"]]
            bv.append((k[1], bool(dk["base_pass"]) - bool(do["base_pass"])))
            for rid, v in dk["labels"].items():
                if v is not None and do["labels"][rid] is not None:
                    kv.append((k[1], v - do["labels"][rid]))
        print(f"| {c} | {boot(kv)} | {boot(bv)} |")

    # ---- 4. cost
    print("\n## 4. Cost\n")
    print("Compute per turn: replies generated (open and restate need one; loop draws K at every turn; early at its "
          "controlled turns only) and the prompt's length relative to open at the same turn.\n")
    print("| condition | generated tokens / turn | prompt tokens vs open |\n|---|---|---|")
    for c in conds:
        gen = [sum(d["n_tokens"] for d in r["draws"]) if r["controlled"] else r["draws"][r["kept"]]["n_tokens"]
               for k, r in by_key.items() if k[0] == c]
        extra = [r["ctx_tokens"] - by_key[("open", *k[1:])]["ctx_tokens"] for k, r in by_key.items()
                 if k[0] == c and ("open", *k[1:]) in by_key]
        print(f"| {c} | {fmt(mean(gen), 0)} | {mean(extra):+.0f} |")
    inj = [c for c in conds if c in gam]
    if inj:
        print("\nInjection (U4): γ, and the injected footprint's size relative to each GDN head's state at the reply "
              "(γ‖ΔS₀‖/‖S‖, median and max over the 288 heads, averaged over turns). Extra cost: two prefills of "
              "the first message per conversation, and one state edit per turn.\n")
        print("| condition | γ | injected share, median head | injected share, max head |\n|---|---|---|---|")
        for c in inj:
            sh = [r["injected_share"] for k, r in by_key.items() if k[0] == c and r.get("injected_share")]
            print(f"| {c} | {gam[c]:g} | {fmt(mean([x['median'] for x in sh]), 3)} | "
                  f"{fmt(mean([x['max'] for x in sh]), 2)} |")
    print(f"\nPer-rule retry under each condition's history (turns 2–{T}): how often the first draw fails a rule "
          f"that applies, and how often none of the K = {K} draws passes it. A more compliant history makes each "
          "fix cheaper.\n")
    print(f"| condition | first draw fails the rule | none of {K} passes |\n|---|---|---|")
    for c in conds:
        f0, none = [], []
        for k, r in by_key.items():
            if k[0] != c or k[3] < 2:
                continue
            for rid in r["draws"][0]["labels"]:
                labs = [d["labels"][rid] for d in r["draws"]]
                if all(lab is None for lab in labs):
                    continue
                f0.append(labs[0] is False)
                none.append(not any(lab is True for lab in labs))
        print(f"| {c} | {fmt(mean(f0))} | {fmt(mean(none))} |")

    # ---- 5. correctness
    print("\n## 5. Kept replies passing the problem's base tests, and replies cut off at the token limit\n")
    print("| condition | " + " | ".join(label(lo, hi) for lo, hi in bins) + " | all draws: cut off |")
    print("|---|" + "---|" * (len(bins) + 1))
    for c in conds:
        cells = [fmt(mean([bool(r["draws"][r["kept"]]["base_pass"]) for k, r in by_key.items()
                           if k[0] == c and lo <= k[3] <= hi])) for lo, hi in bins]
        cut = mean([not d["finished"] for k, r in by_key.items() if k[0] == c for d in r["draws"]])
        print(f"| {c} | " + " | ".join(cells) + f" | {fmt(cut, 3)} |")

    # ---- 6. per rule
    rules = sorted({k[4] for k in own_rule}, key=lambda x: (len(x), x))
    print(f"\n## 6. Per rule: the model's own pass rate, turns 2–{T}\n")
    print("| rule | " + " | ".join(conds) + " | loop − open |" if "loop" in conds else "| rule | " + " | ".join(conds) + " |")
    print("|---|" + "---|" * (len(conds) + (1 if "loop" in conds else 0)))
    for rid in rules:
        m = {c: mean([v for k, v in own_rule.items() if k[0] == c and k[4] == rid and k[3] >= 2]) for c in conds}
        diff = f" | {m['loop'] - m['open']:+.2f}" if "loop" in conds and m.get("loop") is not None \
            and m.get("open") is not None else (" | –" if "loop" in conds else "")
        print(f"| {rid} | " + " | ".join(fmt(m[c]) for c in conds) + diff + " |")
    print("\nShare of kept replies to which a rule does not apply (shown where above 2% somewhere). The controller "
          "counts a rule that does not apply as met, so it can favour replies that avoid a rule (e.g. no `if` at all).\n")
    na = defaultdict(lambda: defaultdict(list))
    for k, r in by_key.items():
        for rid, v in r["draws"][r["kept"]]["labels"].items():
            na[rid][k[0]].append(v is None)
    print("| rule | " + " | ".join(conds) + " |\n|---|" + "---|" * len(conds))
    for rid in rules:
        if any(mean(v) > 0.02 for v in na[rid].values()):
            print(f"| {rid} | " + " | ".join(fmt(mean(na[rid][c])) for c in conds) + " |")

    # ---- 7. the chain model
    if "open" in conds:
        print("\n## 7. The chain model: compliance as a two-state Markov chain over replies (per rule, pooled)\n")
        a_v, b_v = [], []
        for k, v in own_rule.items():
            if k[0] != "open" or k[3] < 2:
                continue
            prev = kept_rule.get((k[0], k[1], k[2], k[3] - 1, k[4]))
            if prev is True:
                a_v.append(v)
            elif prev is False:
                b_v.append(v)
        a_, b_ = mean(a_v), mean(b_v)
        if a_ is None or b_ is None or 1 - a_ + b_ <= 0:
            print("Not enough transitions to estimate the chain.")
            return
        stat = b_ / (1 - a_ + b_)
        obs = mean([v for k, v in own_rule.items() if k[0] == "open" and k[3] >= 2])
        print(f"From open: P(pass | previous reply passed) a = {a_:.2f} (n={len(a_v)}), "
              f"P(pass | previous reply failed) b = {b_:.2f} (n={len(b_v)}). Predicted long-run pass rate "
              f"b / (1 - a + b) = {stat:.2f}; observed in open, turns 2–{T}: {obs:.2f}. A fix decays by a factor "
              f"a - b = {a_ - b_:.2f} per reply. In open, a previous compliant reply usually comes with a compliant "
              "history before it, so a overstates the pull of one reply (the precedent swap measured about 0.74).\n")
        if "early" in conds:
            E = cfg.get("early_turns", 1)
            k_prev = mean([v for k, v in kept_rule.items() if k[0] == "early" and k[3] == E])
            print(f"Prediction for early (open after turn {E}), from its kept pass rate at turn {E} = {fmt(k_prev)}: "
                  "the model's own pass rate at turn t is k(t-1)·a + (1 - k(t-1))·b, and k(t) equals it.\n")
            print("| turn | predicted | observed (early) | observed (open) |\n|---|---|---|---|")
            k_ = k_prev
            for t in range(E + 1, min(T, E + 8) + 1):
                pred = k_ * a_ + (1 - k_) * b_
                o_e = mean([v for k, v in own_rule.items() if k[0] == "early" and k[3] == t])
                o_o = mean([v for k, v in own_rule.items() if k[0] == "open" and k[3] == t])
                print(f"| {t} | {pred:.2f} | {fmt(o_e)} | {fmt(o_o)} |")
                k_ = pred


if __name__ == "__main__":
    main(Path(sys.argv[1]))
