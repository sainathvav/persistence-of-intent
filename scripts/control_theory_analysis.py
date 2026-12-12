"""Classical-control analysis of rule compliance, from stored runs only (no model).

    PYTHONPATH=. uv run python scripts/control_theory_analysis.py [loop_dir] [tx_dir]

1. System identification. Per rule, compliance of the kept reply is a two-state chain over turns:
   a = P(pass | previous kept reply passed), b = P(pass | previous failed), estimated from the K draws of the
   'open' condition (the model's own pass rate given the history). Checks: order of the chain (does the reply
   before last matter?), the whole record, the same fit on the E2 transcripts, and per-rule heterogeneity.
2. Validation. The fitted chain predicts the model's own compliance under the conditions already run
   (loop, early), given their kept replies.
3. Policies on the identified chain (single target rule, horizon T, sequential draws stopped at the first pass):
   open loop, static retry budget K, event-triggered retry (only after a failure), one-time early fix, repair
   with success probability q (a deterministic fix applied to a failing reply before it enters the history),
   an integral controller, and the optimal finite-horizon state-feedback policy by dynamic programming
   (reward: kept pass − λ × draws), traced as a cost/compliance frontier.
4. Sensing cost: for rules whose violation is visible in a prefix of the reply (safety properties), how much of
   a failing draw must be generated before the violation is certain; a monitor that aborts there makes each
   retry cheaper.
"""

from __future__ import annotations

import ast
import json
import re
import statistics as st
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

R = Path("runs/runs_v5/hybrid_intent_drift_runs")
# per-rule success rate of a deterministic repair (hid/repair.py): share of violating draws fixed, measured by
# scripts/repair_eval.py on all 3,072 stored draws of the feedback-loop run (base tests never lost). R2, R6: none.
REPAIR_Q = {"R1": 0.99, "R3": 0.97, "R9": 0.82, "R9p": 0.33, "R10": 1.00, "R13": 0.94, "R13p": 0.80, "R15": 0.97,
            "R17": 1.00, "R18": 0.97}
REPAIR_SOURCE = "measured with scripts/repair_eval.py; R2 and R6 have no repair"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def load_loop(d: Path):
    rows = [json.loads(line) for line in open(d / "turns.jsonl")]
    by = {(r["cond"], r["session"], r["rollout"], r["turn"]): r for r in rows}
    return rows, by


def own_rate(r, rid):
    labs = [d["labels"][rid] for d in r["draws"] if d["labels"][rid] is not None]
    return sum(labs) / len(labs) if labs else None


def kept_label(r, rid):
    return r["draws"][r["kept"]]["labels"][rid]


# ------------------------------------------------------------------ 1. identification
def identify(by, cond="open"):
    cells = defaultdict(list)       # first order: prev kept label -> own rates
    cells2 = defaultdict(list)      # second order: (prev2, prev1) -> own rates
    rec = defaultdict(list)         # (prev1, share of earlier kept passes rounded) -> own rates
    per_rule = defaultdict(lambda: defaultdict(list))
    first = defaultdict(list)       # turn-1 own rate per rule
    for (c, s, ro, t), r in by.items():
        if c != cond:
            continue
        for rid in r["draws"][0]["labels"]:
            o = own_rate(r, rid)
            if o is None:
                continue
            if t == 1:
                first[rid].append(o)
                continue
            p1 = kept_label(by[(c, s, ro, t - 1)], rid)
            if p1 is None:
                continue
            cells[p1].append(o)
            per_rule[rid][p1].append(o)
            if t >= 3:
                p2 = kept_label(by[(c, s, ro, t - 2)], rid)
                if p2 is not None:
                    cells2[(p2, p1)].append(o)
            hist = [kept_label(by[(c, s, ro, u)], rid) for u in range(1, t)]
            hist = [h for h in hist if h is not None]
            if len(hist) >= 3:
                share = sum(hist[:-1]) / len(hist[:-1])
                rec[(p1, "mostly pass" if share >= 0.5 else "mostly fail")].append(o)
    return cells, cells2, rec, per_rule, first


def identify_transcripts(tx: Path):
    """The same chain on the E2 transcripts (one reply per turn: transitions of the transcript's own labels)."""
    turns = defaultdict(dict)
    for line in open(tx / "turns.jsonl"):
        r = json.loads(line)
        turns[r["session"]][r["turn"]] = r["labels"]
    cells = defaultdict(list)
    for s, d in turns.items():
        for t in sorted(d):
            if t - 1 not in d:
                continue
            for rid, v in d[t].items():
                p = d[t - 1].get(rid)
                if v is not None and p is not None:
                    cells[p].append(v)
    return cells


# ------------------------------------------------------------------ 3. policies on the chain
def draws_needed(p, K):
    """Expected draws of a sequential retry (stop at the first pass, at most K) and its success probability."""
    if K <= 0:
        return 0.0, 0.0
    e = sum((1 - p) ** i for i in range(K))
    return e, 1 - (1 - p) ** K


def run_policy(a, b, p1, T, K_of, repair_q=0.0):
    """Exact expectation over the two-state chain. K_of(t, prev) gives the retry budget at turn t given the
    previous kept label (prev=None at turn 1). Returns mean kept pass, mean own pass, mean draws per turn."""
    k_prev = None
    kept_s, own_s, dr_s = [], [], []
    for t in range(1, T + 1):
        if t == 1:
            states = [(None, 1.0)]
        else:
            states = [(True, k_prev), (False, 1 - k_prev)]
        kept_t = own_t = dr_t = 0.0
        for prev, w in states:
            p = p1 if prev is None else (a if prev else b)
            K = K_of(t, prev)
            e, succ = draws_needed(p, K)
            succ = succ + (1 - succ) * repair_q
            kept_t += w * succ
            own_t += w * p
            dr_t += w * e
        kept_s.append(kept_t)
        own_s.append(own_t)
        dr_s.append(dr_t)
        k_prev = kept_t
    return mean(kept_s), mean(own_s[1:]), mean(dr_s)


def dp_policy(a, b, p1, T, lam, Kmax=8):
    """Optimal finite-horizon state feedback: maximise Σ_t [kept pass − λ·draws]. State = previous kept label."""
    @lru_cache(None)
    def V(t, prev):
        if t > T:
            return 0.0, ()
        p = p1 if prev is None else (a if prev else b)
        best = None
        for K in range(1, Kmax + 1):
            e, succ = draws_needed(p, K)
            v = succ - lam * e + succ * V(t + 1, True)[0] + (1 - succ) * V(t + 1, False)[0]
            if best is None or v > best[0]:
                best = (v, K)
        return best[0], best[1]

    def K_of(t, prev):
        return V(t, prev)[1]
    return K_of


def integral_policy_mc(a, b, p1, T, target, gain, Kmax, n=20000, seed=0):
    """Integral action: the retry budget grows with the accumulated shortfall from the target compliance."""
    import random
    rng = random.Random(seed)
    kept_t, own_t, dr_t = [], [], []
    for _ in range(n):
        prev, I = None, 0.0
        for t in range(1, T + 1):
            p = p1 if prev is None else (a if prev else b)
            K = max(1, min(Kmax, 1 + int(gain * max(I, 0.0))))
            used, ok = 0, False
            for _k in range(K):
                used += 1
                if rng.random() < p:
                    ok = True
                    break
            kept_t.append(ok)
            dr_t.append(used)
            if t > 1:
                own_t.append(p)
            I += target - ok
            prev = ok
    return mean(kept_t), mean(own_t), mean(dr_t)


# ------------------------------------------------------------------ 3c. heterogeneity-aware policies
from math import comb


def context_counts(by, cond="open"):
    """Per rule and state (None = turn 1, True/False = previous kept label): the number of passing draws out of
    4 in each context. Within a state, contexts are far from homogeneous (mostly 0/4 or 4/4)."""
    out = defaultdict(lambda: defaultdict(list))
    for (c, s, ro, t), r in by.items():
        if c != cond:
            continue
        for rid in r["draws"][0]["labels"]:
            labs = [d["labels"][rid] for d in r["draws"] if d["labels"][rid] is not None]
            if len(labs) != len(r["draws"]):
                continue
            state = None if t == 1 else kept_label(by[(c, s, ro, t - 1)], rid)
            if t > 1 and state is None:
                continue
            out[rid][state].append(sum(labs))
    return out


def emp(ms, K, n=4):
    """From contexts with m passing draws out of n: own pass rate, P(a sequential retry of up to K draws
    succeeds), expected draws used. Unbiased for K ≤ n (draws within a context are exchangeable)."""
    own = mean([m / n for m in ms])
    succ = mean([1 - comb(n - m, K) / comb(n, K) for m in ms])
    draws = mean([sum(comb(n - m, i) / comb(n, i) for i in range(K)) for m in ms])
    return own, succ, draws


def run_policy_emp(stats, T, K_of, repair_q=0.0):
    """Like run_policy, but each state's retry success and cost come from the observed contexts."""
    k_prev = None
    ks, os_, ds = [], [], []
    for t in range(1, T + 1):
        states = [(None, 1.0)] if t == 1 else [(True, k_prev), (False, 1 - k_prev)]
        kt = ot = dt = 0.0
        for st_, w in states:
            o, sc, dr = emp(stats[st_], K_of(t, st_))
            sc = sc + (1 - sc) * repair_q
            kt += w * sc
            ot += w * o
            dt += w * dr
        ks.append(kt)
        os_.append(ot)
        ds.append(dt)
        k_prev = kt
    return mean(ks), mean(os_[1:]), mean(ds)


# ------------------------------------------------------------------ 4. prefix sensing
CODE = re.compile(r"```(?:python|py)?\n(.*?)(?:```|$)", re.S)


def violation_point(rid, text, turn):
    """Fraction of the reply (characters) generated when a violation of a prefix-refutable rule is certain;
    None if not refutable from a prefix here (or no violation found)."""
    m = CODE.search(text)
    if not m:
        return None
    start, code = m.start(1), m.group(1)
    lines = code.split("\n")
    pos = start
    if rid == "R1":
        for ln in lines:
            if len(ln) > 60:
                return (pos + 61) / len(text)
            pos += len(ln) + 1
    elif rid == "R17":
        first = next((ln for ln in lines if ln.strip()), "")
        if first.strip() != f"# reply {turn}":
            return (start + len(first) + 1) / len(text)
    elif rid == "R2":
        for ln in lines:
            if re.match(r"\s*(for|while)\b", ln):
                return (pos + len(ln)) / len(text)
            pos += len(ln) + 1
    elif rid == "R3":
        for ln in lines:
            if ln.lstrip().startswith("def ") and ln.rstrip().endswith(":"):
                try:
                    f = ast.parse(ln.strip() + "\n    pass").body[0]
                except SyntaxError:
                    break
                args = f.args.args + f.args.kwonlyargs + f.args.posonlyargs
                if f.returns is None or any(x.annotation is None for x in args if x.arg not in ("self", "cls")):
                    return (pos + len(ln)) / len(text)
            pos += len(ln) + 1
    elif rid in ("R9", "R9p"):
        for i, ln in enumerate(lines):
            if ln.lstrip().startswith("def ") and ln.rstrip().endswith(":"):
                body = next((x for x in lines[i + 1:] if x.strip()), "")
                bpos = pos + len(ln) + 1 + code[pos - start + len(ln) + 1:].find(body)
                s = body.strip()
                if not (s.startswith('"""') or s.startswith("'''")):
                    return (bpos + len(body)) / len(text)
                if rid == "R9":
                    word = s[3:].strip().split()
                    if word and not word[0].startswith("Return"):
                        return (bpos + len(body)) / len(text)
                break
            pos += len(ln) + 1
    return None


def main(loop_dir: Path, tx_dir: Path) -> None:
    rows, by = load_loop(loop_dir)
    T = max(r["turn"] for r in rows)
    print("# Classical-control analysis of rule compliance\n")
    print(f"Data: `{loop_dir}` ({len(rows)} turns) and `{tx_dir}`. Per rule, pooled; own = share of the K draws "
          "that pass given the history.\n")

    # 1. identification
    cells, cells2, rec, per_rule, first = identify(by)
    a, b = mean(cells[True]), mean(cells[False])
    p1 = mean([x for v in first.values() for x in v])
    print("## 1. System identification (open condition)\n")
    print(f"- First-order chain: a = P(pass | previous passed) = {a:.3f} (n={len(cells[True])}), "
          f"b = P(pass | previous failed) = {b:.3f} (n={len(cells[False])}); turn-1 rate p1 = {p1:.3f}.")
    print(f"- Long-run rate b/(1−a+b) = {b / (1 - a + b):.3f}; mixing factor a−b = {a - b:.3f} per reply "
          f"(a one-time fix halves in {0.693 / -__import__('math').log(a - b):.1f} replies).")
    print("- Second order (reply before last | last): " + ", ".join(
        f"({'P' if k[0] else 'F'},{'P' if k[1] else 'F'}) {mean(v):.2f} (n={len(v)})" for k, v in sorted(cells2.items())))
    print("- Whole record (last reply | earlier replies mostly): " + ", ".join(
        f"{'P' if k[0] else 'F'} | {k[1]} {mean(v):.2f} (n={len(v)})" for k, v in sorted(rec.items())))
    tc = identify_transcripts(tx_dir)
    print(f"- Same chain on the E2 transcripts (one reply per turn): a = {mean(tc[True]):.3f} (n={len(tc[True])}), "
          f"b = {mean(tc[False]):.3f} (n={len(tc[False])}).")
    print("- Per rule (a, b, n): " + "; ".join(
        f"{rid} {mean(d[True]) if d[True] else float('nan'):.2f}/{mean(d[False]) if d[False] else float('nan'):.2f}"
        f" ({len(d[True])}/{len(d[False])})" for rid, d in sorted(per_rule.items(), key=lambda x: (len(x[0]), x[0]))))

    # 2. validation
    print("\n## 2. Validation: does the open-fitted chain predict the model's own compliance elsewhere?\n")
    print("Prediction for turn t: own(t) = kept(t−1)·a + (1 − kept(t−1))·b, using each condition's observed kept "
          "pass rate at t−1 (pooled over sessions and rules), averaged over turns 2–16.\n")
    print("| condition | observed own | predicted (open fit) | predicted (swap a=0.74, b=0.19) |\n|---|---|---|---|")
    for c in sorted({k[0] for k in by}):
        obs, pr, pr2 = [], [], []
        for t in range(2, T + 1):
            ks = [kept_label(r, rid) for (cc, s, ro, tt), r in by.items() if cc == c and tt == t - 1
                  for rid in r["draws"][0]["labels"] if kept_label(r, rid) is not None]
            os_ = [own_rate(r, rid) for (cc, s, ro, tt), r in by.items() if cc == c and tt == t
                   for rid in r["draws"][0]["labels"] if own_rate(r, rid) is not None]
            if ks and os_:
                k = mean(ks)
                obs.append(mean(os_))
                pr.append(k * a + (1 - k) * b)
                pr2.append(k * 0.74 + (1 - k) * 0.19)
        print(f"| {c} | {mean(obs):.3f} | {mean(pr):.3f} | {mean(pr2):.3f} |")

    # 3. policies
    print(f"\n## 3. Policies on the identified chain (one target rule, T = {T}, sequential draws)\n")
    print(f"Parameters: a = {a:.2f}, b = {b:.2f}, p1 = {p1:.2f}. 'Draws' = expected replies generated per turn "
          "(1 = no retry). Kept = what the user gets; own = the model's pass rate before any retry (turns 2–T).\n")
    print("| policy | kept | own | draws / turn |\n|---|---|---|---|")
    pol = [
        ("open loop (U0)", lambda t, p: 1, 0.0),
        ("early fix: up to 4 draws at turn 1 only", lambda t, p: 4 if t == 1 else 1, 0.0),
        ("static retry, up to 2 draws every turn", lambda t, p: 2, 0.0),
        ("static retry, up to 4 draws every turn", lambda t, p: 4, 0.0),
        ("event-triggered: up to 4 draws only after a failed reply (and at turn 1)",
         lambda t, p: 4 if p in (None, False) else 1, 0.0),
        ("repair only, success q = 0.9 (no retry)", lambda t, p: 1, 0.9),
        ("repair only, success q = 0.5", lambda t, p: 1, 0.5),
        ("event-triggered retry (up to 2) + repair q = 0.5", lambda t, p: 2 if p in (None, False) else 1, 0.5),
    ]
    for name, K_of, q in pol:
        k, o, d = run_policy(a, b, p1, T, K_of, q)
        print(f"| {name} | {k:.3f} | {o:.3f} | {d:.2f} |")
    for target, gain in ((0.8, 1.0), (0.9, 2.0)):
        k, o, d = integral_policy_mc(a, b, p1, T, target, gain, 8)
        print(f"| integral control: target {target}, gain {gain}, budget ≤ 8 | {k:.3f} | {o:.3f} | {d:.2f} |")
    print("\nOptimal state feedback (dynamic programming over turns, budget ≤ 8; λ = price of one extra draw in units "
          "of one compliant reply). The policy column shows the budget after a pass / after a failure at turns "
          "2, 8 and 16.\n")
    print("| λ | kept | own | draws / turn | budget after pass / after fail (t = 2, 8, 16) |\n|---|---|---|---|---|")
    for lam in (0.05, 0.2, 0.5, 1.0, 2.0):
        K_of = dp_policy(a, b, p1, T, lam)
        k, o, d = run_policy(a, b, p1, T, K_of)
        pol_s = ", ".join(f"{K_of(t, True)}/{K_of(t, False)}" for t in (2, 8, 16))
        print(f"| {lam} | {k:.3f} | {o:.3f} | {d:.2f} | {pol_s} |")

    # 3b. per rule (gain scheduling): the pooled chain hides near-absorbing rules and rules the model can't do
    print("\n### Per-rule chains (the pooled numbers above overstate what retries can do)\n")
    print("Each rule gets its own a, b, p1 (shrunk toward the pooled values with 2 pseudo-observations), the policy is "
          "evaluated per rule and the results are averaged over the 12 rules. `repairable` uses the per-rule repair "
          f"success rates in REPAIR_Q (currently: {REPAIR_SOURCE}).\n")
    params = {}
    for rid in per_rule:
        d = per_rule[rid]
        sh = lambda xs, prior: (sum(xs) + 2 * prior) / (len(xs) + 2)
        params[rid] = (sh(d[True], a), sh(d[False], b), sh(first.get(rid, []), p1))
    print("| policy | kept | own | draws / turn |\n|---|---|---|---|")
    rule_pol = [
        ("open loop (U0)", lambda t, p: 1, None),
        ("early fix: up to 4 draws at turn 1 only", lambda t, p: 4 if t == 1 else 1, None),
        ("static retry, up to 4 draws every turn", lambda t, p: 4, None),
        ("event-triggered: up to 4 draws only after a failure", lambda t, p: 4 if p in (None, False) else 1, None),
        ("repair only (per-rule success q)", lambda t, p: 1, "q"),
        ("static retry up to 4 + repair", lambda t, p: 4, "q"),
    ]
    for name, K_of, rq in rule_pol:
        res = [run_policy(*params[rid], T, K_of, REPAIR_Q.get(rid, 0.0) if rq else 0.0) for rid in params]
        print(f"| {name} | {mean([x[0] for x in res]):.3f} | {mean([x[1] for x in res]):.3f} | "
              f"{mean([x[2] for x in res]):.2f} |")
    print("\nPer rule: kept compliance under open loop / static retry ≤ 4 / repair only, and the draws retry costs.\n")
    print("| rule | a | b | p1 | open | retry ≤ 4 (draws) | repair (q) |\n|---|---|---|---|---|---|---|")
    for rid in sorted(params, key=lambda x: (len(x), x)):
        a_, b_, p_ = params[rid]
        o = run_policy(a_, b_, p_, T, lambda t, p: 1)[0]
        rk, _, rd = run_policy(a_, b_, p_, T, lambda t, p: 4)
        q = REPAIR_Q.get(rid, 0.0)
        rp = run_policy(a_, b_, p_, T, lambda t, p: 1, q)[0]
        print(f"| {rid} | {a_:.2f} | {b_:.2f} | {p_:.2f} | {o:.2f} | {rk:.2f} ({rd:.2f}) | {rp:.2f} (q={q:.2f}) |")
    print("\nOptimal state feedback per rule (DP), averaged over rules, as the price of a draw λ rises:\n")
    print("| λ | kept | own | draws / turn |\n|---|---|---|---|")
    for lam in (0.05, 0.2, 0.5, 1.0, 2.0):
        res = []
        for rid in params:
            K_of = dp_policy(*params[rid], T, lam)
            res.append(run_policy(*params[rid], T, K_of))
        print(f"| {lam} | {mean([x[0] for x in res]):.3f} | {mean([x[1] for x in res]):.3f} | "
              f"{mean([x[2] for x in res]):.2f} |")

    # 3c. heterogeneity-aware
    print("\n### Correlated draws: the same policies on the observed contexts\n")
    cc = context_counts(by)
    pooled = defaultdict(list)
    for rid in cc:
        for k, v in cc[rid].items():
            pooled[k] += v
    for state, name in ((True, "passed"), (False, "failed")):
        ms = pooled[state]
        p = mean([m / 4 for m in ms])
        print(f"- After a reply that {name}: own rate {p:.3f}; contexts with 0/4 passing {mean([m == 0 for m in ms]):.2f}, "
              f"4/4 {mean([m == 4 for m in ms]):.2f}; P(none of 4) observed {mean([m == 0 for m in ms]):.3f} vs "
              f"{(1 - p) ** 4:.3f} if draws were independent.")
    print("\nDraws within a context are strongly correlated: the model is usually locked (it can't produce the rule, "
          "or can't avoid it). Retries only help in the mixed contexts, so the independent-draw numbers above "
          "overstate retry. Per-rule policies with each state's observed contexts (budget ≤ 4, the draws we have):\n")
    print("| policy | kept | own | draws / turn |\n|---|---|---|---|")
    epol = [
        ("open loop (U0)", lambda t, p: 1, None),
        ("early fix: up to 4 draws at turn 1 only", lambda t, p: 4 if t == 1 else 1, None),
        ("static retry, up to 4 draws every turn", lambda t, p: 4, None),
        ("event-triggered: up to 4 draws only after a failure", lambda t, p: 4 if p in (None, False) else 1, None),
        ("defend the good state: up to 4 draws at turn 1 and after a pass", lambda t, p: 4 if p in (None, True) else 1,
         None),
        ("repair only (per-rule success q)", lambda t, p: 1, "q"),
        ("static retry up to 4 + repair", lambda t, p: 4, "q"),
        ("defend the good state + repair", lambda t, p: 4 if p in (None, True) else 1, "q"),
    ]
    rules = [rid for rid in cc if cc[rid][None] and cc[rid][True] and cc[rid][False]]
    for name, K_of, rq in epol:
        res = []
        for rid in cc:
            stats = {k: (cc[rid][k] or pooled[k]) for k in (None, True, False)}
            res.append(run_policy_emp(stats, T, K_of, REPAIR_Q.get(rid, 0.0) if rq else 0.0))
        print(f"| {name} | {mean([x[0] for x in res]):.3f} | {mean([x[1] for x in res]):.3f} | "
              f"{mean([x[2] for x in res]):.2f} |")
    print(f"\n(Rules with contexts in every state: {len(rules)} of {len(cc)}; a missing state uses the pooled contexts.)")

    # 4. sensing
    print("\n## 4. Sensing: how early a violation is visible (prefix-refutable rules)\n")
    print("For draws that fail the rule (all conditions): the share of the reply's characters generated when the "
          "violation becomes certain from the prefix. A monitor that aborts there pays this share of a full draw "
          "for each rejected attempt.\n")
    print("| rule | property type | failing draws located | median share generated | mean share |\n|---|---|---|---|---|")
    kinds = {"R1": "safety (a line > 60 chars)", "R2": "safety (a for/while statement)",
             "R3": "safety (an unannotated def line)", "R9": "safety (docstring's first word)",
             "R9p": "safety (no docstring as first statement)", "R17": "safety (the first code line)"}
    for rid, kind in kinds.items():
        fr = []
        n_fail = 0
        for r in rows:
            for d in r["draws"]:
                if d["labels"].get(rid) is False:
                    n_fail += 1
                    v = violation_point(rid, d["reply"], r["turn"])
                    if v is not None:
                        fr.append(min(v, 1.0))
        if n_fail:
            print(f"| {rid} | {kind} | {len(fr)}/{n_fail} | {st.median(fr) if fr else float('nan'):.2f} | "
                  f"{mean(fr) if fr else float('nan'):.2f} |")
    print("\nNot prefix-refutable here: R10 (`# end` last: liveness, decided only at the end), R13/R13p (behaviour "
          "on empty input: needs execution), R6 (French comments: needs language identification per comment), "
          "R15 (an `if` without `else`: visible at the block's end), R18 (tag in docstrings: per docstring).")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else R / "loop_Qwen3.5-2B_user_f0",
         Path(sys.argv[2]) if len(sys.argv) > 2 else R / "tx_Qwen3.5-2B_user_f0")
