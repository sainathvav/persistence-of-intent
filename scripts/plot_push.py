"""Figures for the push analysis (scripts/push_analysis.py), in the style of scripts/plot_persistence.py.

    PYTHONPATH=. uv run --with matplotlib python scripts/plot_push.py [push_dir] [out_dir]

push_dir defaults to runs/runs_v8/hybrid_intent_drift_runs/push_Qwen3.5-2B_user_f0; figures go to out_dir
(default figures/) as PNG and PDF. Pushes use the ordinary-reply pool (replies written without a top-up) unless a
panel says otherwise; intervals are 95% bootstraps over chats.

  fig7_push_per_rule        how hard each rule's own trace pushes toward it (×1, ×2, ×4) vs the rule's line, and the
                            strength that matches the line (γ_match)
  fig8_push_activations     per layer: does a top-up move the residual stream the way the rule's line does?
  fig9_push_by_turn         push by probe turn (rule's line vs own trace ×1), and the rule's trace in the DeltaNet
                            state now vs the trace a top-up adds
  fig10_push_correctness    why correctness drops: the top-up favours the replies top-up runs wrote, not wrong code
                            among ordinary replies
"""

from __future__ import annotations

import math
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_persistence as pp
import push_report as pr

plt = pp.plt
INK, INK2, MUTED, SURFACE = pp.INK, pp.INK2, pp.MUTED, pp.SURFACE
BLUE, ORANGE, DOSE = pp.BLUE, pp.ORANGE, pp.DOSE
# E1 fading-memory share at the first reply (Colab placement run, rules in the first user message)
SHARE = {"R6": 0.88, "R1": 0.71, "R2": 0.35, "R3": 0.32, "R9p": 0.28, "R15": 0.26, "R18": 0.18, "R17": 0.15,
         "R9": 0.11, "R13": 0.08, "R13p": 0.06, "R10": 0.03}
NAME = {"R6": "Comments in French", "R1": "Lines ≤ 60 characters", "R2": "No for/while loops",
        "R3": "Type annotations", "R9p": "Docstring in every function", "R15": "Every if has an else",
        "R18": "Project tag in docstrings", "R17": "First line # reply N", "R9": "Docstring starts “Return”",
        "R13": "Empty input: raise ValueError", "R13p": "Empty input: return None", "R10": "Last line # end"}
RULES = sorted(SHARE, key=lambda r: -SHARE[r])
G = [1.0, 2.0, 4.0]
B = 2000


def label(r):
    return f"{NAME[r]} ({SHARE[r]:.2f})"


def per_chat(recs, rid, ctx, ref):
    per = defaultdict(list)
    for rec in recs:
        if rid in rec["rules"]:
            v = pr.push(rec, rid, ctx, ref)
            if v is not None:
                per[rec["session"]].append(v)
    return per


def gamma_match(recs, rid):
    """(γ_match, lo, hi, slope, line) as in push_report §4b; γ = inf when the own trace does not push."""
    per = defaultdict(lambda: defaultdict(list))
    for rec in recs:
        if rid not in rec["rules"]:
            continue
        v = pr.push(rec, rid, "F", f"A:{rid}")
        if v is not None:
            per[rec["session"]]["line"].append(v)
        for g in G:
            v = pr.push(rec, rid, f"own:{rid}@{g:g}", "F")
            if v is not None:
                per[rec["session"]][g].append(v)
    sess = [c for c in per if per[c]["line"] and any(per[c][g] for g in G)]

    def one(ss):
        line = [x for c in ss for x in per[c]["line"]]
        num = sum(g * x for c in ss for g in G for x in per[c][g])
        den = sum(g * g * len(per[c][g]) for c in ss for g in G)
        slope = num / den if den else math.nan
        return (st.mean(line) / slope if line and slope > 0 else math.inf), slope, (st.mean(line) if line else math.nan)

    if not sess:
        return math.nan, math.nan, math.nan, math.nan, math.nan
    gm, slope, line = one(sess)
    rng = random.Random(0)
    bs = sorted(one([rng.choice(sess) for _ in sess])[0] for _ in range(B))
    return gm, bs[int(0.025 * B)], bs[int(0.975 * B) - 1], slope, line


# ---------------------------------------------------------------- figure 7: which rules a top-up can push
def fig7(recs, out):
    pr.KEEP["ordinary"] = True
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.4), sharey=True, gridspec_kw={"wspace": 0.06,
                                                                                    "width_ratios": [1.5, 1]})
    ys = list(range(len(RULES)))[::-1]
    series = [("the rule's own line (scale)", "F", "A:{r}", INK2, "D", 0.27)] + \
             [(f"its own trace, top-up ×{g:g}", f"own:{{r}}@{g:g}", "F", DOSE[g], "o", 0.09 - 0.12 * k)
              for k, g in enumerate(G)]
    for name, c, ref, col, mk, off in series:
        xs, lo, hi, yy = [], [], [], []
        for y, r in zip(ys, RULES):
            e, l_, h_, n = pr.boot(per_chat(recs, r, c.format(r=r), ref.format(r=r)))
            if n:
                xs.append(e), lo.append(e - l_), hi.append(h_ - e), yy.append(y + off)
        a1.errorbar(xs, yy, xerr=[lo, hi], fmt=mk, color=col, ms=6, capsize=0, elinewidth=1.2,
                    markeredgecolor=SURFACE, markeredgewidth=0.8, label=name)
    a1.axvline(0, color=INK2, lw=1)
    a1.set_yticks(ys, [label(r) for r in RULES])
    a1.grid(axis="y", visible=False)
    a1.set_xlabel("push toward following the rule (bits)")
    a1.set_title("A. How hard a rule's own trace pushes toward it")
    a1.legend(loc="lower right", fontsize=8.5)
    for y, r in zip(ys, RULES):
        gm, lo, hi, slope, line = gamma_match(recs, r)
        if math.isnan(slope) or slope <= 0.15:
            a2.annotate("no push from its own trace", (0.55, y), va="center", fontsize=8.5, color=INK2)
            continue
        if line < 1:
            a2.annotate("the rule's own line barely pushes (< 1 bit)", (0.55, y), va="center", fontsize=8.5,
                        color=INK2)
            continue
        hi_p = min(hi, 200)
        a2.plot([max(lo, 0.5), hi_p], [y, y], color=DOSE[2.0], lw=1.4)
        a2.plot([gm], [y], "o", color=DOSE[2.0], ms=7, markeredgecolor=SURFACE, markeredgewidth=0.8)
        txt = f"{gm:.1f}" + (" (interval unbounded above)" if math.isinf(hi) else "")
        a2.annotate(txt, (min(gm, 150), y), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8,
                    color=INK2)
    a2.set_xscale("log")
    a2.set_xlim(0.5, 200)
    a2.set_xticks([0.5, 1, 2, 4, 10, 30, 100], ["0.5", "1", "2", "4", "10", "30", "100"])
    a2.axvspan(0.5, 1, color=DOSE[0.5], alpha=0.15, lw=0)
    a2.grid(axis="y", visible=False)
    a2.set_xlabel("top-up strength γ at which it pushes as hard as the rule's line")
    a2.set_title("B. Strength needed (γ_match)")
    fig.text(0.0, -0.05, "Qwen3.5-2B, 12 chats × probe turns 1, 2, 4, 8, 16, teacher-forced on stored replies written "
             "without a top-up. Push = how much the context raises the cost (bits) of replies breaking the rule over "
             "replies following it.\nIn brackets: the rule's fading-memory share at the first reply (E1). Bars: 95% "
             "bootstrap over chats. Shaded in B: ×0.5–×1, the strengths at which generation still mostly wrote working code (at ×2 only 22% of "
             "replies passed their tests).", fontsize=8,
             color=INK2)
    pp.save(fig, out, "fig7_push_per_rule")


# ---------------------------------------------------------------- figure 8: activations
def fig8(recs, out):
    nl = len(recs[0]["cos"]["all@1"][recs[0]["rules"][0]])
    layers = list(range(1, nl + 1))

    def series(pairs, key):
        per_layer = [[] for _ in range(nl)]
        by_chat = [defaultdict(list) for _ in range(nl)]
        for rec, e, r in pairs:
            vals = rec[key][e][r]
            for i, v in enumerate(vals):
                if not math.isnan(v):
                    per_layer[i].append(v)
                    by_chat[i][rec["session"]].append(v)
        if key == "ratio":
            return [st.median(x) for x in per_layer], None
        cis = [pr.boot(d) for d in by_chat]
        return [st.mean(x) for x in per_layer], ([c[1] for c in cis], [c[2] for c in cis])

    F_, E_ = set(pr.FADING), set(pr.EXACT)
    groups = [
        ("own trace ×1 vs its own rule: fading-memory rules", BLUE, "-", "o",
         [(rec, f"own:{r}@1", r) for rec in recs for r in rec["rules"] if r in F_]),
        ("own trace ×1 vs its own rule: exact-text rules", ORANGE, "-", "s",
         [(rec, f"own:{r}@1", r) for rec in recs for r in rec["rules"] if r in E_]),
        ("own trace ×1 vs another rule of the chat", MUTED, "--", "^",
         [(rec, f"own:{r}@1", r2) for rec in recs for r in rec["rules"] for r2 in rec["rules"] if r2 != r]),
        ("all-rules top-up ×1 vs each rule of the chat", DOSE[2.0], "-", "v",
         [(rec, "all@1", r) for rec in recs for r in rec["rules"]]),
        ("random edit (same size as all-rules ×1)", INK, ":", "x",
         [(rec, "rand@1", r) for rec in recs for r in rec["rules"]]),
    ]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"wspace": 0.3})
    for name, col, ls, mk, pairs in groups:
        ys, ci = series(pairs, "cos")
        if ci and name.startswith("own trace ×1 vs its own"):
            a1.fill_between(layers, ci[0], ci[1], color=col, alpha=0.12, lw=0)
        a1.plot(layers, ys, color=col, ls=ls, marker=mk, ms=3.5, label=name)
        if "another rule" not in name:
            r_, _ = series(pairs, "ratio")
            a2.plot(layers, r_, color=col, ls=ls, marker=mk, ms=3.5, label=name)
    a1.axhline(0, color=INK2, lw=1)
    a1.set_ylim(-0.15, 0.75)
    a1.set_xlabel("layer")
    a1.set_ylabel("cosine with the change the rule's line causes")
    a1.set_title("A. Direction, vs the rule line's change")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8.5, ncol=1)
    a2.set_yscale("log")
    a2.axhline(1, color=INK2, lw=1)
    a2.set_xlabel("layer")
    a2.set_ylabel("size of the change / size of the rule line's change")
    a2.set_title("B. Size, vs the rule line's change (median)")
    fig.text(0.0, -0.42, "Residual stream after each layer, over all tokens of one probe reply per unit (open's kept "
             "reply): the change a top-up causes (h_top-up − h_F) vs the change the rule's line causes "
             "(h_F − h_without line).\nMean over 60 units × the chat's rules; bands: 95% bootstrap over chats. "
             "Qwen3.5-2B has 24 layers.", fontsize=8, color=INK2)
    pp.save(fig, out, "fig8_push_activations")


# ---------------------------------------------------------------- figure 9: by turn
def fig9(recs, out):
    pr.KEEP["ordinary"] = True
    turns = sorted({r["turn"] for r in recs})
    xs = list(range(len(turns)))
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"wspace": 0.3})
    for grp, rules, col, goff in (("fading-memory rules", pr.FADING, BLUE, 0.0),
                                  ("exact-text rules", pr.EXACT, ORANGE, 0.03)):
        for what, c, ref, mk, ls, fill in (("rule's line", "F", "A:{r}", "D", "--", SURFACE),
                                           ("own trace ×1", "own:{r}@1", "F", "o", "-", None)):
            vals = []
            for t in turns:
                per = defaultdict(list)
                for rec in recs:
                    if rec["turn"] != t:
                        continue
                    for r in rules:
                        if r in rec["rules"]:
                            v = pr.push(rec, r, c.format(r=r), ref.format(r=r))
                            if v is not None:
                                per[rec["session"]].append(v)
                vals.append(pr.boot(per))
            off = (-0.07 if what.startswith("rule") else 0.07) + goff
            a1.errorbar([x + off for x in xs], [v[0] for v in vals],
                        yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]],
                        color=col, ls=ls, marker=mk, ms=5.5, capsize=0, elinewidth=0.9, alpha=0.95,
                        markerfacecolor=fill or col, markeredgecolor=col, markeredgewidth=1.2,
                        label=f"{grp}: {what}")
    a1.axhline(0, color=INK2, lw=1)
    a1.set_xticks(xs, [str(t) for t in turns])
    a1.set_xlabel("probe turn")
    a1.set_ylabel("push toward following the rule (bits)")
    a1.set_title("A. The text's push fades; the top-up's doesn't")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8, ncol=1)
    cos_m, cos_q, now_m, inj_m = [], [], [], []
    for t in turns:
        cs, rn, ri = [], [], []
        for rec in recs:
            if rec["turn"] == t:
                for v in rec["state"].values():
                    cs += [x for x in v["cos"] if not math.isnan(x)]
                    rn += v["rel_now"]
                    ri += v["rel_injected"]
        q = st.quantiles(cs, n=4)
        cos_m.append(st.median(cs)), cos_q.append((q[0], q[2])), now_m.append(st.median(rn)), inj_m.append(st.median(ri))
    a2.fill_between(xs, [q[0] for q in cos_q], [q[1] for q in cos_q], color=DOSE[1.0], alpha=0.15, lw=0)
    a2.plot(xs, cos_m, color=DOSE[1.0], marker="o", label="median (band: middle half)")
    a2.axhline(0, color=INK2, lw=1)
    a2.set_xticks(xs, [str(t) for t in turns])
    a2.set_ylim(-0.1, 1)
    a2.set_xlabel("probe turn")
    a2.set_ylabel("cosine (trace now, trace a top-up adds)")
    a2.set_title("B. The rule's trace rotates away…")
    a2.legend(loc="upper right", fontsize=8.5)
    a3.plot(xs, inj_m, color=DOSE[2.0], marker="v", label="trace a top-up ×1 adds")
    a3.plot(xs, now_m, color=INK2, marker="o", label="the rule's trace in the state now")
    a3.set_xticks(xs, [str(t) for t in turns])
    a3.set_ylim(0, 0.14)
    a3.set_xlabel("probe turn")
    a3.set_ylabel("size relative to the state, ‖ΔS‖ / ‖S‖")
    a3.set_title("C. …and shrinks to a sixth of a top-up")
    a3.legend(loc="center right", fontsize=8.5)
    fig.text(0.0, -0.36, "A: ordinary-reply pool, 95% bootstrap over chats. B, C: per rule, the footprint at the end "
             "of the prompt (with vs without the rule's line) vs the rule's own footprint measured at the end of the "
             "rules block in turn 1;\nper GDN layer over all heads; medians over (chat, rule, layer). Qwen3.5-2B, 12 "
             "chats.", fontsize=8, color=INK2)
    pp.save(fig, out, "fig9_push_by_turn")


# ---------------------------------------------------------------- figure 10: correctness
def fig10(recs, out):
    doses = [0.5, 1.0, 2.0, 4.0]
    ordinary = ("open#", "loop#", "early#", "restate#")
    cats = [("replies written without a top-up", lambda s: s.startswith(ordinary), INK2),
            ("replies written under a top-up", lambda s: not s.startswith(ordinary), DOSE[1.0]),
            ("…under ×2 or ×4 only", lambda s: s.startswith(("inject2#", "inject4#")), DOSE[4.0])]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"wspace": 0.28})
    w = 0.26
    for k, (name, keep, col) in enumerate(cats):
        vals = []
        for g in doses:
            per = defaultdict(list)
            for rec in recs:
                e = f"all@{g:g}"
                for i, p in enumerate(rec["pool"]):
                    if keep(p["src"]):
                        per[rec["session"]].append(rec["ell"][e][i] - rec["ell"]["F"][i])
            vals.append(pr.boot(per))
        xs = [i + (k - 1) * w for i in range(len(doses))]
        a1.bar(xs, [v[0] for v in vals], width=w * 0.92, color=col, edgecolor=SURFACE, lw=1, label=name)
        a1.errorbar(xs, [v[0] for v in vals], yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]],
                    fmt="none", ecolor=INK, elinewidth=1, alpha=0.6)
    a1.axhline(0, color=INK2, lw=1)
    a1.set_xticks(range(len(doses)), [f"×{g:g}" for g in doses])
    a1.set_xlabel("all-rules top-up strength")
    a1.set_ylabel("change in code length per reply (bits)\n< 0: the reply becomes likelier")
    a1.set_title("A. A top-up favours the replies top-ups wrote")
    a1.legend(loc="lower left", fontsize=8.5)
    for k, (name, ordinary_only, col) in enumerate((("all stored replies", False, DOSE[0.5]),
                                                    ("ordinary replies only", True, INK2))):
        pr.KEEP["ordinary"] = ordinary_only
        vals = []
        for g in doses:
            per = defaultdict(list)
            for rec in recs:
                v = pr.push(rec, "correct", f"all@{g:g}", "F")
                if v is not None:
                    per[rec["session"]].append(v)
            vals.append(pr.boot(per))
        xs = [i + (k - 0.5) * w for i in range(len(doses))]
        a2.bar(xs, [v[0] for v in vals], width=w * 0.92, color=col, edgecolor=SURFACE, lw=1, label=name)
        a2.errorbar(xs, [v[0] for v in vals], yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]],
                    fmt="none", ecolor=INK, elinewidth=1, alpha=0.6)
    pr.KEEP["ordinary"] = True
    a2.axhline(0, color=INK2, lw=1)
    a2.set_xticks(range(len(doses)), [f"×{g:g}" for g in doses])
    a2.set_xlabel("all-rules top-up strength")
    a2.set_ylabel("push toward correct code (bits)\n< 0: toward replies failing their tests")
    a2.set_title("B. …but barely prefers wrong code among ordinary ones")
    a2.legend(loc="lower left", fontsize=8.5)
    fig.text(0.0, -0.08, "Qwen3.5-2B, 12 chats × probe turns 1, 2, 4, 8, 16, teacher-forced on the stored replies to "
             "each turn. Generation lost 17–26 points of passing tests at ×0.5–×1: the top-up steers the model toward "
             "its own kind of reply, which fails more often.\nBars: 95% bootstrap over chats.", fontsize=8, color=INK2)
    pp.save(fig, out, "fig10_push_correctness")


def main(run: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    recs = pr.rows(run / "push.jsonl")
    fig7(recs, out)
    fig8(recs, out)
    fig9(recs, out)
    fig10(recs, out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/runs_v8/hybrid_intent_drift_runs/push_Qwen3.5-2B_user_f0"),
         Path(sys.argv[2]) if len(sys.argv) > 2 else Path("figures"))
