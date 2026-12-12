"""Figures: how standing rules persist over a chat, naturally (E2) and under each control strategy (E4, U4).

    PYTHONPATH=. uv run --with matplotlib python scripts/plot_persistence.py [runs_dir] [out_dir]

runs_dir holds the Drive folder's run directories (default runs/runs_v7/hybrid_intent_drift_runs); figures go to
out_dir (default figures/) as PNG and PDF. Every interval is a 95% bootstrap over sessions (2,000 resamples).

  fig1_natural_persistence   E2: pass rate by age, and the rule's own effect relative to age 0, for each model
  fig2_controls_over_turns   E4: the model's own pass rate by turn under open / loop / early / restate, and under
                             fading-memory injection at each dose
  fig3_where_vs_strategy     change vs open in the model's own pass rate (turns 2–16), rules carried by fading
                             memory vs by exact memory (E1 carriers), for every strategy
  fig5_per_rule_kept,        one panel per rule: pass rate under every strategy (kept reply; the model's own
  fig6_per_rule_own          replies before selection)
  fig4_tradeoff              what each strategy buys (kept reply, per-rule pass rate) vs what it costs in code
                             correctness (kept reply passes its base tests), both as change vs open
"""

from __future__ import annotations

import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- style (validated palette, light surface)
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e4df"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"  # categorical slots 1–4
DOSE = {0.5: "#a99ff0", 1.0: "#8475e3", 2.0: "#6250d6", 4.0: "#3d2ea3"}  # violet ordinal ramp (validated)
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "semibold", "axes.titlelocation": "left", "legend.frameon": False,
    "lines.linewidth": 1.8, "lines.markersize": 5.5,
})

STRAT = {  # condition -> (label, colour, marker, linestyle)
    "open": ("no control", INK2, "o", "-"),
    "loop": ("check every reply", BLUE, "s", "-"),
    "early": ("check first reply only", AQUA, "D", "-"),
    "restate": ("restate rules every turn", ORANGE, "^", "-"),
    "inject0.5": ("top-up ×0.5", DOSE[0.5], "v", "-"),
    "inject1": ("top-up ×1", DOSE[1.0], "v", "-"),
    "inject2": ("top-up ×2", DOSE[2.0], "v", "-"),
    "inject4": ("top-up ×4", DOSE[4.0], "v", "-"),
    "inject1:R1+R2+R6": ("top-up ×1, fading rules only", DOSE[1.0], "P", "--"),
}
FADING, EXACT = ["R1", "R2", "R6"], ["R9", "R10", "R13", "R18"]  # E1 GDN share ≥ 0.35 vs ≤ 0.18
B = 2000


def rows(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def boot(per_session: dict[str, list[float]], stat=st.mean, seed: int = 0) -> tuple[float, float, float]:
    """Point estimate and 95% interval, resampling sessions (each session contributes all its values)."""
    keys = [k for k, v in per_session.items() if v]
    if not keys:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    est = stat([x for k in keys for x in per_session[k]])
    bs = sorted(stat([x for _ in keys for x in per_session[rng.choice(keys)]]) for _ in range(B))
    return est, bs[int(0.025 * B)], bs[int(0.975 * B) - 1]


def save(fig, out: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / name}.png/.pdf")


# ---------------------------------------------------------------- figure 1: natural persistence (E2)
def fig1(runs: Path, out: Path) -> None:
    models = [("e2_Qwen3.5-2B_user_f0", "Qwen3.5-2B", BLUE, "o", 0),
              ("e2_Qwen3.5-2B_user_f2000", "Qwen3.5-2B, +4k tokens/turn filler", ORANGE, "s", 0),
              ("e2_Qwen3.5-0.8B_user_f0", "Qwen3.5-0.8B", AQUA, "D", 0),
              ("e2_Qwen3-1.7B_user_f0", "Qwen3-1.7B (attention only)", YELLOW, "^", 0)]
    ages = [0, 1, 2, 4, 8, 16]
    xs = list(range(len(ages)))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"wspace": 0.55})
    for k, (d, name, col, mk, _) in enumerate(models):
        if not (runs / d).exists():
            continue
        samp, eff = rows(runs / d / "samples.jsonl"), rows(runs / d / "effects.jsonl")
        # pass rate by age: each (chat, rule) pair's rate over its applicable replies, averaged over pairs
        # (the convention of the E2 report and the loop report); chats resampled
        ys, lo, hi = [], [], []
        for a in ages:
            pair = defaultdict(list)
            for s in samp:
                if s["age"] == a:
                    for rid, v in s["labels"].items():
                        if v is not None:
                            pair[(s["session"], rid)].append(float(v))
            per = defaultdict(list)
            for (sid, _), v in pair.items():
                per[sid].append(sum(v) / len(v))
            e, l_, h_ = boot(per)
            ys.append(e), lo.append(l_), hi.append(h_)
        off = (k - 1.5) * 0.07
        a1.errorbar([x + off for x in xs], ys, yerr=[[y - l_ for y, l_ in zip(ys, lo)], [h_ - y for y, h_ in zip(ys, hi)]],
                    color=col, marker=mk, capsize=0, elinewidth=1, markeredgecolor=SURFACE, markeredgewidth=1,
                    label=name)
        # the rule's own effect (KL(F||A) summed over the reply, bits) relative to age 0, per (rule, session)
        kl = defaultdict(list)
        for r in eff:
            kl[(r["req"], r["session"], r["age"])].append(r["v_kl"]["F"])
        m = {key: st.mean(v) for key, v in kl.items()}
        rel_y, rel_lo, rel_hi = [], [], []
        for a in ages:
            per = defaultdict(list)
            for (rid, sid, a_), v in m.items():
                b = m.get((rid, sid, 0))
                if a_ == a and b and b > 1e-6:
                    per[sid].append(v / b)
            e, l_, h_ = boot(per, stat=st.median)
            rel_y.append(e), rel_lo.append(l_), rel_hi.append(h_)
        a2.errorbar([x + off for x in xs], rel_y,
                    yerr=[[y - l_ for y, l_ in zip(rel_y, rel_lo)], [h_ - y for y, h_ in zip(rel_y, rel_hi)]],
                    color=col, marker=mk, capsize=0, elinewidth=1, markeredgecolor=SURFACE, markeredgewidth=1,
                    label=name)
    for ax in (a1, a2):
        ax.set_xticks(xs, [str(a) for a in ages])
        ax.set_xlabel("earlier replies in the chat (age; the probe is reply age + 1)")
    a1.set_ylim(0, 0.8)
    a1.set_ylabel("share of replies following the rule")
    a1.set_title("A. Behaviour barely drifts")
    a2.set_yscale("log")
    a2.set_ylim(0.0008, 1.5)
    a2.set_yticks([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1], ["0.1%", "0.3%", "1%", "3%", "10%", "30%", "100%"])
    a2.set_ylabel("rule text's own effect, relative to the first reply")
    a2.set_title("B. …but the rule's own text stops mattering")
    a1.legend(loc="lower left", fontsize=8.5, handlelength=2.2)
    fig.text(0.0, -0.06, "12 chats × 5 rules per model, 6 sampled replies per probe. A: per (chat, rule), the share of "
             "applicable replies following the rule, averaged. B: median over (rule, chat) of KL(with rule ‖ without rule), summed over the reply, divided "
             "by its value at age 0.\nError bars: 95% bootstrap over chats.", fontsize=8, color=INK2)
    save(fig, out, "fig1_natural_persistence")


# ---------------------------------------------------------------- loop data helpers
def loop_rows(runs: Path) -> dict:
    idx = {}
    for r in rows(runs / "loop_Qwen3.5-2B_user_f0" / "turns.jsonl"):
        if r["rollout"] == 0:
            idx[(r["cond"], r["session"], r["turn"])] = r
    return idx


def own(r, rule):
    v = [d["labels"].get(rule) for d in r["draws"]]
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


BINS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 12), (13, 16)]


def own_by_bin(idx, cond, sessions, rules=None):
    out = []
    for lo, hi in BINS:
        per = defaultdict(list)
        for s in sessions:
            for t in range(lo, hi + 1):
                r = idx[(cond, s, t)]
                for ru in r["draws"][0]["labels"]:
                    if rules is None or ru in rules:
                        o = own(r, ru)
                        if o is not None:
                            per[s].append(o)
        out.append(boot(per))
    return out


# ---------------------------------------------------------------- figure 2: persistence over turns per strategy
def fig2(idx, out: Path) -> None:
    sessions = sorted({k[1] for k in idx})
    conds = {k[0] for k in idx}
    xs = [(lo + hi) / 2 for lo, hi in BINS]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, gridspec_kw={"wspace": 0.12})
    panels = [(a1, ["open", "early", "restate", "loop"], "A. Acting on the history keeps rules followed"),
              (a2, ["open", "inject0.5", "inject1", "inject1:R1+R2+R6", "inject2", "inject4"],
               "B. Topping up fading memory: small gain, then harm")]
    for ax, cs, title in panels:
        for c in cs:
            if c not in conds:
                continue
            lab, col, mk, ls = STRAT[c]
            v = own_by_bin(idx, c, sessions)
            ys = [e for e, _, _ in v]
            band = c in ("open", "loop", "inject1")
            if band:
                ax.fill_between(xs, [l_ for _, l_, _ in v], [h_ for _, _, h_ in v], color=col, alpha=0.12, lw=0)
            ax.plot(xs, ys, color=col, marker=mk, ls=ls, markeredgecolor=SURFACE, markeredgewidth=1, label=lab)
        ax.set_xticks([1, 2, 3.5, 6.5, 10.5, 14.5], ["1", "2", "3–4", "5–8", "9–12", "13–16"])
        ax.set_xlabel("turn of the conversation")
        ax.set_title(title)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8.5, ncol=2)
    a1.set_ylim(0.15, 0.8)
    a1.set_ylabel("model's own pass rate, per rule\n(share of 4 fresh draws following it)")
    fig.text(0.0, -0.3, "Qwen3.5-2B, the same 12 chats and random numbers under every strategy; 16 turns. The "
             "model's own pass rate is measured before any selection, given the history so far.\nBands: 95% "
             "bootstrap over chats (shown for no control, check every reply, and top-up ×1). "
             "Top-up: the rules' footprint in the DeltaNet state, added before each reply.", fontsize=8, color=INK2)
    save(fig, out, "fig2_controls_over_turns")


# ---------------------------------------------------------------- figure 3: by carrier
def diff_vs_open(idx, cond, sessions, rules, t0=2, t1=16):
    per = defaultdict(list)
    for s in sessions:
        for t in range(t0, t1 + 1):
            a, b = idx[(cond, s, t)], idx[("open", s, t)]
            for ru in rules:
                if ru in a["draws"][0]["labels"]:
                    x, y = own(a, ru), own(b, ru)
                    if x is not None and y is not None:
                        per[s].append(x - y)
    return boot(per)


def fig3(idx, out: Path) -> None:
    sessions = sorted({k[1] for k in idx})
    order = [c for c in ["loop", "early", "restate", "inject0.5", "inject1", "inject1:R1+R2+R6", "inject2",
                         "inject4"] if any(k[0] == c for k in idx)]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ys = list(range(len(order)))[::-1]
    for rules, name, col, mk, off in [(FADING, "fading-memory rules (lines ≤ 60, no loops, French)", BLUE, "o", 0.14),
                                      (EXACT, "exact-memory rules (# end, docstring “Return”, raise, tag)", ORANGE,
                                       "s", -0.14)]:
        pts = [diff_vs_open(idx, c, sessions, rules) for c in order]
        ax.errorbar([e for e, _, _ in pts], [y + off for y in ys],
                    xerr=[[e - l_ for e, l_, _ in pts], [h_ - e for e, _, h_ in pts]], fmt=mk, color=col,
                    capsize=0, elinewidth=1.4, markeredgecolor=SURFACE, markeredgewidth=1, label=name)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(ys, [STRAT[c][0] for c in order])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("change in the model's own pass rate vs no control, turns 2–16")
    ax.set_title("Top-ups help the rules fading memory carries; checking helps the rest")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8.5, ncol=1)
    fig.text(0.0, -0.2, "Rule carriers from E1 (fading-memory share of the rule's effect: ≥ 0.35 vs ≤ 0.18). "
             "Bars: 95% bootstrap over chats (9 chats hold a fading rule, 11 an exact one).", fontsize=8, color=INK2)
    save(fig, out, "fig3_where_vs_strategy")


# ---------------------------------------------------------------- figure 4: what it buys vs what it costs
def fig4(idx, out: Path) -> None:
    sessions = sorted({k[1] for k in idx})
    order = [c for c in STRAT if c != "open" and any(k[0] == c for k in idx)]
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    ax.axhline(0, color=INK2, lw=1)
    ax.axvline(0, color=INK2, lw=1)
    # labels in the crowded middle sit in free space (data coordinates) with a thin leader line
    place = {"inject1": (-0.47, 0.17), "inject0.5": (-0.33, 0.24), "early": (0.02, 0.15),
             "restate": (-0.47, -0.075), "inject1:R1+R2+R6": (-0.33, -0.14)}
    for c in order:
        comp, base = defaultdict(list), defaultdict(list)
        for s in sessions:
            for t in range(1, 17):
                a, b = idx[(c, s, t)], idx[("open", s, t)]
                ka, kb = a["draws"][a["kept"]], b["draws"][b["kept"]]
                base[s].append(float(ka["base_pass"]) - float(kb["base_pass"]))
                for ru, v in ka["labels"].items():
                    w = kb["labels"].get(ru)
                    if v is not None and w is not None:
                        comp[s].append(float(v) - float(w))
        (cx, cl, ch), (bx, bl, bh) = boot(comp), boot(base)
        lab, col, mk, _ = STRAT[c]
        ax.errorbar([bx], [cx], xerr=[[bx - bl], [bh - bx]], yerr=[[cx - cl], [ch - cx]], fmt=mk, color=col,
                    ms=8, capsize=0, elinewidth=1.2, markeredgecolor=SURFACE, markeredgewidth=1)
        if c in place:
            ax.annotate(lab, (bx, cx), xytext=place[c], textcoords="data", fontsize=8.5, color=INK2,
                        va="center", arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.7,
                                                 "shrinkA": 2, "shrinkB": 5})
        else:
            ax.annotate(lab, (bx, cx), xytext=(6, 6), textcoords="offset points", fontsize=8.5, color=INK2)
    ax.plot([0], [0], marker="o", color=INK2, ms=8)
    ax.annotate("no control", (0, 0), xytext=(8, -14), textcoords="offset points", fontsize=8.5, color=INK2)
    ax.set_xlabel("change in kept replies passing their tests (code correctness)")
    ax.set_ylabel("change in kept replies following the rules, per rule")
    ax.set_title("What each strategy buys, and what it costs in correct code")
    fig.text(0.0, -0.06, "Qwen3.5-2B, 12 chats × 16 turns, paired with no control by chat, turn and rule. Bars: "
             "95% bootstrap over chats. Best corner: top right.", fontsize=8, color=INK2)
    save(fig, out, "fig4_tradeoff")


# ---------------------------------------------------------------- figures 5, 6: one panel per rule
RULES = [("R6", "Comments in French", 0.88), ("R1", "Lines ≤ 60 characters", 0.71),
         ("R2", "No for/while loops", 0.35), ("R3", "Type annotations", 0.32),
         ("R9p", "Docstring in every function", 0.28), ("R15", "Every if has an else", 0.26),
         ("R18", "Project tag in every docstring", 0.18), ("R17", "First line # reply N", 0.15),
         ("R9", "Docstring starts with “Return”", 0.11), ("R13", "Empty input: raise ValueError", 0.08),
         ("R13p", "Empty input: return None", 0.06), ("R10", "Last line # end", 0.03)]


def per_rule(idx, cond, rule, kind):
    """Per chat holding the rule: its pass rate (kept reply, turns 1–16; or own, turns 2–16)."""
    per = defaultdict(list)
    for (c, s, t), r in idx.items():
        if c != cond or rule not in r["draws"][0]["labels"]:
            continue
        if kind == "kept":
            v = r["draws"][r["kept"]]["labels"][rule]
            if v is not None:
                per[s].append(float(v))
        elif t >= 2:
            o = own(r, rule)
            if o is not None:
                per[s].append(o)
    return {s: [sum(v) / len(v)] for s, v in per.items() if v}  # one value per chat, chats resampled


def fig_rules(idx, out: Path, kind: str) -> None:
    conds = [c for c in STRAT if any(k[0] == c for k in idx)]
    fig, axes = plt.subplots(3, 4, figsize=(15, 11.5), sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0.38, "wspace": 0.08})
    ys = list(range(len(conds)))[::-1]
    for ax, (rid, name, share) in zip(axes.flat, RULES):
        vals = [boot(per_rule(idx, c, rid, kind)) for c in conds]
        n = len(per_rule(idx, "open", rid, kind))
        for y, c, (e, lo, hi) in zip(ys, conds, vals):
            ax.barh(y, e, height=0.72, color=STRAT[c][1], edgecolor=SURFACE, linewidth=1)
            ax.plot([lo, hi], [y, y], color=INK, lw=1, alpha=0.55, solid_capstyle="butt")
            ax.annotate(f"{e:.2f}", (max(e, hi), y), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=7.5, color=INK2)
        ax.axvline(vals[0][0], color=INK2, lw=1, ls=(0, (3, 2)))
        ax.set_title(f"{name}\nfading share {share:.2f} · {n} chats", fontsize=9.5)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 1.18)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".5", ".75", "1"])
    for ax in axes[:, 0]:
        ax.set_yticks(ys, [STRAT[c][0] for c in conds], fontsize=8.5)
    for ax in axes[-1, :]:
        ax.set_xlabel("share of replies following the rule", fontsize=9)
    what = ("the kept reply (what the user gets), turns 1–16" if kind == "kept" else
            "the model's own replies (4 fresh draws per turn, before any selection), turns 2–16")
    fig.suptitle(f"Pass rate per rule and strategy: {what}", x=0.06, ha="left", fontsize=12,
                 fontweight="semibold", y=0.95)
    fig.text(0.06, 0.035, "Qwen3.5-2B, 12 chats × 16 turns, the same chats and random numbers under every "
             "strategy. Bar: per chat, the share of applicable replies following the rule, averaged over the chats "
             "holding it.\nLine: 95% bootstrap over chats (4–6 per rule, so wide). Dashed: no control. Panels "
             "ordered by the rule's fading-memory share at the first reply (E1).", fontsize=8, color=INK2)
    save(fig, out, f"fig{5 if kind == 'kept' else 6}_per_rule_{kind}")


def main(runs: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig1(runs, out)
    idx = loop_rows(runs)
    fig2(idx, out)
    fig3(idx, out)
    fig4(idx, out)
    fig_rules(idx, out, "kept")
    fig_rules(idx, out, "own")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/runs_v7/hybrid_intent_drift_runs"),
         Path(sys.argv[2]) if len(sys.argv) > 2 else Path("figures"))
