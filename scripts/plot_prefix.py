"""Figures 11-13 for the corrected-start (no-repair policies) run.

fig11_prefix_persistence: own compliance after one corrected reply vs no control and the first-order chain.
fig12_cost_vs_compliance: per-rule compliance of the kept reply vs policy FLOPs per turn (relative to no control).
fig13_carryover_per_rule: per rule, own compliance over turns 2-10 under no control vs after one corrected reply.

Usage: uv run --with matplotlib python scripts/plot_prefix.py <routed run dir> <figures dir>
"""

import json
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt

GRAY, GREEN, INK, MUTED = "#52514e", "#008a17", "#0b0b0b", "#8a8986"
LABEL = {"open": "no control", "loop": "check every reply", "oracle1": "1 corrected reply",
         "oracle4": "4 corrected replies", "monitor": "seed + defend all"}
SHORT = {"R3": "type annotations", "R18": "project tag", "R17": "# reply N", "R10": "# end last line",
         "R10p": "a comment last", "R4": "lowercase comments", "R9p": "docstring in each function",
         "R9": 'docstring starts "Return"', "R18p": "tag in docstrings", "R2p": "use a comprehension",
         "R15": "if has else", "R13p": "empty → return None", "R1p": "lines ≤ 47", "R1": "lines ≤ 60",
         "R2": "no loops", "R13": "empty → raise", "R6": "French comments", "R12": "one sentence first"}

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.grid": True, "grid.color": "#e6e6e4", "grid.linewidth": 0.6, "font.family": "sans-serif"})


def load(d):
    with open(Path(d) / "turns.jsonl") as f:
        rows = [json.loads(line) for line in f]
    return {(r["session"], r["cond"], r["turn"]): r for r in rows}


def kept(by, s, c, t):
    r = by[(s, c, t)]
    return r["draws"][r["kept"]]


def own(by, s, c, ts, rule):
    xs = [d["labels"][rule] for t in ts for d in by[(s, c, t)]["draws"]
          if d["source"] == "sample" and d["labels"].get(rule) is not None]
    return sum(xs) / len(xs) if xs else None


def avg(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else float("nan")


def main():
    by, out = load(sys.argv[1]), Path(sys.argv[2])
    chats = sorted({k[0] for k in by})
    turns = range(2, 11)

    # fig 11: pairs the corrected reply met; own compliance by turn
    pairs = [(s, r) for s in chats for r, v in kept(by, s, "oracle1", 1)["labels"].items() if v is True]
    o1 = [avg([own(by, s, "oracle1", [t], r) for s, r in pairs]) for t in turns]
    op = [avg([own(by, s, "open", [t], r) for s, r in pairs]) for t in turns]
    a, b = 0.86, 0.10
    pi = b / (1 - a + b)
    chain = [pi + (1 - pi) * (a - b) ** (t - 1) for t in turns]
    fig, ax = plt.subplots(figsize=(4.0, 2.5))
    ax.plot(turns, o1, color=GREEN, lw=2, marker="o", ms=4)
    ax.plot(turns, op, color=GRAY, lw=2, marker="o", ms=4)
    ax.plot(turns, chain, color=INK, lw=1, ls="--")
    ax.text(10.15, o1[-1], LABEL["oracle1"], color=INK, va="center")
    ax.text(10.15, op[-1], LABEL["open"], color=INK, va="center")
    ax.text(10.15, chain[-1] + 0.03, "first-order\nchain", color=INK, va="center")
    ax.set_xlim(1.8, 10)
    ax.set_ylim(0, 1)
    ax.set_xticks(list(turns))
    ax.set_xlabel("turn")
    ax.set_ylabel("share of fresh draws\nfollowing the rule")
    ax.set_title(f"Rules the corrected first reply met ({len(pairs)} chat-rule pairs)", fontsize=8, loc="left")
    fig.savefig(out / "fig11_prefix_persistence.pdf", bbox_inches="tight")
    fig.savefig(out / "fig11_prefix_persistence.png", dpi=200, bbox_inches="tight")

    # fig 12: cost vs per-rule compliance of the kept reply, 95% bootstrap over chats
    conds = ["open", "loop", "oracle1", "oracle4", "monitor"]

    def chat_rate(c, s):
        per = []
        for r in kept(by, s, c, 1)["labels"]:
            xs = [kept(by, s, c, t)["labels"][r] for t in range(1, 11)]
            xs = [x for x in xs if x is not None]
            if xs:
                per.append(sum(xs) / len(xs))
        return per

    flops = {c: avg([by[(s, c, t)]["cost"]["policy_flops"] for s in chats for t in range(1, 11)]) for c in conds}
    rng = random.Random(0)
    fig, ax = plt.subplots(figsize=(3.7, 2.7))
    for c in conds:
        per = {s: avg(chat_rate(c, s)) for s in chats}  # the chat's mean over its rules, as in routed_report
        m = avg(per.values())
        boots = []
        for _ in range(2000):
            boots.append(avg([per[s] for s in rng.choices(chats, k=len(chats))]))
        boots.sort()
        lo, hi = boots[50], boots[1949]
        x = flops[c] / flops["open"]
        col = GREEN if c.startswith("oracle") else GRAY
        ax.plot([x, x], [lo, hi], color=col, lw=1.5)
        ax.plot([x], [m], marker="o", ms=7, color=col, mec="white", mew=1.5)
        if c == "loop":  # below its interval, clear of the neighbouring bars
            ax.text(x, lo - 0.015, f"{LABEL[c]}\n{m:.2f}", va="top", ha="center", color=INK, fontsize=7)
        else:
            ax.text(x + 0.03, m, f"{LABEL[c]}\n{m:.2f}", va="center", ha="left", color=INK, fontsize=7)
    ax.set_xlim(0.9, 2.45)
    ax.set_ylim(0.2, 0.9)
    ax.set_xlabel("policy FLOPs per turn (× no control)")
    ax.set_ylabel("rules followed\n(per rule, kept reply)")
    ax.set_title("Bars: 95% bootstrap interval over 12 chats", fontsize=8, loc="left")
    fig.savefig(out / "fig12_cost_vs_compliance.pdf", bbox_inches="tight")
    fig.savefig(out / "fig12_cost_vs_compliance.png", dpi=200, bbox_inches="tight")

    # fig 13: per rule, own compliance over turns 2-10 (pairs the corrected reply met)
    rows = []
    for r in SHORT:
        a_, b_ = [], []
        for s in chats:
            if kept(by, s, "oracle1", 1)["labels"].get(r) is not True:
                continue
            x, y = own(by, s, "open", turns, r), own(by, s, "oracle1", turns, r)
            if x is None or y is None:
                continue
            a_.append(x)
            b_.append(y)
        if len(a_) >= 2:
            rows.append((r, avg(a_), avg(b_), len(a_)))
    rows.sort(key=lambda z: z[2] - z[1])
    fig, ax = plt.subplots(figsize=(4.1, 3.2))
    for i, (r, x, y, n) in enumerate(rows):
        col = GREEN if y - x >= 0.25 else GRAY
        ax.plot([x, y], [i, i], color=col, lw=1.5, zorder=1)
        ax.scatter([x], [i], s=30, color=GRAY, zorder=2, edgecolor="white", linewidth=1)
        ax.scatter([y], [i], s=30, color=GREEN, zorder=3, edgecolor="white", linewidth=1)
        ax.text(1.03, i, f"{y - x:+.2f}", va="center", color=INK, fontsize=7)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{SHORT[r]} ({r}, n={n})" for r, _, _, n in rows], fontsize=7, color=INK)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("share of fresh draws following the rule, turns 2–10")
    ax.scatter([], [], s=30, color=GRAY, label=LABEL["open"])
    ax.scatter([], [], s=30, color=GREEN, label=LABEL["oracle1"])
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.savefig(out / "fig13_carryover_per_rule.pdf", bbox_inches="tight")
    fig.savefig(out / "fig13_carryover_per_rule.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
