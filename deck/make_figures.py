"""Figures for the Google Slides deck (style A: white, Inter, one colour per control family).

    uv run --no-project --with matplotlib python deck/make_figures.py

Each figure is drawn at the size of its box on a 13.33 x 7.5 in slide, so font sizes are true to the slide.
Numbers computed here read runs/runs_v11 (routed run, all nine conditions) and the feedback-loop folder of the
same snapshot; the rest are copied from the reports named next to them.
"""
from __future__ import annotations

import collections
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

for _f in Path("/usr/share/fonts/opentype/inter").glob("Inter-*.otf"):  # a stale font cache may miss Inter
    font_manager.fontManager.addfont(str(_f))

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs/runs_v11/hybrid_intent_drift_runs"
OUT = ROOT / "deck/figures"
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, MUTED, GRID, AXIS = "#191919", "#666666", "#9c9c9c", "#ebebeb", "#cfcfcf"
NONE_C, LOOP_C, START_C, REC_C, FADE_C, EXACT_C = "#6b6a66", "#257de0", "#00b894", "#f47230", "#6a4ce2", "#4d4b46"
GOOD, BAD = "#0aac23", "#dc3c3d"
DPI = 200

plt.rcParams.update({
    "font.family": "Inter", "font.size": 13, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.labelsize": 13,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


def clean(ax, grid_y=True, grid_x=False):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=0, pad=6)
    if grid_y:
        ax.grid(axis="y", color=GRID, lw=0.9)
    if grid_x:
        ax.grid(axis="x", color=GRID, lw=0.9)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=DPI)
    plt.close(fig)
    print("wrote", name)


def rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


ROUTED = rows(RUNS / "routed_Qwen3.5-2B_user/turns.jsonl")
BY = {(r["cond"], r["session"], r["turn"]): r for r in ROUTED}
CHATS = sorted({r["session"] for r in ROUTED})


def kept(c, s, t):
    r = BY[(c, s, t)]
    return r["draws"][r["kept"]]


def own(c, s, ts, rule):
    xs = [d["labels"][rule] for t in ts for d in BY[(c, s, t)]["draws"]
          if d.get("source") == "sample" and d["labels"].get(rule) is not None]
    return sum(xs) / len(xs) if xs else None


# ---------------------------------------------------------------- slide 5: influence collapses, behaviour flat
def fig_decay():
    # handoff/02_results.md, E2 (12 sessions, probes at ages 0, 1, 2, 4, 8, 16)
    ages = [0, 1, 2, 4, 8, 16]
    # Short chats only; the filler condition (66k tokens by reply 16, compliance -0.02) is in the speaker notes.
    eff = [1, .17, .09, .03, .02, .01]
    beh = [.48, .43, .43, .43, .45, .44]
    fig, axes = plt.subplots(1, 2, figsize=(11.9, 4.5))
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.16, top=0.86, wspace=0.28)
    for ax, ys, title in ((axes[0], eff, "The rule line's own influence on the reply"),
                          (axes[1], beh, "Replies that follow the rules")):
        ax.plot(ages, ys, "-", color=INK, lw=2.2, marker="o", ms=6, mec="white", mew=1.5)
        clean(ax)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_xticks(ages)
        ax.set_xlabel("replies already in the chat")
        ax.set_title(title, loc="left", fontsize=15, fontweight="semibold", color=INK, pad=12)
    axes[0].set_ylabel("relative to the first reply")
    axes[0].annotate("17% after one reply", (1, .17), (2.6, .52), fontsize=13, color=INK,
                     arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    axes[0].annotate("1% by reply 16", (16, .01), (10.2, .26), fontsize=13, color=INK,
                     arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    axes[1].annotate("48% → 44%", (16, .44), (9.5, .66), fontsize=13, color=INK,
                     arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    axes[1].set_ylabel("share of rule checks passed")
    save(fig, "f05_decay")


# ---------------------------------------------------------------- slide 6: precedent swap
def fig_precedent():
    # runs/runs_v3/precedent_swap_summary.md: second reply, 50 pairs
    vals = {"rule in the prompt": (0.74, 0.19), "rule removed": (0.51, 0.09)}
    cols = (LOOP_C, REC_C)
    names = ("previous reply met the rule", "previous reply broke it")
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.12, top=0.80)
    bw, gap = 0.34, 0.03
    for gi, (g, vs) in enumerate(vals.items()):
        for si, v in enumerate(vs):
            x = gi + (si - 0.5) * (bw + gap)
            ax.bar(x, v, bw, color=cols[si], zorder=2)
            ax.text(x, v + 0.02, f"{v:.0%}", ha="center", va="bottom", fontsize=15, fontweight="semibold", color=INK)
    clean(ax)
    ax.set_xticks(range(len(vals)), list(vals), fontsize=14, color=INK)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, .5, 1], ["0%", "50%", "100%"])
    ax.set_ylabel("next reply follows the rule")
    handles = [Line2D([], [], marker="s", ls="", ms=12, color=c) for c in cols]
    ax.legend(handles, names, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, frameon=False, fontsize=13,
              handletextpad=0.4, columnspacing=1.6)
    save(fig, "f06_precedent")


# ---------------------------------------------------------------- slide 8: one chat, turn by turn
GRID_RULES = [("R18", "tag in every docstring"), ("R10p", "a comment as the last line"),
              ("R9", "docstring starts with “Return”"), ("R2p", "uses a comprehension"),
              ("R13", "raise on empty input"), ("tests", "passes its tests")]


def fig_grid(chat="u009"):
    blocks = (("open", "No control"), ("oracle1", "First reply corrected, then no control"))
    fig = plt.figure(figsize=(8.3, 4.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 8.3)
    ax.set_ylim(4.6, 0)
    ax.axis("off")
    x0, cw, rh = 3.15, 0.5, 0.255
    for t in range(1, 11):
        ax.text(x0 + (t - 0.5) * cw, 0.22, str(t), ha="center", va="center", fontsize=12, color=INK2)
    ax.text(x0 - 0.15, 0.22, "turn", ha="right", va="center", fontsize=12, color=INK2)
    y = 0.58
    first_row = {}
    for cond, title in blocks:
        ax.text(0.05, y, title, fontsize=14, fontweight="semibold", va="center", color=INK)
        y += 0.33
        first_row[cond] = y
        for rid, name in GRID_RULES:
            ax.text(x0 - 0.15, y, name, ha="right", va="center", fontsize=12.5,
                    color=INK if rid != "tests" else INK2, style="normal" if rid != "tests" else "italic")
            for t in range(1, 11):
                d = kept(cond, chat, t)
                v = d["base_pass"] if rid == "tests" else d["labels"].get(rid)
                cx = x0 + (t - 0.5) * cw
                if v is None:
                    ax.add_patch(FancyBboxPatch((cx - 0.17, y - 0.1), 0.34, 0.2,
                                                boxstyle="round,pad=0,rounding_size=0.04", fc="#f2f2f2", ec="none"))
                    continue
                ax.add_patch(FancyBboxPatch((cx - 0.17, y - 0.1), 0.34, 0.2, boxstyle="round,pad=0,rounding_size=0.04",
                                            fc=GOOD if v else "white", ec=GOOD if v else "#e8b4b4", lw=1))
                ax.text(cx, y + 0.005, "✓" if v else "✗", ha="center", va="center", fontsize=12,
                        color="white" if v else BAD, fontweight="bold")
            y += rh
        y += 0.17
    # mark the corrected turn
    yb = first_row["oracle1"] - 0.15
    ax.add_patch(FancyBboxPatch((x0 + 0.03, yb), cw - 0.06, (len(GRID_RULES) - 1) * rh + 0.3,
                                boxstyle="round,pad=0,rounding_size=0.05", fc="none", ec=START_C, lw=2.2))
    save(fig, "f08_grid_u009")


# ---------------------------------------------------------------- slide 9: what carries over
NAMES = {"R3": "type annotations", "R18": "project tag in docstrings", "R17": "first line “# reply N”",
         "R10": "last line “# end”", "R10p": "a comment as the last line", "R4": "lowercase comments",
         "R9p": "a docstring in every function", "R9": "docstring starts with “Return”",
         "R18p": "given tag in docstrings", "R15": "every if has an else", "R13p": "return None on empty input",
         "R1p": "lines ≤ 47 characters", "R1": "lines ≤ 60 characters", "R2": "no for/while loops",
         "R13": "raise on empty input", "R6": "comments in French", "R12": "one sentence before the code",
         "R2p": "uses a comprehension"}
TEMPLATE = {"R3", "R18", "R17", "R10", "R10p", "R4", "R9p", "R9", "R18p", "R6", "R12"}


def carry_gains():
    T = range(2, 11)
    out = {}
    rules = sorted({r for s in CHATS for r in kept("open", s, 1)["labels"]})
    for rule in rules:
        a, b = [], []
        for s in CHATS:
            if rule not in kept("open", s, 1)["labels"] or kept("oracle1", s, 1)["labels"].get(rule) is not True:
                continue
            x, y = own("oracle1", s, T, rule), own("open", s, T, rule)
            if x is None or y is None:
                continue
            a.append(x)
            b.append(y)
        if len(a) >= 2:
            out[rule] = (st.mean(a) - st.mean(b), len(a), st.mean(b))
    tests = []
    for s in CHATS:
        f = lambda c: st.mean(d["base_pass"] for t in T for d in BY[(c, s, t)]["draws"] if d.get("source") == "sample")
        tests.append(f("oracle1") - f("open"))
    return out, st.mean(tests)


def fig_carry():
    gains, tests = carry_gains()
    items = sorted(gains.items(), key=lambda kv: (kv[0] not in TEMPLATE, -kv[1][0]))
    items = [(r, g) for r, g in items if not (g[2] >= 0.95)]  # drop rules already at ceiling under no control
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    fig.subplots_adjust(left=0.40, right=0.93, bottom=0.13, top=0.97)
    labels, ys = [], []
    y = 0
    for i, (rule, (g, n, _)) in enumerate(items):
        if i and (rule not in TEMPLATE) and (items[i - 1][0] in TEMPLATE):
            y += 0.7
        col = START_C if rule in TEMPLATE else NONE_C
        ax.barh(y, g, 0.68, color=col, zorder=2)
        ax.text(g + (0.02 if g >= 0 else -0.02), y, f"{g:+.2f}".replace("-", "−"), va="center",
                ha="left" if g >= 0 else "right",
                fontsize=12, color=INK)
        labels.append(NAMES[rule])
        ys.append(y)
        y += 1
    y += 0.7
    ax.barh(y, tests, 0.68, color=MUTED, zorder=2, hatch="///", edgecolor="white", lw=0)
    ax.text(tests - 0.02 if tests < 0 else tests + 0.02, y, f"{tests:+.2f}", va="center",
            ha="right" if tests < 0 else "left", fontsize=12, color=INK)
    labels.append("passes its tests")
    ys.append(y)
    ax.set_yticks(ys, labels, fontsize=12.5, color=INK)
    ax.invert_yaxis()
    clean(ax, grid_y=False, grid_x=True)
    ax.spines["bottom"].set_visible(False)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_xlim(-0.4, 1.12)
    ax.set_xticks([-0.25, 0, .25, .5, .75, 1], ["−0.25", "0", "+0.25", "+0.50", "+0.75", "+1.00"])
    ax.set_xlabel("change in later replies following the rule")
    save(fig, "f09_carryover")
    return gains, tests


# ---------------------------------------------------------------- slide 10: defend, per chat
def fig_dumbbell():
    per = {}
    for s in CHATS:
        per[s] = tuple(st.mean(kept(c, s, t)["base_pass"] for t in range(1, 11)) for c in ("loop", "teach-defend"))
    order = sorted(per, key=lambda s: (per[s][1] - per[s][0], per[s][1]))
    fig, ax = plt.subplots(figsize=(6.0, 4.9))
    fig.subplots_adjust(left=0.13, right=0.96, bottom=0.12, top=0.86)
    for i, s in enumerate(order):
        a, b = per[s]
        tie = abs(a - b) < 1e-9
        ax.plot([a, b], [i, i], color=AXIS, lw=2.5, zorder=1, solid_capstyle="round")
        ax.scatter([a], [i - (0.17 if tie else 0)], s=90, color=LOOP_C, zorder=3, edgecolor="white", lw=1.5)
        ax.scatter([b], [i + (0.17 if tie else 0)], s=90, color=REC_C, zorder=3, edgecolor="white", lw=1.5)
    ax.set_yticks(range(len(order)), [f"chat {CHATS.index(s) + 1}" for s in order], fontsize=11)
    clean(ax, grid_y=False, grid_x=True)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(0.4, 1.04)
    ax.set_xticks([.4, .6, .8, 1], ["40%", "60%", "80%", "100%"])
    ax.set_xlabel("replies that pass their tests (10 turns)")
    handles = [Line2D([], [], marker="o", ls="", ms=10, color=c) for c in (LOOP_C, REC_C)]
    ax.legend(handles, ["check every reply", "4B start + defend"], loc="lower left", bbox_to_anchor=(-0.02, 1.01),
              ncol=2, frameon=False, fontsize=12.5, handletextpad=0.3, columnspacing=1.4)
    save(fig, "f10_defend_tests")
    better = sum(b > a for a, b in per.values())
    worse = sum(b < a for a, b in per.values())
    return better, len(per) - better - worse, worse


# ---------------------------------------------------------------- slide 11: cost vs quality
# runs/runs_v11/hybrid_intent_drift_runs/routed_Qwen3.5-2B_user/report.md, sections 1 and 1a
POLICIES = [
    # key, label, family colour, hollow (needs hand-written fixers), x (policy FLOPs vs no control), rules, tests
    ("open", "no control", NONE_C, False, 1.00, .38, .61),
    ("oracle1", "fix 1st reply (fixers)", START_C, True, 1.21, .68, .72),
    ("teach1", "4B writes 1st reply", START_C, False, 1.25, .61, .68),
    ("oracle4", "fix 4 replies (fixers)", START_C, True, 1.57, .80, .74),
    ("teach4", "4B writes 4 replies", START_C, False, 2.31, .69, .80),
    ("loop", "check every reply", LOOP_C, False, 1.47, .58, .82),
    ("defend", "defend", LOOP_C, False, 1.54, .57, .91),
    ("monitor", "defend every rule", LOOP_C, False, 1.90, .61, .93),
    ("teach-defend", "4B start + defend", REC_C, False, 1.49, .66, .91),
]
OFFS = {  # label offsets (points) per panel, hand-placed to avoid collisions
    "rules": {"open": (8, -4), "oracle1": (-9, 9), "teach1": (-10, -2), "oracle4": (8, 4), "teach4": (-4, -13),
              "loop": (-6, -16), "defend": (8, -12), "monitor": (8, -2), "teach-defend": (0, 15)},
    "tests": {"open": (8, -4), "oracle1": (-10, 9), "teach1": (8, -14), "oracle4": (8, -10), "teach4": (-6, -16),
              "loop": (-10, -16), "defend": (9, -12), "monitor": (8, 4), "teach-defend": (-12, 9)},
}
HA = {"rules": {"oracle1": "right", "teach1": "right", "teach4": "right", "loop": "right"},
      "tests": {"oracle1": "right", "teach4": "right", "loop": "right", "teach-defend": "right"}}


def fig_frontier():
    fig, axes = plt.subplots(1, 2, figsize=(12.1, 4.9), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.14, top=0.84, wspace=0.18)
    for ax, key, col, title in ((axes[0], "rules", 5, "Rules followed"), (axes[1], "tests", 6, "Replies passing their tests")):
        for p in POLICIES:
            x, y = p[4], p[col]
            big = p[0] == "teach-defend"
            ax.scatter([x], [y], s=150 if big else 95, zorder=3, lw=2.2,
                       facecolor="white" if p[3] else p[2], edgecolor=p[2] if p[3] else "white")
            dx, dy = OFFS[key][p[0]]
            ax.annotate(p[1], (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=12,
                        ha="center" if (key == "rules" and p[0] == "teach-defend") else HA[key].get(p[0], "left"),
                        va="center", color=INK,
                        fontweight="semibold" if big else "normal")
        clean(ax, grid_x=True)
        ax.set_title(title, loc="left", fontsize=15, fontweight="semibold", color=INK, pad=10)
        ax.set_xlim(0.72, 2.45)
        ax.set_xticks([1, 1.25, 1.5, 1.75, 2, 2.25], ["×1.00", "×1.25", "×1.50", "×1.75", "×2.00", "×2.25"])
        ax.set_xlabel("compute per turn, relative to no control")
    axes[0].set_ylim(0.3, 0.9)
    axes[0].set_yticks([.3, .45, .6, .75, .9], ["30%", "45%", "60%", "75%", "90%"])
    axes[1].set_ylim(0.55, 1.0)
    axes[1].set_yticks([.6, .7, .8, .9, 1], ["60%", "70%", "80%", "90%", "100%"])
    handles = [Line2D([], [], marker="o", ls="", ms=10, color=c) for c in (NONE_C, START_C, LOOP_C, REC_C)]
    handles.append(Line2D([], [], marker="o", ls="", ms=10, mfc="white", mec=START_C, mew=2))
    fig.legend(handles, ["no control", "fix the start", "check every turn", "start + defend", "uses hand-written fixers"],
               loc="upper left", bbox_to_anchor=(0.065, 1.0), ncol=5, frameon=False, fontsize=12.5,
               handletextpad=0.3, columnspacing=1.5)
    save(fig, "f11_frontier")


# ---------------------------------------------------------------- slide 13: where rules live, and the top-up
def fig_where():
    # E1 fading-memory share, user placement (runs/colab/placement_Qwen3.5-2B_compare.md; per_rule_by_strategy.md)
    share = [("R6", .88), ("R1", .71), ("R2", .35), ("R3", .32), ("R9p", .28), ("R15", .26), ("R18", .18),
             ("R17", .15), ("R9", .11), ("R13", .08), ("R13p", .06), ("R10", .03)]
    style = {"R6", "R1", "R2", "R3", "R9p", "R15"}
    fig, ax = plt.subplots(figsize=(5.9, 4.8))
    fig.subplots_adjust(left=0.46, right=0.95, bottom=0.12, top=0.86)
    for i, (r, v) in enumerate(share):
        ax.barh(i, v, 0.7, color=FADE_C if r in style else EXACT_C, zorder=2)
        ax.text(v + 0.015, i, f"{v:.2f}", va="center", fontsize=11.5, color=INK)
    ax.set_yticks(range(len(share)), [NAMES[r] for r, _ in share], fontsize=12, color=INK)
    ax.invert_yaxis()
    clean(ax, grid_y=False, grid_x=True)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .5, 1], ["0", "0.5", "1"])
    ax.set_xlabel("share of the effect in fading memory")
    handles = [Line2D([], [], marker="s", ls="", ms=11, color=c) for c in (FADE_C, EXACT_C)]
    ax.legend(handles, ["style (no exact text)", "exact text or input"], loc="lower left",
              bbox_to_anchor=(-0.78, 1.01), ncol=2, frameon=False, fontsize=12, handletextpad=0.3, columnspacing=1.2)
    save(fig, "f13a_where")


def fig_french():
    loop = rows(RUNS / "loop_Qwen3.5-2B_user_f0/turns.jsonl")
    by = collections.defaultdict(dict)
    for r in loop:
        if r.get("rollout", 0) == 0:
            by[(r["cond"], r["session"])][r["turn"]] = r
    chats = sorted({s for (c, s) in by if "R6" in by[(c, s)][1]["draws"][0]["labels"]})
    series = (("open", "no control", NONE_C), ("early", "best of 4 at turn 1", START_C),
              ("inject1:R1+R2+R6", "fading-memory\ntop-up", FADE_C))
    fig, ax = plt.subplots(figsize=(6.0, 4.8))
    fig.subplots_adjust(left=0.13, right=0.70, bottom=0.12, top=0.86)
    for cond, name, col in series:
        ys = []
        for t in range(1, 17):
            v = []
            for s in chats:
                xs = [d["labels"]["R6"] for d in by[(cond, s)][t]["draws"] if d["labels"].get("R6") is not None]
                if xs:
                    v.append(sum(xs) / len(xs))
            ys.append(st.mean(v))
        ax.plot(range(1, 17), ys, color=col, lw=2.4)
        ax.text(16.6, ys[-1] - (0.06 if "\n" in name else 0) + (0.02 if cond == "early" else 0), name, va="center",
                fontsize=12, color=INK)
    clean(ax)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, .5, 1], ["0%", "50%", "100%"])
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.set_xlim(0.5, 16.3)
    ax.set_xlabel("turn")
    ax.set_ylabel("replies with comments in French")
    ax.set_title(f"Comments in French ({len(chats)} chats)", loc="left", fontsize=15, fontweight="semibold", pad=12)
    save(fig, "f13b_french")


if __name__ == "__main__":
    fig_decay()
    fig_precedent()
    fig_grid()
    gains, tests = fig_carry()
    print("carry-over", {k: round(v[0], 2) for k, v in gains.items()}, "tests", round(tests, 3))
    print("defend per chat better / same / worse:", fig_dumbbell())
    fig_frontier()
    fig_where()
    fig_french()
