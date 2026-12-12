"""Figures for the final report, drawn at their printed size (text width 6.5 in) as vector PDFs.

    uv run --no-project --with matplotlib python report/make_figures.py

Data sources (all local; raw run outputs are git-ignored, their markdown reports are versioned):
- runs/runs_v11/hybrid_intent_drift_runs/routed_Qwen3.5-2B_user/turns.jsonl: fresh chats, all nine policies
  (open, loop, oracle1/4, teach1/4, defend, monitor, teach-defend), 12 chats x 10 turns.
- runs/runs_v11/hybrid_intent_drift_runs/loop_Qwen3.5-2B_user_f0/turns.jsonl: controls on the original chats
  (open, loop, early, restate, inject*), 12 chats x 16 turns.
- Numbers copied from versioned reports are marked with the report they come from.
Logic follows deck/make_figures.py (the talk's figures), so the report and the talk show the same numbers.
"""
from __future__ import annotations

import collections
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

# Arimo (Helvetica metrics, TrueType) pairs with the Times body text; DejaVu Sans supplies the check marks.
FONTS = ["Arimo", "DejaVu Sans"]
for _f in Path("/usr/share/fonts/truetype/croscore").glob("Arimo-*.ttf"):  # the font cache may not list it
    font_manager.fontManager.addfont(str(_f))

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs/runs_v11/hybrid_intent_drift_runs"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, MUTED, GRID, AXIS = "#191919", "#5c5c5c", "#9c9c9c", "#ebebeb", "#c4c4c4"
NONE_C, LOOP_C, START_C, REC_C, FADE_C, EXACT_C = "#6b6a66", "#257de0", "#00a383", "#f47230", "#6a4ce2", "#4d4b46"
GOOD, BAD = "#0aac23", "#dc3c3d"
FULL, HALF = 6.5, 3.15  # inches

plt.rcParams.update({
    "font.family": FONTS, "font.size": 8, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.labelsize": 8,
    "axes.titlesize": 8.5, "legend.fontsize": 7.5, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "pdf.fonttype": 42, "axes.linewidth": 0.7,
})


def clean(ax, grid_y=True, grid_x=False):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=0, pad=4)
    if grid_y:
        ax.grid(axis="y", color=GRID, lw=0.6)
    if grid_x:
        ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=8.5, fontweight="bold", color=INK, pad=6)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220)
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


NAMES = {"R3": "type annotations", "R18": "project tag in docstrings", "R17": "first line “# reply N”",
         "R10": "last line “# end”", "R10p": "a comment as the last line", "R4": "lowercase comments",
         "R9p": "a docstring in every function", "R9": "docstring starts with “Return”",
         "R18p": "given tag in docstrings", "R15": "every if has an else", "R13p": "return None on empty input",
         "R1p": "lines ≤ 47 characters", "R1": "lines ≤ 60 characters", "R2": "no for/while loops",
         "R13": "raise on empty input", "R6": "comments in French", "R12": "one sentence before the code",
         "R2p": "uses a comprehension"}
TEMPLATE = {"R3", "R18", "R17", "R10", "R10p", "R4", "R9p", "R9", "R18p", "R6", "R12"}


# ------------------------------------------------------------------ Fig. 1: one chat, turn by turn (u009)
GRID_RULES = [("R18", "tag in every docstring"), ("R10p", "a comment as the last line"),
              ("R9", "docstring starts with “Return”"), ("R2p", "uses a comprehension"),
              ("R13", "raise on empty input"), ("tests", "passes its unit tests")]


def fig_teaser(chat="u009"):
    W, H = FULL, 2.42
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    blocks = (("open", "No control"), ("oracle1", "First reply corrected, then no control"))
    x0, cw, rh = 1.62, 0.245, 0.135
    bw, bh = 0.19, 0.11
    xs_end = x0 + 10 * cw
    for t in range(1, 11):
        ax.text(x0 + (t - 0.5) * cw, 0.1, str(t), ha="center", va="center", fontsize=7.5, color=INK2)
    ax.text(x0 - 0.08, 0.1, "turn", ha="right", va="center", fontsize=7.5, color=INK2)
    y = 0.29
    first_row = {}
    totals = {}
    for cond, name in blocks:
        ax.text(0.02, y, name, fontsize=8, fontweight="bold", va="center", color=INK)
        y += 0.17
        first_row[cond] = y
        met = app = 0
        for rid, label in GRID_RULES:
            ax.text(x0 - 0.08, y, label, ha="right", va="center", fontsize=7.3,
                    color=INK if rid != "tests" else INK2, style="normal" if rid != "tests" else "italic")
            for t in range(1, 11):
                d = kept(cond, chat, t)
                v = d["base_pass"] if rid == "tests" else d["labels"].get(rid)
                cx = x0 + (t - 0.5) * cw
                if v is None:
                    ax.add_patch(FancyBboxPatch((cx - bw / 2, y - bh / 2), bw, bh,
                                                boxstyle="round,pad=0,rounding_size=0.02", fc="#f2f2f2", ec="none"))
                    continue
                if rid != "tests":
                    met += bool(v)
                    app += 1
                ax.add_patch(FancyBboxPatch((cx - bw / 2, y - bh / 2), bw, bh,
                                            boxstyle="round,pad=0,rounding_size=0.02",
                                            fc=GOOD if v else "white", ec=GOOD if v else "#e8b4b4", lw=0.6))
                ax.text(cx, y + 0.004, "✓" if v else "✗", ha="center", va="center", fontsize=6.5,
                        color="white" if v else BAD, fontweight="bold")
            y += rh
        totals[cond] = (met, app)
        y += 0.11
    # corrected turn
    yb = first_row["oracle1"] - 0.08
    ax.add_patch(FancyBboxPatch((x0 + 0.015, yb), cw - 0.03, (len(GRID_RULES) - 1) * rh + 0.16,
                                boxstyle="round,pad=0,rounding_size=0.03", fc="none", ec=START_C, lw=1.4))
    # right-hand summary
    for cond, _ in blocks:
        met, app = totals[cond]
        yy = first_row[cond] + 2.5 * rh
        ax.text(xs_end + 0.22, yy - 0.09, f"{met}/{app}", fontsize=13, fontweight="bold", va="center",
                color=START_C if cond == "oracle1" else NONE_C)
        ax.text(xs_end + 0.22, yy + 0.13, "rule checks passed", fontsize=7.3, va="center", color=INK2)
    save(fig, "fig1_teaser")
    return totals


# ------------------------------------------------------------------ Sec. 4: where rules live
def fig_where():
    # E1 fading-memory share, rules in the first user message (runs/colab/placement_Qwen3.5-2B_compare.md)
    share = [("R6", .88), ("R1", .71), ("R2", .35), ("R3", .32), ("R9p", .28), ("R15", .26), ("R18", .18),
             ("R17", .15), ("R9", .11), ("R13", .08), ("R13p", .06), ("R10", .03)]
    style = {"R6", "R1", "R2", "R3", "R9p", "R15"}
    fig, ax = plt.subplots(figsize=(HALF, 2.55))
    fig.subplots_adjust(left=0.47, right=0.95, bottom=0.14, top=0.87)
    for i, (r, v) in enumerate(share):
        ax.barh(i, v, 0.7, color=FADE_C if r in style else EXACT_C, zorder=2)
        ax.text(v + 0.015, i, f"{v:.2f}", va="center", fontsize=7, color=INK)
    ax.set_yticks(range(len(share)), [NAMES[r] for r, _ in share], fontsize=7.3, color=INK)
    ax.invert_yaxis()
    clean(ax, grid_y=False, grid_x=True)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .5, 1], ["0", "0.5", "1"])
    ax.set_xlabel("fading-memory share")
    handles = [Line2D([], [], marker="s", ls="", ms=6, color=c) for c in (FADE_C, EXACT_C)]
    ax.legend(handles, ["no exact text", "exact text or input-triggered"], loc="lower left",
              bbox_to_anchor=(-0.95, 1.0), ncol=2, frameon=False, handletextpad=0.2, columnspacing=1.0)
    save(fig, "fig_where")


# ------------------------------------------------------------------ Sec. 4: influence collapses, behaviour flat
def fig_fade():
    # handoff/02_results.md (E2, 12 chats, probes at ages 0, 1, 2, 4, 8, 16, 6 replies each);
    # runs/runs_v1/compare_f0_f2000.md for the filler condition.
    ages = [0, 1, 2, 4, 8, 16]
    eff = {"no filler": [1, .17, .09, .03, .02, .01], "filler (66.8k tokens at 16)": [1, .11, .04, .02, .01, .00]}
    beh = {"no filler": [.48, .43, .43, .43, .45, .44], "filler (66.8k tokens at 16)": [.46, .44, .45, .44, .43, .41]}
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.05))
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.2, top=0.83, wspace=0.25)
    for ax, data, ttl in ((axes[0], eff, "(a) The rule line's own effect on the reply"),
                          (axes[1], beh, "(b) Replies that follow the rule")):
        for (name, ys), ls, col in zip(data.items(), ("-", "--"), (INK, MUTED)):
            ax.plot(ages, ys, ls, color=col, lw=1.4, marker="o", ms=3.2, mec="white", mew=0.8, label=name)
        clean(ax)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_xticks(ages)
        ax.set_xlabel("replies already in the chat (age)")
        title(ax, ttl)
    axes[0].set_ylabel("median, relative to age 0")
    axes[0].annotate("17% after one reply", (1, .17), (3.0, .55), fontsize=7.5, color=INK,
                     arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    axes[0].annotate("1% after 16", (16, .01), (11.5, .3), fontsize=7.5, color=INK,
                     arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    axes[1].set_ylabel("rule checks passed")
    axes[1].legend(loc="upper right", frameon=False, handlelength=2.2)
    save(fig, "fig_fade")


# ------------------------------------------------------------------ Sec. 5: precedent swap
def fig_precedent():
    # runs/runs_v3/precedent_swap_summary.md: second reply, 50 chat-rule pairs
    vals = {"rule line kept": (0.74, 0.19), "rule line removed": (0.51, 0.09)}
    cols = (LOOP_C, REC_C)
    names = ("previous reply met the rule", "broke it")
    fig, ax = plt.subplots(figsize=(HALF, 2.3))
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.12, top=0.84)
    bw, gap = 0.34, 0.03
    for gi, (g, vs) in enumerate(vals.items()):
        for si, v in enumerate(vs):
            x = gi + (si - 0.5) * (bw + gap)
            ax.bar(x, v, bw, color=cols[si], zorder=2)
            ax.text(x, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                    color=INK)
    clean(ax)
    ax.set_xticks(range(len(vals)), list(vals), fontsize=7.5, color=INK)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, .25, .5, .75, 1], ["0", "0.25", "0.50", "0.75", "1"])
    ax.set_ylabel("next reply follows the rule")
    handles = [Line2D([], [], marker="s", ls="", ms=6, color=c) for c in cols]
    ax.legend(handles, names, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False,
              handletextpad=0.2, columnspacing=0.9)
    save(fig, "fig_precedent")


# ------------------------------------------------------------------ Sec. 5: a corrected start persists
def fig_persist():
    turns = range(2, 11)
    pairs = [(s, r) for s in CHATS for r, v in kept("oracle1", s, 1)["labels"].items() if v is True]

    def avg(v):
        v = [x for x in v if x is not None]
        return sum(v) / len(v)

    o1 = [avg([own("oracle1", s, [t], r) for s, r in pairs]) for t in turns]
    op = [avg([own("open", s, [t], r) for s, r in pairs]) for t in turns]
    a, b = 0.86, 0.10  # two-state chain fitted on no control (runs/runs_v5/feedback_loop_summary.md)
    pi = b / (1 - a + b)
    chain = [pi + (1 - pi) * (a - b) ** (t - 1) for t in turns]
    fig, ax = plt.subplots(figsize=(HALF, 2.3))
    fig.subplots_adjust(left=0.17, right=0.75, bottom=0.17, top=0.84)
    ax.plot(turns, o1, color=START_C, lw=1.5, marker="o", ms=3.2, mec="white", mew=0.8)
    ax.plot(turns, op, color=NONE_C, lw=1.5, marker="o", ms=3.2, mec="white", mew=0.8)
    ax.plot(turns, chain, color=INK, lw=0.9, ls="--")
    ax.text(10.3, o1[-1] + 0.07, "first reply\ncorrected", color=INK, va="center", fontsize=7.3)
    ax.text(10.3, op[-1] - 0.04, "no control", color=INK, va="center", fontsize=7.3)
    ax.text(10.3, chain[-1] - 0.01, "one-step\nchain", color=INK, va="center", fontsize=7.3)
    clean(ax)
    ax.set_xlim(1.7, 10.2)
    ax.set_ylim(0, 1)
    ax.set_xticks(list(turns))
    ax.set_yticks([0, .25, .5, .75, 1], ["0", "0.25", "0.50", "0.75", "1"])
    ax.set_xlabel("turn")
    ax.set_ylabel("fresh draws following the rule")
    title(ax, f"Rules the corrected reply met ({len(pairs)} pairs)")
    save(fig, "fig_persist")
    return len(pairs), o1[0], o1[-1], chain[0], chain[-1]


# ------------------------------------------------------------------ Sec. 6: what carries over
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
    fig, ax = plt.subplots(figsize=(HALF, 2.75))
    fig.subplots_adjust(left=0.47, right=0.9, bottom=0.13, top=0.98)
    labels, ys = [], []
    y = 0
    for i, (rule, (g, n, _)) in enumerate(items):
        if i and (rule not in TEMPLATE) and (items[i - 1][0] in TEMPLATE):
            y += 0.7
        col = START_C if rule in TEMPLATE else NONE_C
        ax.barh(y, g, 0.68, color=col, zorder=2)
        ax.text(g + (0.02 if g >= 0 else -0.02), y, f"{g:+.2f}".replace("-", "−"), va="center",
                ha="left" if g >= 0 else "right", fontsize=6.8, color=INK)
        labels.append(NAMES[rule])
        ys.append(y)
        y += 1
    y += 0.7
    ax.barh(y, tests, 0.68, color=MUTED, zorder=2, hatch="////", edgecolor="white", lw=0)
    ax.text(tests - 0.02 if tests < 0 else tests + 0.02, y, f"{tests:+.2f}".replace("-", "−"), va="center",
            ha="right" if tests < 0 else "left", fontsize=6.8, color=INK)
    labels.append("passes its unit tests")
    ys.append(y)
    ax.set_yticks(ys, labels, fontsize=7.1, color=INK)
    ax.invert_yaxis()
    clean(ax, grid_y=False, grid_x=True)
    ax.spines["bottom"].set_visible(False)
    ax.axvline(0, color=AXIS, lw=0.7)
    ax.set_xlim(-0.4, 1.12)
    ax.set_xticks([0, .5, 1], ["0", "+0.5", "+1"])
    ax.set_xlabel("change in later draws (turns 2–10)")
    save(fig, "fig_carry")
    return gains, tests


# ------------------------------------------------------------------ Sec. 6: top-up turns French on
def fig_french():
    loop = rows(RUNS / "loop_Qwen3.5-2B_user_f0/turns.jsonl")
    by = collections.defaultdict(dict)
    for r in loop:
        if r.get("rollout", 0) == 0:
            by[(r["cond"], r["session"])][r["turn"]] = r
    chats = sorted({s for (c, s) in by if "R6" in by[(c, s)][1]["draws"][0]["labels"]})
    series = (("open", "no control", NONE_C), ("early", "best of 4\nat turn 1", START_C),
              ("inject1:R1+R2+R6", "fading-memory\ntop-up", FADE_C))
    fig, ax = plt.subplots(figsize=(HALF, 2.3))
    fig.subplots_adjust(left=0.15, right=0.72, bottom=0.17, top=0.84)
    for cond, name, col in series:
        ys = []
        for t in range(1, 17):
            v = []
            for s in chats:
                xs = [d["labels"]["R6"] for d in by[(cond, s)][t]["draws"] if d["labels"].get("R6") is not None]
                if xs:
                    v.append(sum(xs) / len(xs))
            ys.append(st.mean(v))
        ax.plot(range(1, 17), ys, color=col, lw=1.5)
        ax.text(16.6, ys[-1] - (0.05 if cond == "inject1:R1+R2+R6" else 0) + (0.03 if cond == "early" else 0),
                name, va="center", fontsize=7.3, color=INK)
    clean(ax)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, .5, 1], ["0", "0.5", "1"])
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.set_xlim(0.5, 16.3)
    ax.set_xlabel("turn")
    ax.set_ylabel("draws with comments in French")
    title(ax, f"Comments in French ({len(chats)} chats)")
    save(fig, "fig_french")


# ------------------------------------------------------------------ Sec. 6: cost against quality
# runs/runs_v11/hybrid_intent_drift_runs/routed_Qwen3.5-2B_user/report.md, sections 1 and 1a
POLICIES = [
    # key, label, family colour, hollow (needs hand-written fixers), x (policy FLOPs vs no control), rules, tests
    ("open", "no control", NONE_C, False, 1.00, .38, .61),
    ("oracle1", "fix 1st reply", START_C, True, 1.21, .68, .72),
    ("teach1", "4B writes 1st reply", START_C, False, 1.25, .61, .68),
    ("oracle4", "fix 4 replies", START_C, True, 1.57, .80, .74),
    ("teach4", "4B writes 4 replies", START_C, False, 2.31, .69, .80),
    ("loop", "check every reply", LOOP_C, False, 1.47, .58, .82),
    ("defend", "2B start + defend", LOOP_C, False, 1.54, .57, .91),
    ("monitor", "defend every rule", LOOP_C, False, 1.90, .61, .93),
    ("teach-defend", "4B start + defend", REC_C, False, 1.49, .66, .91),
]
OFFS = {  # label offsets in points, hand-placed per panel
    "rules": {"open": (6, -3), "oracle1": (-6, 6), "teach1": (-5, -2), "oracle4": (6, 3), "teach4": (3, 8),
              "loop": (0, -9), "defend": (6, -2), "monitor": (6, 1), "teach-defend": (6, 5)},
    "tests": {"open": (6, -3), "oracle1": (-6, 6), "teach1": (6, -8), "oracle4": (6, -6), "teach4": (-4, -9),
              "loop": (-6, -8), "defend": (5, -8), "monitor": (6, 4), "teach-defend": (-7, 6)},
}
HA = {"rules": {"oracle1": "right", "teach1": "right", "teach4": "right", "loop": "center"},
      "tests": {"oracle1": "right", "teach4": "right", "loop": "right", "teach-defend": "right"}}


def fig_frontier():
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.55), sharex=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.17, top=0.8, wspace=0.2)
    for ax, key, col, ttl in ((axes[0], "rules", 5, "(a) Rules followed (kept reply)"),
                              (axes[1], "tests", 6, "(b) Kept replies passing their unit tests")):
        for p in POLICIES:
            x, y = p[4], p[col]
            big = p[0] == "teach-defend"
            ax.scatter([x], [y], s=46 if big else 28, zorder=3, lw=1.3,
                       facecolor="white" if p[3] else p[2], edgecolor=p[2] if p[3] else "white")
            dx, dy = OFFS[key][p[0]]
            label = "4B writes\n1st reply" if (key == "rules" and p[0] == "teach1") else p[1]
            ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.9,
                        ha=HA[key].get(p[0], "left"), va="center", color=INK,
                        fontweight="bold" if big else "normal")
        clean(ax, grid_x=True)
        title(ax, ttl)
        ax.set_xlim(0.8, 2.5)
        ax.set_xticks([1, 1.5, 2, 2.5], ["×1.0", "×1.5", "×2.0", "×2.5"])
        ax.set_xlabel("compute per turn (FLOPs, relative to no control)")
    axes[0].set_ylim(0.3, 0.9)
    axes[0].set_yticks([.3, .45, .6, .75, .9], ["0.30", "0.45", "0.60", "0.75", "0.90"])
    axes[1].set_ylim(0.55, 1.0)
    axes[1].set_yticks([.6, .7, .8, .9, 1], ["0.6", "0.7", "0.8", "0.9", "1.0"])
    handles = [Line2D([], [], marker="o", ls="", ms=5, color=c) for c in (NONE_C, START_C, LOOP_C, REC_C)]
    handles.append(Line2D([], [], marker="o", ls="", ms=5, mfc="white", mec=START_C, mew=1.3))
    fig.legend(handles, ["no control", "pay for the start", "check every turn", "start + defend",
                         "uses hand-written rule fixers"],
               loc="upper left", bbox_to_anchor=(0.07, 1.0), ncol=5, frameon=False, handletextpad=0.2,
               columnspacing=1.2)
    save(fig, "fig_frontier")


# ------------------------------------------------------------------ Appendix: defend, per chat
def fig_defend():
    per = {}
    for s in CHATS:
        per[s] = tuple(st.mean(kept(c, s, t)["base_pass"] for t in range(1, 11)) for c in ("loop", "teach-defend"))
    order = sorted(per, key=lambda s: (per[s][1] - per[s][0], per[s][1]))
    fig, ax = plt.subplots(figsize=(HALF, 2.5))
    fig.subplots_adjust(left=0.16, right=0.96, bottom=0.15, top=0.86)
    for i, s in enumerate(order):
        a, b = per[s]
        tie = abs(a - b) < 1e-9
        ax.plot([a, b], [i, i], color=AXIS, lw=1.5, zorder=1, solid_capstyle="round")
        ax.scatter([a], [i - (0.17 if tie else 0)], s=22, color=LOOP_C, zorder=3, edgecolor="white", lw=0.8)
        ax.scatter([b], [i + (0.17 if tie else 0)], s=22, color=REC_C, zorder=3, edgecolor="white", lw=0.8)
    ax.set_yticks(range(len(order)), [f"chat {CHATS.index(s) + 1}" for s in order], fontsize=7)
    clean(ax, grid_y=False, grid_x=True)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(0.4, 1.04)
    ax.set_xticks([.4, .6, .8, 1], ["0.4", "0.6", "0.8", "1.0"])
    ax.set_xlabel("kept replies passing their tests (10 turns)")
    handles = [Line2D([], [], marker="o", ls="", ms=5, color=c) for c in (LOOP_C, REC_C)]
    ax.legend(handles, ["check every reply", "4B start + defend"], loc="lower left", bbox_to_anchor=(-0.03, 1.0),
              ncol=2, frameon=False, handletextpad=0.2, columnspacing=1.0)
    save(fig, "fig_defend")
    better = sum(b > a for a, b in per.values())
    worse = sum(b < a for a, b in per.values())
    return better, len(per) - better - worse, worse


if __name__ == "__main__":
    print("teaser rule checks (met, applicable):", fig_teaser())
    fig_where()
    fig_fade()
    fig_precedent()
    print("persist (pairs, oracle1 t2, t10, chain t2, t10):", [round(x, 2) for x in fig_persist()])
    gains, tests = fig_carry()
    print("carry-over", {k: round(v[0], 2) for k, v in gains.items()}, "tests", round(tests, 3))
    fig_french()
    fig_frontier()
    print("defend per chat better / same / worse:", fig_defend())
