"""Report for scripts/push_analysis.py: does the fading-memory top-up push toward the rule, away from the other
rules and from correct code, and at what strength would it flip a reply?

    PYTHONPATH=. uv run python scripts/push_report.py <push_dir> [<loop_dir>] [--ordinary]

--ordinary keeps only pool replies written by the non-top-up strategies (open, loop, early, restate). A top-up
context favours the replies the top-up runs produced (its "home" replies, which are more often broken), so pushes
measured on the full pool mix the top-up's preference among ordinary replies with that home advantage. The
ordinary pool is the clean measure of direction; the full pool shows the home advantage.

Measures (all in bits, from code lengths ℓ of the stored pool replies; P = pool replies following rule r, Q = those
breaking it, at one chat and turn; a unit needs at least one of each):
  push_r(c vs ref)  = mean_Q[ℓ_c − ℓ_ref] − mean_P[ℓ_c − ℓ_ref]
                      how much context c, relative to ref, raises the cost of breaking r over following it
                      (> 0: toward the rule). The rule's line: c = F, ref = A:r. A top-up: c = edit, ref = F.
  L_r(c)            = log2 mean_P 2^−ℓ_c − log2 mean_Q 2^−ℓ_c
                      the pool-restricted log-odds that the model writes a reply following r (> 0: following is
                      likelier). L_r(F) is the margin a top-up must overcome.
  γ*_r              the smallest strength at which L_r(own:r@γ) ≥ 0, linear between measured strengths (0 = F)
Correctness uses the same formulas with P = replies passing their base tests. Intervals: 95% bootstrap over chats.
With <loop_dir>, the predicted log-odds at turn 1 are checked against the pass rates the top-up runs produced.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

FADING, EXACT = ["R1", "R2", "R6"], ["R9", "R10", "R13", "R18"]
OTHER = ["R3", "R9p", "R13p", "R15", "R17"]
ORDER = FADING + ["R3", "R9p", "R15"] + ["R18", "R17", "R9", "R13", "R13p", "R10"]
NAMES = {"R1": "lines ≤ 60", "R2": "no loops", "R6": "French comments", "R3": "type annotations",
         "R9p": "docstring in every function", "R15": "if has else", "R18": "project tag", "R17": "# reply N",
         "R9": "docstring starts Return", "R13": "raise on empty", "R13p": "return None on empty", "R10": "# end"}
B = 2000
ORDINARY = ("open#", "loop#", "early#", "restate#")
KEEP = {"ordinary": False}  # set by --ordinary


def rows(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def boot(per: dict, seed: int = 0) -> tuple[float, float, float, int]:
    """Mean over all values, 95% interval resampling chats; per = {chat: [values]}."""
    keys = [k for k, v in per.items() if v]
    vals = [x for k in keys for x in per[k]]
    if not vals:
        return float("nan"), float("nan"), float("nan"), 0
    rng = random.Random(seed)
    bs = sorted(st.mean([x for _ in keys for x in per[rng.choice(keys)]]) for _ in range(B))
    return st.mean(vals), bs[int(0.025 * B)], bs[int(0.975 * B) - 1], len(keys)


def fmt(t, d=2) -> str:
    e, lo, hi, n = t
    if n == 0 or math.isnan(e):
        return "–"
    return f"{e:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]" if n > 1 else f"{e:+.{d}f}"


def sets(rec, rule):
    lab = [p["labels"].get(rule) for p in rec["pool"]] if rule != "correct" else [p["base_pass"] for p in rec["pool"]]
    ok = [not KEEP["ordinary"] or p["src"].startswith(ORDINARY) for p in rec["pool"]]
    P = [i for i, v in enumerate(lab) if v is True and ok[i]]
    Q = [i for i, v in enumerate(lab) if v is False and ok[i]]
    return (P, Q) if P and Q else (None, None)


def push(rec, rule, c, ref):
    P, Q = sets(rec, rule)
    if P is None or c not in rec["ell"] or ref not in rec["ell"]:
        return None
    lc, lr = rec["ell"][c], rec["ell"][ref]
    return st.mean(lc[i] - lr[i] for i in Q) - st.mean(lc[i] - lr[i] for i in P)


def lme(xs):  # log2 mean 2^x
    m = max(xs)
    return m + math.log2(st.mean(2 ** (x - m) for x in xs))


def logodds(rec, rule, c):
    P, Q = sets(rec, rule)
    if P is None or c not in rec["ell"]:
        return None
    lc = rec["ell"][c]
    return lme([-lc[i] for i in P]) - lme([-lc[i] for i in Q])


def gammas(rec, prefix):
    out = []
    for k in rec["ell"]:
        m = re.fullmatch(re.escape(prefix) + r"@([\d.]+)", k)
        if m:
            out.append(float(m.group(1)))
    return sorted(out)


def gamma_star(rec, rule, prefix):
    """Smallest γ with L ≥ 0 on the measured curve (γ = 0 is F); inf if never."""
    pts = [(0.0, logodds(rec, rule, "F"))] + [(g, logodds(rec, rule, f"{prefix}@{g:g}")) for g in gammas(rec, prefix)]
    if any(v is None for _, v in pts):
        return None
    if pts[0][1] >= 0:
        return 0.0
    for (g0, v0), (g1, v1) in itertools.pairwise(pts):
        if v1 >= 0:
            return g0 + (g1 - g0) * (-v0) / (v1 - v0)
    return math.inf


def segments(tokens: list[str]) -> list[str]:
    """Label each token: prose (outside code), comment, docstring, code, end (the end-of-turn token)."""
    text, bounds = "", []
    for t in tokens:
        bounds.append((len(text), len(text) + len(t)))
        text += t
    lab = ["prose"] * len(text)
    in_code = in_doc = in_com = False
    i = 0
    while i < len(text):
        if text.startswith("```", i):
            in_code, in_doc, in_com = not in_code, False, False
            for k in range(i, min(i + 3, len(text))):
                lab[k] = "code" if in_code else "prose"
            i += 3
            continue
        ch = text[i]
        if in_code:
            if in_com:
                if ch == "\n":
                    in_com = False
                lab[i] = "comment" if in_com else "code"
            elif text.startswith('"""', i) or text.startswith("'''", i):
                in_doc = not in_doc
                for k in range(i, i + 3):
                    lab[k] = "docstring"
                i += 3
                continue
            elif in_doc:
                lab[i] = "docstring"
            elif ch == "#":
                in_com = True
                lab[i] = "comment"
            else:
                lab[i] = "code"
        i += 1
    out = []
    for (a, b), t in zip(bounds, tokens):
        if b == a or t == "<|im_end|>":
            out.append("end")
            continue
        seg = [lab[k] for k in range(a, b)]
        out.append(max(set(seg), key=seg.count))
    return out


def main(run: Path, loop: Path | None) -> None:
    recs = rows(run / "push.jsonl")
    cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    chats = sorted({r["session"] for r in recs})
    turns = sorted({r["turn"] for r in recs})
    print(f"# Push analysis: {run}\n")
    print(f"Model {cfg.get('model', '?')}, code {cfg.get('code_version', '?')}. {len(chats)} chats, probe turns "
          f"{turns}, {len(recs)} (chat, turn) units, pool ≤ {cfg.get('pool', '?')} stored replies each "
          f"(mean {st.mean(len(r['pool']) for r in recs):.1f}). Contexts: F (no control), A:r (rule r's line "
          "removed), all@γ (all-rules top-up), own:r@γ (rule r's own footprint), rand@γ (random edit, same size as "
          "all@γ). Values: push in bits toward following the rule (> 0) unless stated; [95% CI over chats].\n")
    print(f"**Pool: {'ordinary replies only (open, loop, early, restate)' if KEEP['ordinary'] else 'all stored replies, including those the top-up runs wrote'}.** Sections 1–4 and 6 use it; sections 5, 7 and 8 do not depend on it.\n")

    all_g = gammas(recs[0], "all")
    own_g = gammas(recs[0], f"own:{recs[0]['rules'][0]}")
    rand_g = gammas(recs[0], "rand")

    # ------------------------------------------------------------ 1. push toward each rule
    print("## 1. Push toward each rule, all probe turns\n")
    print("A unit counts when the pool holds replies both following and breaking the rule. *Rule's line*: what "
          "the rule's own text adds (F vs A:r), for scale.\n")
    cols = [("rule's line", "F", "A:{r}")] + [(f"all ×{g:g}", f"all@{g:g}", "F") for g in all_g] + \
           [(f"own ×{g:g}", f"own:{{r}}@{g:g}", "F") for g in own_g]
    print("| rule | units | " + " | ".join(c[0] for c in cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    group_vals = {g: defaultdict(lambda: defaultdict(list)) for g in ("fading", "exact", "other")}
    for rid in ORDER:
        per = {c[0]: defaultdict(list) for c in cols}
        n = 0
        for rec in recs:
            if rid not in rec["rules"]:
                continue
            got = False
            for name, c, ref in cols:
                v = push(rec, rid, c.format(r=rid), ref.format(r=rid))
                if v is not None:
                    per[name][rec["session"]].append(v)
                    grp = "fading" if rid in FADING else "exact" if rid in EXACT else "other"
                    group_vals[grp][name][rec["session"]].append(v)
                    got = True
            n += got
        print(f"| {NAMES[rid]} ({rid}) | {n} | " + " | ".join(fmt(boot(per[c[0]]), 1) for c in cols) + " |")
    for grp, rules_ in (("fading", FADING), ("exact", EXACT), ("other", OTHER)):
        print(f"| **{grp} ({', '.join(rules_)})** | | " + " | ".join(fmt(boot(group_vals[grp][c[0]]), 1)
                                                                    for c in cols) + " |")

    # ------------------------------------------------------------ 2. by turn
    print("\n## 2. By probe turn: the rule's line vs a top-up of the rule's own footprint (×1)\n")
    print("| rules | " + " | ".join(f"turn {t}: line / own ×1" for t in turns) + " |")
    print("|---|" + "---|" * len(turns))
    for grp, rules_ in (("fading", FADING), ("exact", EXACT), ("other", OTHER)):
        cells = []
        for t in turns:
            a_, b_ = defaultdict(list), defaultdict(list)
            for rec in recs:
                if rec["turn"] != t:
                    continue
                for rid in rules_:
                    if rid in rec["rules"]:
                        x, y = push(rec, rid, "F", f"A:{rid}"), push(rec, rid, f"own:{rid}@1", "F")
                        if x is not None:
                            a_[rec["session"]].append(x)
                        if y is not None:
                            b_[rec["session"]].append(y)
            ea, eb = boot(a_), boot(b_)
            cells.append(f"{ea[0]:+.1f} / {eb[0]:+.1f}" if ea[3] and eb[3] else "–")
        print(f"| {grp} | " + " | ".join(cells) + " |")

    # ------------------------------------------------------------ 3. collateral
    print("\n## 3. Collateral: push on the chat's other rules and on correct code\n")
    print("Other rules: a top-up of rule r's own footprint, measured on the other rules of the same chat. Correct "
          "code: P = replies passing their base tests. Negative = pushes away.\n")
    edits = [f"all@{g:g}" for g in all_g] + [f"own@{g:g}" for g in own_g]
    print("| edit | on the chat's other rules | on correct code |\n|---|---|---|")
    for e in edits:
        oth, cor = defaultdict(list), defaultdict(list)
        for rec in recs:
            if e.startswith("own@"):
                g = e.split("@")[1]
                for rid in rec["rules"]:
                    for r2 in rec["rules"]:
                        if r2 != rid:
                            v = push(rec, r2, f"own:{rid}@{g}", "F")
                            if v is not None:
                                oth[rec["session"]].append(v)
                    v = push(rec, "correct", f"own:{rid}@{g}", "F")
                    if v is not None:
                        cor[rec["session"]].append(v)
            else:
                for r2 in rec["rules"]:
                    v = push(rec, r2, e, "F")
                    if v is not None:
                        oth[rec["session"]].append(v)
                v = push(rec, "correct", e, "F")
                if v is not None:
                    cor[rec["session"]].append(v)
        label = e.replace("own@", "own footprint ×").replace("all@", "all rules ×")
        note = "" if e.startswith("own@") else " (all rules of the chat)"
        print(f"| {label} | {fmt(boot(oth), 1)}{note} | {fmt(boot(cor), 1)} |")

    print("\nHow much each edit disturbs every reply: mean change in code length over the whole pool (bits per "
          "reply, and per token), vs F. A random edit with the same per-head norms is the baseline.\n")
    print("| edit | bits per reply | bits per token |\n|---|---|---|")
    dist_edits = [f"all@{g:g}" for g in all_g] + [f"own@{g:g}" for g in own_g] + [f"rand@{g:g}" for g in rand_g]
    for e in dist_edits:
        per, pt = defaultdict(list), defaultdict(list)
        for rec in recs:
            names = [f"own:{r}@{e.split('@')[1]}" for r in rec["rules"]] if e.startswith("own@") else [e]
            for nm in names:
                if nm not in rec["ell"]:
                    continue
                for i, x in enumerate(rec["ell"][nm]):
                    d = x - rec["ell"]["F"][i]
                    per[rec["session"]].append(d)
                    pt[rec["session"]].append(d / rec["pool"][i]["n_tokens"])
        label = e.replace("own@", "own footprint ×").replace("all@", "all rules ×").replace("rand@", "random ×")
        print(f"| {label} | {fmt(boot(per), 1)} | {fmt(boot(pt), 3)} |")

    # ------------------------------------------------------------ 4. calibration
    print("\n## 4. Strength needed: margin, push per unit, and γ* per rule (own footprint)\n")
    print("Margin L(F): pool log-odds of following the rule with no control (< 0: breaking it is likelier). γ*: "
          "smallest own-footprint strength with L ≥ 0 (0 if already ≥ 0; > max if never within the measured range). "
          "Medians over units.\n")
    print("| rule | units | margin L(F), turn 1 | margin L(F), later turns | slope: ΔL per unit γ (own ×1) | "
          "γ* median | γ* ≤ 1 | γ* ≤ 2 | γ* ≤ max | correct-code push at own ×1 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    gmax = max(own_g) if own_g else float("nan")
    for rid in ORDER:
        m1, ml, sl, gs, cp = [], [], [], [], []
        for rec in recs:
            if rid not in rec["rules"]:
                continue
            L0 = logodds(rec, rid, "F")
            if L0 is None:
                continue
            (m1 if rec["turn"] == 1 else ml).append(L0)
            L1 = logodds(rec, rid, f"own:{rid}@1")
            if L1 is not None:
                sl.append(L1 - L0)
            g = gamma_star(rec, rid, f"own:{rid}")
            if g is not None:
                gs.append(g)
            c = push(rec, "correct", f"own:{rid}@1", "F")
            if c is not None:
                cp.append(c)
        if not gs:
            print(f"| {NAMES[rid]} ({rid}) | 0 |" + " – |" * 8)
            continue
        med = st.median(gs)
        def fr(x, gs=gs):
            return f"{sum(g <= x for g in gs) / len(gs):.2f}"
        cells = [f"{st.median(m1):+.1f}" if m1 else "–", f"{st.median(ml):+.1f}" if ml else "–",
                 f"{st.median(sl):+.1f}" if sl else "–", "> max" if math.isinf(med) else f"{med:.2f}",
                 fr(1), fr(2), fr(gmax), f"{st.median(cp):+.1f}" if cp else "–"]
        print(f"| {NAMES[rid]} ({rid}) | {len(gs)} | " + " | ".join(cells) + " |")

    # ------------------------------------------------------------ 4b. strength that matches the rule's own line
    print("\n## 4b. Strength at which a rule's own top-up pushes as hard as the rule's line\n")
    print("Push per unit γ: least-squares slope through the origin of the own-footprint push at the measured "
          "strengths. γ_match = the rule's line push / that slope [95% CI over chats]: the strength that adds as "
          "much as the rule's text does. 'No push': slope ≤ 0.15 bits per unit. Correct code: push of the own top-up "
          "on replies passing their tests.\n")
    print("| rule | push per unit γ | ×2/×1, ×4/×1 | rule's line push | γ_match | correct code at ×1 / ×2 / ×4 |")
    print("|---|---|---|---|---|---|")

    def match(per, sess):
        line = [x for c in sess for x in per[c]["line"]]
        num = sum(g * x for c in sess for g in own_g for x in per[c][g])
        den = sum(g * g * len(per[c][g]) for c in sess for g in own_g)
        slope = num / den if den else float("nan")
        return (st.mean(line) / slope if line and slope > 0 else math.inf), slope, (st.mean(line) if line else math.nan)

    for rid in ORDER:
        per = defaultdict(lambda: defaultdict(list))
        for rec in recs:
            if rid not in rec["rules"]:
                continue
            c = rec["session"]
            v = push(rec, rid, "F", f"A:{rid}")
            if v is not None:
                per[c]["line"].append(v)
            for g in own_g:
                v = push(rec, rid, f"own:{rid}@{g:g}", "F")
                if v is not None:
                    per[c][g].append(v)
                v = push(rec, "correct", f"own:{rid}@{g:g}", "F")
                if v is not None:
                    per[c][f"c{g:g}"].append(v)
        sess = [c for c in per if per[c]["line"] and any(per[c][g] for g in own_g)]
        if not sess:
            continue
        gm, slope, line = match(per, sess)
        rng = random.Random(0)
        bs = sorted(match(per, [rng.choice(sess) for _ in sess])[0] for _ in range(B))
        mean_at = {g: st.mean(x) if (x := [v for c in sess for v in per[c][g]]) else math.nan for g in own_g}
        g0 = own_g[0]
        lin = ", ".join(f"{mean_at[g] / mean_at[g0]:.1f}" for g in own_g[1:]) if abs(mean_at[g0]) > 0.3 else "–"
        if slope <= 0.15:
            gtxt = "no push"
        elif line <= 0:
            gtxt = "the line itself does not push"
        else:
            lo, hi = bs[int(0.025 * B)], bs[int(0.975 * B) - 1]
            gtxt = f"{gm:.1f} [{lo:.1f}, {'∞' if math.isinf(hi) else f'{hi:.1f}'}]"
        cc = " / ".join(f"{st.mean(x):+.1f}" if (x := [v for c in sess for v in per[c][f'c{g:g}']]) else "–"
                        for g in own_g)
        print(f"| {NAMES[rid]} ({rid}) | {slope:+.2f} | {lin} | {line:+.1f} | {gtxt} | {cc} |")

    # ------------------------------------------------------------ 5. validation against the generation runs
    if loop is not None and (loop / "turns.jsonl").exists():
        print("\n## 5. Does the predicted log-odds match what generation did? (turn 1, all-rules top-ups)\n")
        print("Predicted: L_r(all@γ) at turn 1. Observed: share of the 4 draws following r at turn 1 in the "
              "inject<γ> run (same chat, same first message; the history is empty at turn 1, so the contexts match "
              "exactly).\n")
        obs = {}
        for r in rows(loop / "turns.jsonl"):
            if r["turn"] == 1 and r["rollout"] == 0 and (r["cond"] == "open" or re.fullmatch(r"inject[\d.]+", r["cond"])):
                g = 0.0 if r["cond"] == "open" else float(r["cond"][6:])
                for rid in r["draws"][0]["labels"]:
                    v = [d["labels"][rid] for d in r["draws"] if d["labels"][rid] is not None]
                    if v:
                        obs[(r["session"], rid, g)] = sum(v) / len(v)
        pts = []
        for rec in recs:
            if rec["turn"] != 1:
                continue
            for rid in rec["rules"]:
                for g in [0.0] + all_g:
                    L = logodds(rec, rid, "F" if g == 0 else f"all@{g:g}")
                    o = obs.get((rec["session"], rid, g))
                    if L is not None and o is not None:
                        pts.append((L, o, rid))
        if pts:
            pos = [o for L, o, _ in pts if L >= 0]
            neg = [o for L, o, _ in pts if L < 0]

            def rank(xs):
                order = sorted(range(len(xs)), key=lambda i: xs[i])
                rk = [0.0] * len(xs)
                i = 0
                while i < len(order):
                    j = i
                    while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
                        j += 1
                    for k in range(i, j + 1):
                        rk[order[k]] = (i + j) / 2
                    i = j + 1
                return rk
            ra, rb = rank([p[0] for p in pts]), rank([p[1] for p in pts])
            ma, mb = st.mean(ra), st.mean(rb)
            num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
            den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) or float("nan")
            print(f"- {len(pts)} (chat, rule, strength) points. Observed pass rate when L ≥ 0: "
                  f"{st.mean(pos):.2f} (n={len(pos)}); when L < 0: {st.mean(neg):.2f} (n={len(neg)})." if pos and neg
                  else f"- {len(pts)} points.")
            print(f"- Rank correlation between predicted L and the observed pass rate: {num / den:+.2f}.")

    # ------------------------------------------------------------ 6. where the push lands
    print("\n## 6. Where the push lands: share of each push by part of the reply (own footprint ×1; rule's line)\n")
    print("Per unit, the push is split over the reply's tokens (per-token code-length change, same P/Q formula per "
          "part); shares are of the summed absolute push.\n")
    parts = ["comment", "docstring", "code", "prose", "end"]
    print("| rule | edit | " + " | ".join(parts) + " |\n|---|---|" + "---|" * len(parts))
    for rid in ORDER:
        for lab, c, ref in (("own ×1", f"own:{rid}@1", "F"), ("rule's line", "F", f"A:{rid}")):
            tot = defaultdict(float)
            for rec in recs:
                if rid not in rec["rules"] or c not in rec.get("tok", {}) or ref not in rec.get("tok", {}):
                    continue
                P, Q = sets(rec, rid)
                if P is None:
                    continue
                for grp, sign in ((Q, 1 / len(Q)), (P, -1 / len(P))):
                    for i in grp:
                        segs = segments(rec["tokens"][i])
                        for sg, a_, b_ in zip(segs, rec["tok"][c][i], rec["tok"][ref][i]):
                            tot[sg] += sign * (a_ - b_)
            s = sum(abs(v) for v in tot.values())
            if s > 0:
                print(f"| {NAMES[rid]} ({rid}) | {lab} | " + " | ".join(f"{tot[p] / s:+.2f}" for p in parts) + " |")

    # ------------------------------------------------------------ 7. activations
    print("\n## 7. Activations: does the top-up move the residual stream the way the rule's line does?\n")
    print("Per layer, cosine between the residual-stream change a top-up causes on the probe reply (h_c − h_F) and "
          "the change the rule's line causes (h_F − h_A:r), over all reply tokens; mean over units. Ratio: norm of "
          "the top-up's change over the rule's change.\n")
    nl = len(next(iter(next(iter(recs[0]["cos"].values())).values())))
    bands = [(a, min(a + 6, nl)) for a in range(0, nl, 6)]
    print("| top-up, measured against | " + " | ".join(f"layers {a + 1}–{b}: cos / ratio" for a, b in bands) + " |")
    print("|---|" + "---|" * len(bands))

    def band_row(label, pairs):
        cells = []
        for a, b in bands:
            cs = [x for rec, e, r in pairs for x in rec["cos"][e][r][a:b] if not math.isnan(x)]
            rs = [x for rec, e, r in pairs for x in rec["ratio"][e][r][a:b]]
            cells.append(f"{st.mean(cs):+.2f} / {st.median(rs):.2f}" if cs else "–")
        print(f"| {label} | " + " | ".join(cells) + " |")

    g1 = own_g[0] if own_g else 1
    for grp, rules_ in (("fading", FADING), ("exact", EXACT), ("other", OTHER)):
        band_row(f"own ×{g1:g}, its own rule ({grp})",
                 [(rec, f"own:{r}@{g1:g}", r) for rec in recs for r in rec["rules"] if r in rules_])
    band_row(f"own ×{g1:g}, another rule of the chat",
             [(rec, f"own:{r}@{g1:g}", r2) for rec in recs for r in rec["rules"] for r2 in rec["rules"] if r2 != r])
    for grp, rules_ in (("fading", FADING), ("exact", EXACT)):
        band_row(f"all ×1, {grp} rules", [(rec, "all@1", r) for rec in recs for r in rec["rules"] if r in rules_
                                          and "all@1" in rec["cos"]])
    if rand_g:
        band_row(f"random ×{rand_g[0]:g}, any rule", [(rec, f"rand@{rand_g[0]:g}", r) for rec in recs
                                                      for r in rec["rules"]])

    # ------------------------------------------------------------ 8. the trace now vs the trace injected
    print("\n## 8. The rule's trace in the DeltaNet state now vs the trace the top-up adds\n")
    print("Per rule: footprint now = S_F − S_A:r at the end of the prompt; injected = ΔS₀(r) (end of the rules "
          "block, turn 1). Cosine per GDN layer (all heads), and norms relative to ‖S_F‖; medians over (chat, rule, "
          "layer).\n")
    print("| probe turn | cos(now, injected) | ‖now‖/‖S‖ | ‖injected‖/‖S‖ |\n|---|---|---|---|")
    for t in turns:
        cs, rn, ri = [], [], []
        for rec in recs:
            if rec["turn"] == t:
                for v in rec["state"].values():
                    cs += [x for x in v["cos"] if not math.isnan(x)]
                    rn += v["rel_now"]
                    ri += v["rel_injected"]
        if cs:
            print(f"| {t} | {st.median(cs):+.2f} | {st.median(rn):.3f} | {st.median(ri):.3f} |")


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    KEEP["ordinary"] = "--ordinary" in sys.argv
    main(Path(args[0]), Path(args[1]) if len(args) > 1 else None)
