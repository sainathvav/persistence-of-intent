"""Summarize an E2 run: behaviour by age, lock-in vs precedent, the rule's own effect and its pathway split
by age, GDN decay / erase / refresh accounting, and attention mass on the rule's bullet.

    uv run python scripts/e2_report.py runs/e2_Qwen3.5-2B_user_f0 [runs/tx_Qwen3.5-2B_user_f0]

The transcript directory (optional) enables the precedent analysis: each transcript reply is re-checked
here (so a partial turns.jsonl does not matter), and probes at age k are grouped by whether transcript
reply 1 / reply k met the rule.
"""

from __future__ import annotations

import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from hid import sessions as S
from hid.checks import analyze
from hid.requirements import BY_ID, evaluate


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path)] if path.exists() else []


def fmt(x, d=2):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def median(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def main(run: Path, tx: Path | None) -> None:
    samples, eff, gdn, attn = (rows(run / f) for f in ("samples.jsonl", "effects.jsonl", "gdn.jsonl", "attn.jsonl"))
    ages = sorted({r["age"] for r in samples})
    reqs = [r for r in BY_ID if any(r in s["labels"] for s in samples)]
    print(f"# E2 report: {run}\n\n{len({s['session'] for s in samples})} sessions, ages {ages}, "
          f"{len(samples)} probe replies\n")

    # ---------------------------------------------------------------- A. behaviour by age
    rate = defaultdict(list)  # (session, req, age) -> labels
    for s in samples:
        for rid, lab in s["labels"].items():
            if lab is not None:
                rate[(s["session"], rid, s["age"])].append(lab)
    p = {k: sum(v) / len(v) for k, v in rate.items()}
    print("## A. Behaviour: pass rate by age (pooled over sessions; applicable replies)\n")
    print("| req | " + " | ".join(f"age {a}" for a in ages) + " |")
    print("|---|" + "---|" * len(ages))
    for rid in reqs:
        cells = []
        for a in ages:
            labs = [x for (s_, r_, a_), v in rate.items() if r_ == rid and a_ == a for x in v]
            cells.append(f"{sum(labs) / len(labs):.2f}" if labs else "–")
        print(f"| {rid} | " + " | ".join(cells) + " |")

    # lock-in: after age 1, does a (session, rule) stay near all-or-nothing?
    traj = defaultdict(dict)
    for (sid, rid, a), v in p.items():
        traj[(sid, rid)][a] = v
    later = [a for a in ages if a >= 1]
    n_lock = n_tot = 0
    jump0, drift_after = [], []
    for key, t in traj.items():
        if 0 in t and 1 in t:
            jump0.append(abs(t[1] - t[0]))
        vals = [t[a] for a in later if a in t]
        if len(vals) >= 3:
            n_tot += 1
            n_lock += all(v <= 1 / 6 for v in vals) or all(v >= 5 / 6 for v in vals)
            drift_after += [abs(v - vals[0]) for v in vals[1:]]
    ext0 = [t[0] for t in traj.values() if 0 in t]
    ext1 = [t[1] for t in traj.values() if 1 in t]
    is_ext = lambda v: v <= 1 / 6 or v >= 5 / 6
    print(f"\n**Lock-in.** (session, rule) pairs with every age ≥ 1 at ≤ 1/6 or every age ≥ 1 at ≥ 5/6: "
          f"{n_lock}/{n_tot} ({n_lock / max(n_tot, 1):.0%}).")
    print(f"Share of pairs at an extreme (≤ 1/6 or ≥ 5/6): age 0 {sum(map(is_ext, ext0)) / len(ext0):.0%}, "
          f"age 1 {sum(map(is_ext, ext1)) / len(ext1):.0%}.")
    print(f"Mean |change| age 0 → 1: {mean(jump0):.2f}; mean |change| from age 1 to later ages: "
          f"{mean(drift_after):.2f}.\n")

    # ---------------------------------------------------------------- B. precedent
    if tx is not None and (tx / "sessions.jsonl").exists():
        ss = {s.id: s for s in S.load(tx / "sessions.jsonl")}
        tlab: dict[tuple[str, int], dict] = {}
        for sid, s in ss.items():
            for t, reply in enumerate(s.replies, start=1):
                prob = s.problem(t)
                tlab[(sid, t)] = evaluate(analyze(reply, prob), prob, s.ctx(t), s.reqs)
        have = {sid for sid, s in ss.items() if s.replies}
        print(f"## B. Precedent: probe pass rate at age k ≥ 1 vs the transcript's own replies\n\n"
              f"Transcripts available for {len(have)} session(s): {sorted(have)}. Transcript replies are "
              f"re-checked here.\n")
        groups = defaultdict(list)
        disagree = defaultdict(list)
        for (sid, rid, a), v in p.items():
            if a < 1 or sid not in have or (sid, a) not in tlab:
                continue
            first, last = tlab[(sid, 1)].get(rid), tlab[(sid, a)].get(rid)
            if first is not None:
                groups[("first", first)].append(v)
            if last is not None:
                groups[("last", last)].append(v)
            if first is not None and last is not None and first != last:
                disagree[("last", last)].append(v)
        print("| grouping | transcript reply met the rule | n probes | mean probe pass rate |")
        print("|---|---|---|---|")
        for which in ("first", "last"):
            for lab in (True, False):
                v = groups.get((which, lab), [])
                name = "reply 1" if which == "first" else "reply k (most recent)"
                print(f"| {name} | {lab} | {len(v)} | {fmt(mean(v))} |")
        for lab in (True, False):
            v = disagree.get(("last", lab), [])
            print(f"| reply 1 ≠ reply k, grouped by reply k | {lab} | {len(v)} | {fmt(mean(v))} |")
        print()

    # ---------------------------------------------------------------- C. the rule's own effect by age
    per = defaultdict(list)  # (req, age, session) -> effect rows
    for r in eff:
        per[(r["req"], r["age"], r["session"])].append(r)

    def sess_stats(rs):
        kl = sum(r["v_kl"]["F"] for r in rs)
        return {"kl": kl / len(rs), "iw": st.mean(r["v"]["F"] for r in rs),
                "share": (sum(r["phi_G_kl"] for r in rs) / kl) if kl > 1e-6 else None}

    stats = {k: sess_stats(v) for k, v in per.items()}
    base = {(rid, sid): stats[(rid, 0, sid)]["kl"] for (rid, a, sid) in stats if a == 0}
    print("## C. The rule's own effect (same transcript, with vs without the rule)\n")
    print("Per reply, KL(F||A) summed over the reply's tokens, in bits; median over sessions. 'rel. to age 0' is the "
          "median over sessions of effect(k) / effect(0).\n")
    print("| req | " + " | ".join(f"age {a}" for a in ages) + " | rel. to age 0 at the last age |")
    print("|---|" + "---|" * (len(ages) + 1))
    for rid in reqs:
        cells = [fmt(median([v["kl"] for (r_, a_, s_), v in stats.items() if r_ == rid and a_ == a]), 1) for a in ages]
        rel = [stats[(rid, ages[-1], sid)]["kl"] / b for (r_, sid), b in base.items()
               if r_ == rid and b > 1e-6 and (rid, ages[-1], sid) in stats]
        print(f"| {rid} | " + " | ".join(cells) + f" | {fmt(median(rel))} |")
    print("\nGDN share of the effect (KL Shapley, ratio of sums per session; median over sessions):\n")
    print("| req | " + " | ".join(f"age {a}" for a in ages) + " |")
    print("|---|" + "---|" * len(ages))
    for rid in reqs:
        cells = [fmt(median([v["share"] for (r_, a_, s_), v in stats.items() if r_ == rid and a_ == a])) for a in ages]
        print(f"| {rid} | " + " | ".join(cells) + " |")
    allrel = defaultdict(list)
    for (rid, a, sid), v in stats.items():
        b = base.get((rid, sid))
        if b and b > 1e-6:
            allrel[a].append(v["kl"] / b)
    allshare = defaultdict(list)
    for (rid, a, sid), v in stats.items():
        allshare[a].append(v["share"])
    print("\nAll rules pooled: median effect relative to age 0, and median GDN share\n")
    print("| | " + " | ".join(f"age {a}" for a in ages) + " |")
    print("|---|" + "---|" * len(ages))
    print("| effect / effect(age 0) | " + " | ".join(fmt(median(allrel[a])) for a in ages) + " |")
    print("| GDN share | " + " | ".join(fmt(median(allshare[a])) for a in ages) + " |")

    # ---------------------------------------------------------------- D. GDN accounting
    if gdn:
        print("\n## D. GDN footprint of the rule: decay, erase, refresh (resolved heads only)\n")
        print("Per (probe, rule): heads weighted by their initial footprint |dS0|, keeping only heads whose predicted "
              "remaining footprint is above float32 resolution (|dS|/|S| ≥ 1e-6). 'transported' = decay + erase "
              "(nats): what D1 predicts for the initial footprint alone. 'true' = log(|dS_true| / |dS0|). "
              "'refresh' = true − transported: how much more survives than the initial footprint, i.e. what "
              "attention keeps re-writing. 'share' = |dS_true| / |S| (what the normalized readout sees).\n")
        acc = defaultdict(lambda: defaultdict(list))
        for r in gdn:
            num = defaultdict(float)
            W = 0.0
            for L in r["layers"]:
                for h in range(len(L["n0"])):
                    w, d, e, tr = L["n0"][h], L["decay"][h], L["erase"][h], L["true_ratio"][h]
                    relT = L.get("relT", [None] * len(L["n0"]))[h]
                    if "resolved" in L:
                        ok = L["resolved"][h]
                    else:  # older runs: pred |dS|/|S| = exp(decay + erase) * relT / true_ratio
                        ok = tr > 0 and relT and math.exp(max(d + e, -700)) * relT / tr >= 1e-6
                    if not ok or w <= 0 or tr <= 0:
                        continue
                    W += w
                    num["decay"] += w * d
                    num["erase"] += w * e
                    num["true"] += w * math.log(tr)
                    num["share"] += w * (relT or 0.0)
                    num["frac_resolved"] += w
            if W > 0:
                for k_ in ("decay", "erase", "true", "share"):
                    acc[r["age"]][k_].append(num[k_] / W)
                acc[r["age"]]["refresh"].append((num["true"] - num["decay"] - num["erase"]) / W)
        print("| age | decay (nats) | erase (nats) | transported | true | refresh | share |dS|/|S| |")
        print("|---|---|---|---|---|---|---|")
        for a in sorted(acc):
            d_, e_, t_ = median(acc[a]["decay"]), median(acc[a]["erase"]), median(acc[a]["true"])
            print(f"| {a} | {fmt(d_)} | {fmt(e_)} | {fmt(d_ + e_)} | {fmt(t_)} | {fmt(median(acc[a]['refresh']))} | "
                  f"{fmt(median(acc[a]['share']), 3)} |")

        # the table above keeps a shrinking, slower set of heads as fast heads fall below resolution (survivor
        # bias). Norms over all heads need no filter: unresolved heads are tiny, so they barely move a norm.
        def lnorm(xs):  # log sqrt(sum exp(2 x))
            m = max(xs)
            return m + 0.5 * math.log(sum(math.exp(2 * (x - m)) for x in xs))

        agg = defaultdict(lambda: defaultdict(list))
        for r in gdn:
            parts = defaultdict(list)
            for L in r["layers"]:
                for h in range(len(L["n0"])):
                    w = L["n0"][h]
                    if w <= 0:
                        continue
                    lw, d, e = math.log(w), L["decay"][h], L["erase"][h]
                    lt = lw + math.log(max(L["true_ratio"][h], 1e-300))
                    for tag in ("all", "L0") if L["layer"] == 0 else ("all",):
                        parts[tag + "0"].append(lw)
                        parts[tag + "d"].append(lw + d)
                        parts[tag + "t"].append(lw + d + e)
                        parts[tag + "true"].append(lt)
            n0 = lnorm(parts["all0"])
            a = r["age"]
            agg[a]["decay"].append(lnorm(parts["alld"]) - n0)
            agg[a]["transported"].append(lnorm(parts["allt"]) - n0)
            agg[a]["true"].append(lnorm(parts["alltrue"]) - n0)
            if parts["L00"]:
                agg[a]["L0_tr"].append(lnorm(parts["L0t"]) - lnorm(parts["L00"]))
                agg[a]["L0_true"].append(lnorm(parts["L0true"]) - lnorm(parts["L00"]))
        L0 = gdn[0]["layers"]
        print(f"\nSame accounting on the whole footprint (all {len(L0)} × {len(L0[0]['n0'])} heads, no resolution "
              "filter): log of the "
              "footprint's norm relative to its initial norm, in nats, median over (probe, rule). The norm is "
              "dominated by the heads that keep the footprint. 'decay only' transports with the gates alone; "
              "'erase' = transported − decay only. Layer 0 is the D1 check: its inputs are the embeddings, so "
              "transported must equal true there.\n")
        print("| age | decay only | erase | transported | true | refresh | layer 0: transported | layer 0: true |")
        print("|---|---|---|---|---|---|---|---|")
        for a in sorted(agg):
            m = {k_: median(v) for k_, v in agg[a].items()}
            print(f"| {a} | {fmt(m['decay'])} | {fmt(m['transported'] - m['decay'])} | {fmt(m['transported'])} | "
                  f"{fmt(m['true'])} | {fmt(m['true'] - m['transported'])} | {fmt(m.get('L0_tr'))} | "
                  f"{fmt(m.get('L0_true'))} |")

    # ---------------------------------------------------------------- E. attention mass
    if attn:
        nl = len(attn[0]["mass_by_layer"])
        print(f"\n## E. Attention mass on the rule's bullet (mean over the {nl} attention layers, heads, reply tokens)\n")
        m = defaultdict(list)
        for r in attn:
            m[(r["req"], r["age"])].append(r["mass_mean"])
        print("| req | " + " | ".join(f"age {a}" for a in ages) + " |")
        print("|---|" + "---|" * len(ages))
        for rid in reqs:
            print(f"| {rid} | " + " | ".join(fmt(mean(m.get((rid, a), [])), 4) for a in ages) + " |")
        pooled = [mean([x for (r_, a_), v in m.items() if a_ == a for x in v]) for a in ages]
        print("| all | " + " | ".join(fmt(x, 4) for x in pooled) + " |")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
