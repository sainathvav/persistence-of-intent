"""Show, step by step, how a rule's fading-memory (GDN) share is computed, from the stored E1 effects.

For one rule r and one sampled first reply y, E1 scored y under four contexts (hid/measure.py):
    F  the prompt with r                                   both memories have seen r
    A  the prompt without r                                neither has
    G  A's attention cache + F's DeltaNet states           only fading memory has seen r
    K  F's attention cache + A's DeltaNet states           only exact memory has seen r

Effect of context c on the reply (KL version, used for the reported shares):
    v_F = KL(F||A),  v_G = KL(F||A) - KL(F||G),  v_K = KL(F||A) - KL(F||K)
each a sum over the reply's tokens in bits (the first reply token is not scored). The per-string version
uses code lengths instead: v_c = l(y|A) - l(y|c) (handout Thm 2.11).

Shapley split of v_F between the two memories (exact: phi_G + phi_K = v_F):
    phi_G = average of "add fading memory first" (v_G) and "add it after exact memory" (v_F - v_K)
          = (v_G + v_F - v_K) / 2
Share for one session = sum of phi_G / sum of v_F over its replies (a ratio of sums: a per-reply ratio
explodes when a reply carries almost no effect). The reported share is the median over the rule's sessions.

    uv run python scripts/explain_share.py                         # six rule types, then every rule
    uv run python scripts/explain_share.py --rule R6 --replies     # every reply of every French session
    uv run python scripts/explain_share.py --rule R6 --live        # recompute the worked reply on the model

--live needs the model (2B in float32: a GPU, or a CPU machine with ~16 GB free).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

from hid.requirements import BY_ID

DEFAULT_RUN = Path("runs/runs_v9/hybrid_intent_drift_runs/placement_Qwen3.5-2B_user")
# one rule per kind of payload, from most to least fading-memory-borne
DEFAULT_RULES = ["R6", "R1", "R3", "R17", "R13", "R10"]


def jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def boot(xs: list[float], n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap of the median over sessions (as scripts/e1_report.py)."""
    if len(xs) < 2:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    vals = sorted(st.median([rng.choice(xs) for _ in xs]) for _ in range(n))
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def kl_parts(r: dict) -> dict:
    """The three KL sums behind a stored row (bits): KL(F||A), KL(F||G), KL(F||K)."""
    v = r["v_kl"]
    return {"A": v["F"], "G": v["F"] - v["G"], "K": v["F"] - v["K"]}


def session_share(rs: list[dict], kind: str = "kl") -> tuple[float, float, float | None]:
    if kind == "kl":
        num, den = sum(r["phi_G_kl"] for r in rs), sum(r["v_kl"]["F"] for r in rs)
    else:  # per-string, compliant replies only (the secondary number in e1_report)
        rs = [r for r in rs if r["label"] is True]
        num, den = sum(r["phi_G"] for r in rs), sum(r["v"]["F"] for r in rs)
    return num, den, (num / den if rs and den > 1e-6 else None)


def worked_reply(r: dict) -> None:
    kl, v = kl_parts(r), r["v_kl"]
    print(f"  Worked example: session {r['session']}, reply #{r['j']} ({r['n_tokens']} scored tokens, "
          f"rule {'met' if r['label'] else 'not met' if r['label'] is False else 'n/a'})")
    print("    1. KL from F (with the rule) to each other context, summed over the reply's tokens (bits):")
    print(f"         KL(F||A) = {kl['A']:7.2f}   neither memory has the rule")
    print(f"         KL(F||G) = {kl['G']:7.2f}   only fading memory has it")
    print(f"         KL(F||K) = {kl['K']:7.2f}   only exact memory has it")
    print("    2. How much of the gap to F each context closes (effects, bits):")
    print(f"         v_F = KL(F||A)            = {v['F']:7.2f}")
    print(f"         v_G = KL(F||A) - KL(F||G) = {kl['A']:.2f} - {kl['G']:.2f} = {v['G']:7.2f}")
    print(f"         v_K = KL(F||A) - KL(F||K) = {kl['A']:.2f} - {kl['K']:.2f} = {v['K']:7.2f}")
    first, second = v["G"], v["F"] - v["K"]
    print("    3. Shapley split of v_F:")
    print(f"         fading memory added first        : v_G       = {first:7.2f}")
    print(f"         fading memory added after exact  : v_F - v_K = {second:7.2f}")
    print(f"         phi_G = average                  = ({first:.2f} + {second:.2f}) / 2 = {r['phi_G_kl']:7.2f}")
    print(f"         phi_K = v_F - phi_G              = {r['phi_K_kl']:7.2f}"
          f"   (check: phi_G + phi_K = {r['phi_G_kl'] + r['phi_K_kl']:.2f} = v_F)")
    print(f"         this reply alone: phi_G / v_F = {r['phi_G_kl'] / v['F']:.2f}" if v["F"] > 1e-6 else "")
    ell = r["ell"]
    print("    Per-string version (code lengths l(y|c), bits; Thm 2.11):")
    print(f"         l(y|F) {ell['F']:.2f}  l(y|A) {ell['A']:.2f}  l(y|G) {ell['G']:.2f}  l(y|K) {ell['K']:.2f}"
          f"  ->  v_F {r['v']['F']:+.2f}, v_G {r['v']['G']:+.2f}, v_K {r['v']['K']:+.2f}, "
          f"phi_G {r['phi_G']:+.2f}")
    print("    (The reported share uses the KL version over all replies; per-string shares are noisier and are only\n"
          "     meaningful on replies that met the rule, shown in the last column below.)")


def explain(rid: str, per: dict, replies: bool) -> dict:
    q = BY_ID[rid]
    print(f"\n{'=' * 100}\n{rid}: {q.text}")
    print(f"  payload {q.payload}, trigger {q.trigger}, memory {q.memory}; pre-registered carrier: {q.predicted}")
    sess = per[rid]
    rows = {s: sess[s] for s in sorted(sess)}
    shares = {s: session_share(rs)[2] for s, rs in rows.items()}
    valid = [x for x in shares.values() if x is not None]
    med = st.median(valid)
    # worked example: in the session closest to the median, the largest-effect reply that met the rule
    s_med = min((s for s in rows if shares[s] is not None), key=lambda s: abs(shares[s] - med))
    pick = max(rows[s_med], key=lambda r: (r["label"] is True, r["v_kl"]["F"]))
    worked_reply(pick)
    print(f"\n  4. Per session: sum over its replies, then the ratio (sessions holding {rid}: {len(rows)})")
    print(f"     {'session':8} {'met':>5} {'sum v_F':>9} {'sum phi_G':>10} {'sum phi_K':>10} {'share':>7}"
          f"   {'per-string share, met replies':>30}")
    for s, rs in rows.items():
        num, den, sh = session_share(rs)
        lab = [r["label"] for r in rs if r["label"] is not None]
        ps = session_share(rs, "string")[2]
        print(f"     {s:8} {sum(lab)}/{len(lab):<3} {den:9.2f} {num:10.2f} {den - num:10.2f} "
              f"{(f'{sh:.2f}' if sh is not None else '–'):>7}   {(f'{ps:.2f}' if ps is not None else '–'):>30}")
        if replies:
            for r in sorted(rs, key=lambda r: r["j"]):
                kl = kl_parts(r)
                print(f"        #{r['j']} {('met' if r['label'] else 'not met' if r['label'] is False else 'n/a'):8}"
                      f" KL(F||A) {kl['A']:6.2f}  KL(F||G) {kl['G']:6.2f}  KL(F||K) {kl['K']:6.2f}"
                      f"  -> v_F {r['v_kl']['F']:6.2f}  phi_G {r['phi_G_kl']:6.2f}")
    lo, hi = boot(valid)
    print(f"\n  5. Reported share = median over sessions of {sorted(round(x, 2) for x in valid)}"
          f"\n     = {med:.2f}  [95% bootstrap over sessions: {lo:.2f}, {hi:.2f}]")
    return {"session": s_med, "j": pick["j"]}


def live(run: Path, rid: str, sid: str, j: int, model: str | None, dtype: str) -> None:
    """Recompute the worked reply's four code lengths and KL sums on the model and compare with the file."""
    from hid import sessions as S
    from hid.measure import effects, four_caches
    from hid.model import load, prompt

    with open(run / "config.json") as f:
        cfg = json.load(f)
    s = next(x for x in S.load(run / "sessions.jsonl") if x.id == sid)
    ids = next(r["ids"] for r in jsonl(run / "samples.jsonl") if r["session"] == sid and r["j"] == j)
    stored = next(r for r in jsonl(run / "effects.jsonl") if r["session"] == sid and r["req"] == rid and r["j"] == j)
    lm = load(model or cfg["model"], dtype=dtype)
    pF, pA = prompt(lm, s.messages(1)), prompt(lm, s.messages(1, drop=rid))
    print(f"\nLive: {model or cfg['model']} ({dtype}), session {sid}, reply #{j}, rule {rid}")
    print(f"  prompt with the rule: {len(pF.ids)} tokens; without: {len(pA.ids)} tokens; reply: {len(ids)} tokens")
    e = effects(lm, four_caches(lm, pF, pA), ids, kl=True)
    print(f"  {'':10} {'recomputed':>11} {'stored':>9}")
    for name in ("F", "A", "G", "K"):
        print(f"  l(y|{name})   {e['ell'][name]:11.2f} {stored['ell'][name]:9.2f}")
    for name in ("A", "G", "K"):
        a, b = kl_parts(e)[name], kl_parts(stored)[name]
        print(f"  KL(F||{name}) {a:11.2f} {b:9.2f}")
    print(f"  phi_G    {e['phi_G_kl']:11.2f} {stored['phi_G_kl']:9.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=DEFAULT_RUN, help="an E1 run folder with effects.jsonl")
    ap.add_argument("--rule", default=",".join(DEFAULT_RULES), help="comma-separated rule ids")
    ap.add_argument("--replies", action="store_true", help="also list every reply of every session")
    ap.add_argument("--live", action="store_true", help="recompute the worked reply on the model")
    ap.add_argument("--model", default=None, help="for --live; default: the run's model")
    ap.add_argument("--dtype", default="float32")
    a = ap.parse_args()
    if not (a.run / "effects.jsonl").exists():
        raise SystemExit(f"{a.run}/effects.jsonl not found. Copy the E1 run from the Drive folder "
                         "hybrid_intent_drift_runs/ (placement_Qwen3.5-2B_user) or pass --run.")
    per: dict = defaultdict(lambda: defaultdict(list))
    for r in jsonl(a.run / "effects.jsonl"):
        per[r["req"]][r["session"]].append(r)
    print(f"E1 run: {a.run}  ({sum(len(v) for s in per.values() for v in s.values())} rows: "
          f"session x rule x reply, first reply of each session)")
    rules = [x for x in a.rule.split(",") if x]
    picks = {rid: explain(rid, per, a.replies) for rid in rules}

    print(f"\n{'=' * 100}\nAll rules: share per session, then the median (KL version, all replies)\n")
    print(f"  {'rule':5} {'payload':10} {'share':>6} {'95% CI':>13}   per-session shares")
    table = []
    for rid, by_sess in per.items():
        xs = [x for x in (session_share(rs)[2] for rs in by_sess.values()) if x is not None]
        table.append((st.median(xs), rid, xs))
    for med, rid, xs in sorted(table, reverse=True):
        lo, hi = boot(xs)
        print(f"  {rid:5} {BY_ID[rid].payload:10} {med:6.2f} [{lo:4.2f}, {hi:4.2f}]   "
              + " ".join(f"{x:.2f}" for x in sorted(xs)))
    if a.live:
        for rid in rules:
            live(a.run, rid, picks[rid]["session"], picks[rid]["j"], a.model, a.dtype)


if __name__ == "__main__":
    main()
