"""Show, step by step, how the rule text's own effect is measured as a chat ages (E2), from stored data.

At age k the probe is reply k+1. Its context is the first user message (project tag, the rules, task 1), the
transcript's replies 1..k with their tasks, and task k+1. Two versions of that context:
    F  as it is                                   the rule's line is present
    A  the same, with only that rule's line deleted from the first message
The earlier replies are identical in F and A, so the comparison isolates the rule's text and holds the
chat's own track record fixed. For each sampled probe reply y (sampled under F):
    effect(y) = sum over y's tokens of KL(F||A), in bits (the first reply token is not scored)
The probe's effect is the mean over its replies. "Relative to age 0" divides it by the same (chat, rule)
pair's age-0 effect, and the reported curve is the median of that ratio over all (chat, rule) pairs. The
fading-memory share of what remains is computed per probe as in scripts/explain_share.py.

    uv run python scripts/explain_drift.py                                  # French in two chats, then all rules
    uv run python scripts/explain_drift.py --rule R10 --session t000,t006   # another rule / chats
    uv run python scripts/explain_drift.py --live                           # recompute one reply at the first and
                                                                            # last age; the tokens the rule moves
--live needs the model (2B: a GPU, or ~5 GB free RAM with --dtype bfloat16).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

from hid import sessions as S
from hid.checks import analyze
from hid.requirements import BY_ID, evaluate

RUNS = Path("runs/runs_v9/hybrid_intent_drift_runs")
DEFAULT_RUN, DEFAULT_TX = RUNS / "e2_Qwen3.5-2B_user_f0", RUNS / "tx_Qwen3.5-2B_user_f0"


def jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def med(xs):
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return st.median(xs) if xs else float("nan")


def probe_stats(rs: list[dict]) -> dict:
    kl = [r["v_kl"]["F"] for r in rs]
    den = sum(kl)
    return {"effect": st.mean(kl), "per_tok": st.mean(r["v_kl"]["F"] / max(r["n_tokens"], 1) for r in rs),
            "share": sum(r["phi_G_kl"] for r in rs) / den if den > 1e-6 else float("nan"),
            "ctx": rs[0]["ctx_tokens"], "kl": kl, "labels": [r["label"] for r in rs]}


def lab(v) -> str:
    return {True: "met", False: "missed", None: "n/a"}[v]


def show_context(s: S.Session, rid: str, ages: list[int], ctx: dict) -> None:
    print(f"\nWhat F and A contain (chat {s.id}). The first user message, as F has it:\n")
    for line in s.user(1).splitlines():
        mark = "   <- deleted in A" if line + "\n" == s.bullet(rid) else ""
        print(f"    | {line}{mark}")
    print("\n  Then the transcript's turns: task 2, reply 2, ... Both F and A contain the same replies.")
    print("  Context length at the probe (tokens, F): "
          + ", ".join(f"age {a}: {ctx[a]}" for a in ages if a in ctx))


def show_pair(rid: str, s: S.Session, stats: dict, ages: list[int]) -> None:
    base = stats[0]["effect"]
    print(f"\n{rid} in chat {s.id}  (rules: {', '.join(s.reqs)})")
    print(f"  {'age':>3} {'prev. reply':>11} {'probe met':>9}  {'KL(F||A) per probe reply (bits)':<40}"
          f" {'mean':>6} {'÷ age 0':>8} {'per token':>9} {'fading share':>12}")
    for a in ages:
        if a not in stats:
            continue
        p = stats[a]
        if a == 0:
            prev = "–"
        else:
            prob = s.problem(a)
            prev = lab(evaluate(analyze(s.replies[a - 1], prob), prob, s.ctx(a), s.reqs)[rid])
        labs = [x for x in p["labels"] if x is not None]
        kls = " ".join(f"{x:.1f}" if x >= 0.95 else f"{x:.2f}" for x in p["kl"])
        print(f"  {a:3d} {prev:>11} {f'{sum(labs)}/{len(labs)}':>9}  {kls:<40} {p['effect']:6.2f}"
              f" {p['effect'] / base if base > 1e-6 else float('nan'):8.3f} {p['per_tok']:9.4f} {p['share']:12.2f}")


def live(run: Path, s: S.Session, rid: str, ages: list[int], model: str | None, dtype: str) -> None:
    """Rescore one stored reply under F and A at two ages; show the sum and the tokens with the largest KL."""
    from hid.model import kl_rows, load, prefill, prompt, score

    with open(run / "config.json") as f:
        cfg = json.load(f)
    samples = {(r["session"], r["age"], r["j"]): r for r in jsonl(run / "samples.jsonl") if r["session"] == s.id}
    stored = {(r["age"], r["j"]): r for r in jsonl(run / "effects.jsonl") if r["session"] == s.id and r["req"] == rid}
    lm = load(model or cfg["model"], dtype=dtype)
    print(f"\n{'=' * 100}\nLive: {model or cfg['model']} ({dtype}), {rid} in chat {s.id}")
    for a in ages:
        cands = sorted((j for (sid, age, j) in samples if age == a), key=lambda j: samples[(s.id, a, j)]["labels"]
                       .get(rid) is not True)
        j = cands[0]  # a reply that met the rule if there is one
        ids = samples[(s.id, a, j)]["ids"]
        pF = prompt(lm, s.messages(a + 1))
        pA = prompt(lm, s.messages(a + 1, drop=rid))
        cF, _ = prefill(lm, pF.ids)
        lpF, fullF = score(lm, cF, ids, full=True)
        del cF
        cA, _ = prefill(lm, pA.ids)
        lpA, fullA = score(lm, cA, ids, full=True)
        del cA
        kl = kl_rows(fullF, fullA.to(fullF.device)).float().cpu()
        del fullF, fullA
        print(f"\n  age {a}: reply #{j} ({lab(samples[(s.id, a, j)]['labels'].get(rid))}), context {len(pF.ids)} tokens "
              f"(A: {len(pA.ids)}); sum of KL(F||A) recomputed {kl.sum().item():.2f} bits, "
              f"stored {stored[(a, j)]['v_kl']['F']:.2f}", flush=True)
        print(f"    {'token':<18} {'KL at this position':>20} {'p(token | F)':>13} {'p(token | A)':>13}")
        for i in kl.topk(min(6, len(kl))).indices.tolist():
            tok = lm.tok.decode([ids[i + 1]]).replace("\n", "\\n")
            print(f"    {tok!r:<18} {kl[i].item():17.3f} b {math.exp(lpF[i].item()):13.3f} {math.exp(lpA[i].item()):13.3f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=DEFAULT_RUN, help="an E2 folder with effects.jsonl, samples.jsonl")
    ap.add_argument("--tx", type=Path, default=DEFAULT_TX, help="the transcripts the E2 run probed")
    ap.add_argument("--rule", default="R6")
    ap.add_argument("--session", default="t002,t011", help="chats for the worked example; '' = every chat "
                    "holding the rule")
    ap.add_argument("--live", action="store_true", help="recompute one reply at the first and last age")
    ap.add_argument("--model", default=None)
    ap.add_argument("--dtype", default="float32")
    a = ap.parse_args()
    for p in (a.run / "effects.jsonl", a.tx / "sessions.jsonl"):
        if not p.exists():
            raise SystemExit(f"{p} not found. Copy the E2 run and its transcripts from the Drive folder "
                             "hybrid_intent_drift_runs/ or pass --run / --tx.")
    eff, samples = jsonl(a.run / "effects.jsonl"), jsonl(a.run / "samples.jsonl")
    chats = {s.id: s for s in S.load(a.tx / "sessions.jsonl")}
    ages = sorted({r["age"] for r in eff})
    per = defaultdict(list)
    for r in eff:
        per[(r["req"], r["session"], r["age"])].append(r)
    stats = {k: probe_stats(v) for k, v in per.items()}
    print(f"E2 run: {a.run}  ({len(eff)} rows: chat x age x rule x reply; ages {ages})")

    rid = a.rule
    sess = [x for x in a.session.split(",") if x] or sorted({s for (r, s, _) in stats if r == rid})
    sess = [x for x in sess if (rid, x, 0) in stats]
    if not sess:
        raise SystemExit(f"no chat holds {rid} with an age-0 probe")
    print(f"\n{'=' * 100}\n{rid}: {BY_ID[rid].text}")
    first = chats[sess[0]]
    show_context(first, rid, ages, {k: stats[(rid, first.id, k)]["ctx"] for k in ages if (rid, first.id, k) in stats})
    print("\n  Columns: whether the transcript's previous reply (the one the probe follows) met the rule; how many"
          "\n  probe replies met it; KL(F||A) of each probe reply; their mean; that mean ÷ the age-0 mean; the mean"
          "\n  per token (so longer replies don't inflate it); the fading-memory share of what remains.")
    for sid in sess:
        show_pair(rid, chats[sid], {k: stats[(rid, sid, k)] for k in ages if (rid, sid, k) in stats}, ages)

    print(f"\n{'=' * 100}\nAll rules pooled: effects are medians over (chat, rule) pairs; the pass rate is each pair's"
          "\nrate over its applicable probe replies, averaged over pairs\n")
    rate = defaultdict(list)
    for x in samples:
        for r, v in x["labels"].items():
            if v is not None:
                rate[(r, x["session"], x["age"])].append(v)
    print(f"  {'age':>3} {'context tokens':>14} {'pass rate':>9} {'effect (bits)':>13} {'÷ age 0':>8}"
          f" {'÷ age 0, per token':>18} {'fading share':>12}")
    pairs = {(r, s) for (r, s, k) in stats if k == 0 and stats[(r, s, 0)]["effect"] > 1e-6}
    for k in ages:
        here = [(r, s) for (r, s) in pairs if (r, s, k) in stats]
        pr = st.mean(sum(v) / len(v) for (r, s, k_), v in rate.items() if k_ == k)
        print(f"  {k:3d} {med([stats[(r, s, k)]['ctx'] for r, s in here]):14.0f} {pr:9.2f}"
              f" {med([stats[(r, s, k)]['effect'] for r, s in here]):13.2f}"
              f" {med([stats[(r, s, k)]['effect'] / stats[(r, s, 0)]['effect'] for r, s in here]):8.3f}"
              f" {med([stats[(r, s, k)]['per_tok'] / stats[(r, s, 0)]['per_tok'] for r, s in here]):18.3f}"
              f" {med([stats[(r, s, k)]['share'] for r, s in here]):12.2f}")

    last = ages[-1]
    print(f"\n  Per rule: effect ÷ age 0 at ages 1 and {last} (median over its chats); pass rate at ages 0 and {last}"
          " (its probe replies pooled)\n")
    print(f"  {'rule':5} {'÷ age 0, age 1':>15} {f'age {last}':>8} {'pass, age 0':>12} {f'age {last}':>8}")
    for r in BY_ID:
        ch = [s for (r_, s) in pairs if r_ == r]
        if not ch:
            continue
        rel = {k: med([stats[(r, s, k)]["effect"] / stats[(r, s, 0)]["effect"] for s in ch if (r, s, k) in stats])
               for k in (1, last)}
        pr = {}
        for k in (0, last):
            v = [x["labels"][r] for x in samples if x["age"] == k and x["labels"].get(r) is not None]
            pr[k] = sum(v) / len(v) if v else float("nan")
        print(f"  {r:5} {rel[1]:15.3f} {rel[last]:8.3f} {pr[0]:12.2f} {pr[last]:8.2f}")

    if a.live:
        live(a.run, chats[sess[0]], rid, [ages[0], ages[-1]], a.model, a.dtype)


if __name__ == "__main__":
    main()
