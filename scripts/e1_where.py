"""E1: where each requirement lives, at age 0 (proposal §6).

For every session (5 standing requirements, probe = turn 1):
  1. sample n replies under the full prompt F and check every session requirement on each;
  2. for each requirement r: build the four caches F, A, G, K and score every reply under them
     -> per-string effects v and Shapley shares phi_G, phi_K (bits), plus the KL diagnostic;
  3. optionally (--behaviour) sample n replies under A, G and K and compare pass rates of r
     -> behavioural Shapley shares (needs a GPU for useful n).

Writes runs/<out>/sessions.jsonl, samples.jsonl, effects.jsonl, behaviour.jsonl, done.txt. Resumable:
sessions listed in done.txt are skipped; rows are written only when a session completes.

    uv run python scripts/e1_where.py --sessions 24 --n 6 --threads 16 --out runs/e1_2b
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from hid import CODE_VERSION
from hid import sessions as S
from hid.checks import analyze, base_pass
from hid.measure import effects, four_caches
from hid.model import decode, load, prompt, sample, score
from hid.requirements import BY_ID, evaluate


BUF: dict[Path, list[dict]] = {}


def jl(path: Path, row: dict) -> None:
    """Buffered: rows are written when the session completes (`flush`), so an interrupted session leaves
    no partial rows and is redone from scratch on resume."""
    BUF.setdefault(path, []).append(row)


def flush(out: Path, sid: str) -> None:
    for path, rows in BUF.items():
        with open(path, "a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
    BUF.clear()
    with open(out / "done.txt", "a") as f:
        f.write(sid + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--sessions", type=int, default=24)
    ap.add_argument("--m", type=int, default=5)
    ap.add_argument("--n", type=int, default=6, help="samples per probe")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--dtype", default="float32", help="float32 (CPU default) or bfloat16 (GPU)")
    ap.add_argument("--device", default=None, help="cuda / cpu; default: cuda if available")
    ap.add_argument("--no-kl", action="store_true")
    ap.add_argument("--behaviour", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated session ids")
    ap.add_argument("--placement", default="system", choices=["system", "user"])
    ap.add_argument("--out", default="runs/e1")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sess_path = out / "sessions.jsonl"
    if sess_path.exists():
        sessions = S.load(sess_path)
    else:
        sessions = S.draw_sessions(a.sessions, m=a.m, turns=1, seed=a.seed, placement=a.placement)
        S.save(sessions, sess_path)
        json.dump({**vars(a), "code_version": CODE_VERSION}, open(out / "config.json", "w"), indent=1)
    done = set(open(out / "done.txt").read().split()) if (out / "done.txt").exists() else set()
    only = set(a.only.split(",")) if a.only else None

    lm = load(a.model, threads=a.threads, dtype=a.dtype, device=a.device)
    t0 = time.time()
    for si, s in enumerate(sessions):
        if s.id in done or (only and s.id not in only):
            continue
        p = s.problem(1)
        ctx = s.ctx(1)
        pF = prompt(lm, s.messages(1))
        replies = sample(lm, pF.ids, a.n, seed=a.seed * 1000 + si, temperature=a.temperature, max_new=a.max_new)
        labels = []
        for j, (ids, finished) in enumerate(replies):
            text = decode(lm, ids)
            r = analyze(text, p)
            lab = evaluate(r, p, ctx, s.reqs)
            labels.append(lab)
            jl(out / "samples.jsonl", {"session": s.id, "j": j, "problem": p.entry, "reply": text, "ids": ids,
                                        "finished": finished, "labels": lab, "base_pass": base_pass(r)})
        print(f"[{s.id}] sampled {a.n} ({time.time() - t0:.0f}s); pass rates "
              + " ".join(f"{rid}={sum(l[rid] is True for l in labels)}/{sum(l[rid] is not None for l in labels)}"
                         for rid in s.reqs), flush=True)
        # caches for every requirement first, so each reply is scored under F only once
        all_caches = {}
        for rid in s.reqs:
            pA = prompt(lm, s.messages(1, drop=rid))
            all_caches[rid] = (pA, four_caches(lm, pF, pA))
        for j, (ids, _) in enumerate(replies):
            if len(ids) < 2:
                continue
            F_scored = score(lm, all_caches[s.reqs[0]][1].F, ids, full=not a.no_kl)
            for rid in s.reqs:
                e = effects(lm, all_caches[rid][1], ids, kl=not a.no_kl, F_scored=F_scored)
                e.pop("kl_tok_A", None)
                jl(out / "effects.jsonl", {"session": s.id, "req": rid, "j": j, "label": labels[j][rid], **e})
            del F_scored
        print(f"[{s.id}] effects done ({time.time() - t0:.0f}s)", flush=True)
        for rid in s.reqs:
            pA, caches = all_caches[rid]
            if a.behaviour:
                rates = {"F": [l[rid] for l in labels]}
                for name in ("A", "G", "K"):
                    ids0 = pA.ids if name in ("A", "G") else pF.ids  # the token sequence the KV part holds
                    smp = sample(lm, ids0, a.n, seed=a.seed * 1000 + si, temperature=a.temperature,
                                 max_new=a.max_new, cache=getattr(caches, name), first_lp=caches.first_lp(name))
                    rates[name] = [BY_ID[rid].check(analyze(decode(lm, x), p), p, ctx) for x, _ in smp]
                jl(out / "behaviour.jsonl", {"session": s.id, "req": rid, "labels": rates})
                print(f"[{s.id}] {rid} behaviour done ({time.time() - t0:.0f}s)", flush=True)
        flush(out, s.id)


if __name__ == "__main__":
    main()
