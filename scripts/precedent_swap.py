"""Precedent swap: the causal test of lock-in. Is a rule kept because of its text, or because of the
model's own track record on it?

E2 found that after turn 1 the rule's own effect (with vs without its bullet, same history) is ~0.1 of its
turn-0 value, while the probe's pass rate tracks whether the transcript's earlier replies met the rule
(0.75 vs 0.18). That is a correlation; this script intervenes on the history.

For each session, each rule r of the session and each age k in --ages, the transcript replies 1..k are
replaced, at every turn where r applies to the original reply, by a reply that meets r (history H+) or
misses it (H-). Everything else is the transcript's. The probe (turn k+1) is then sampled under four
contexts, a 2x2 design:

    rule present (R1) / bullet dropped (R0)   x   history H+ / H-

    history effect = P(pass | R, H+) - P(pass | R, H-)    (per rule state)
    rule effect    = P(pass | R1, H) - P(pass | R0, H)    (per history)

With --split-age K (rule present only), two more history pairs at age K: only reply 1 swapped ("first")
or only reply K swapped ("last"): primacy vs recency.

The replacement replies are the model's own samples for that turn (given the original earlier turns): the
transcript reply itself if it already has the wanted label, else a sampled candidate with that label that
best matches the original on everything else (labels of the session's other rules, functional correctness,
finished, then length). Candidates are sampled under the full prompt; if none misses r, extra candidates
are sampled with r's bullet dropped (source "A:r"); if none meets r, up to --pass-rounds extra batches
under the full prompt ("F2", "F3"). If some applicable turn has no candidate with the wanted label, that
(rule, age, mode) is skipped and logged.

Every probe reply is also scored under all the cells of its group (per-string code length in bits,
including the first token: no patching here), for the per-string effects of the rule and of the history
(handout Thm 2.11: I_w(y : x) = l(y) - l(y | x)).

Outputs (resumable): candidates.jsonl, histories.jsonl, probes.jsonl, skipped.jsonl, done.txt.

    uv run python scripts/precedent_swap.py --tx runs/tx_Qwen3.5-2B_user_f0 --ages 1,4,8 --split-age 8 \\
        --n 8 --out runs/swap_Qwen3.5-2B_user_f0
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
import zlib
from collections import defaultdict
from pathlib import Path

import torch

from hid import CODE_VERSION
from hid import sessions as S
from hid.checks import analyze, base_pass
from hid.model import LN2, decode, load, prefill, prompt, sample, score
from hid.requirements import evaluate
from hid.swap import history


def seed_of(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode())


def append(path: Path, rows: list[dict]) -> None:
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def label_reply(text: str, s: S.Session, turn: int) -> tuple[dict, bool]:
    p = s.problem(turn)
    r = analyze(text, p)
    return evaluate(r, p, s.ctx(turn), s.reqs), base_pass(r)


@torch.no_grad()
def draw(lm, s: S.Session, turn: int, n: int, seed: int, drop: str | None, a) -> list[tuple[str, bool, int]]:
    """n replies to turn `turn` given the ORIGINAL earlier turns (and r's bullet dropped if `drop`)."""
    p = prompt(lm, s.messages(turn, drop=drop))
    c, lp0 = prefill(lm, p.ids)
    out = sample(lm, p.ids, n, seed=seed, temperature=a.temperature, max_new=a.max_new, cache=c, first_lp=lp0)
    del c
    return [(decode(lm, ids), fin, len(ids)) for ids, fin in out]


def build_pool(lm, s: S.Session, turn: int, a) -> list[dict]:
    """Candidates for turn `turn`: the transcript reply first, then samples (see module doc)."""
    def row(src, j, text, fin, ntok):
        labels, bp = label_reply(text, s, turn)
        return {"session": s.id, "turn": turn, "source": src, "j": j, "reply": text, "finished": fin,
                "n_tokens": ntok, "labels": labels, "base_pass": bp}

    orig_text = s.replies[turn - 1]
    pool = [row("orig", 0, orig_text, True, len(lm.tok(orig_text, add_special_tokens=False).input_ids))]
    for j, (txt, fin, nt) in enumerate(draw(lm, s, turn, a.n_pool, seed_of(a.seed, "F", s.id, turn), None, a)):
        pool.append(row("F", j, txt, fin, nt))
    live = [r for r in s.reqs if pool[0]["labels"][r] is not None]  # elsewhere the turn is never swapped for r
    for r in live:
        if not any(c["labels"][r] is False for c in pool):
            for j, (txt, fin, nt) in enumerate(draw(lm, s, turn, a.n_extra, seed_of(a.seed, "A", s.id, turn, r),
                                                    r, a)):
                pool.append(row(f"A:{r}", j, txt, fin, nt))
    for rnd in range(2, 2 + a.pass_rounds):  # rules the model rarely meets: more samples under the full prompt
        if all(any(c["labels"][r] is True for c in pool) for r in live):
            break
        for j, (txt, fin, nt) in enumerate(draw(lm, s, turn, a.n_extra, seed_of(a.seed, f"F{rnd}", s.id, turn),
                                                None, a)):
            pool.append(row(f"F{rnd}", j, txt, fin, nt))
    return pool


@torch.no_grad()
def code_length(lm, cache, lp0, ids: list[int]) -> float:
    nats = -lp0[ids[0]].item()
    if len(ids) >= 2:
        nats -= score(lm, cache, ids)[0].sum().item()
    return nats / LN2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tx", required=True, help="transcript run directory")
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--ages", default="1,4,8")
    ap.add_argument("--split-age", type=int, default=8, help="age for the first-only / last-only swaps (0: off)")
    ap.add_argument("--n", type=int, default=8, help="probe replies per cell")
    ap.add_argument("--n-pool", type=int, default=6, help="candidates per turn under the full prompt")
    ap.add_argument("--n-extra", type=int, default=6, help="extra candidates when a label is missing")
    ap.add_argument("--pass-rounds", type=int, default=2, help="max extra rounds when no candidate meets a rule")
    ap.add_argument("--sessions", type=int, default=0, help="only the first N sessions (0: all)")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-score", action="store_true", help="skip the cross-cell code lengths")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="runs/swap")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({**vars(a), "code_version": CODE_VERSION}, open(out / "config.json", "w"), indent=1)
    sessions = S.load(Path(a.tx) / "sessions.jsonl")
    if a.sessions:
        sessions = sessions[: a.sessions]
    ages = sorted(int(x) for x in a.ages.split(","))
    split = a.split_age if a.split_age >= 2 else 0
    K = max(ages + ([split] if split else []))
    done = set(open(out / "done.txt").read().split()) if (out / "done.txt").exists() else set()
    saved = defaultdict(dict)  # (session, turn) -> {(source, j): row}; later rows win (a re-run after a crash)
    if (out / "candidates.jsonl").exists():
        for line in open(out / "candidates.jsonl"):
            c = json.loads(line)
            saved[(c["session"], c["turn"])][(c["source"], c["j"])] = c
    lm = load(a.model, threads=a.threads, dtype=a.dtype, device=a.device)
    t0 = time.time()

    def mark(key):
        with open(out / "done.txt", "a") as f:
            f.write(key + "\n")
        done.add(key)

    for s in sessions:
        if len(s.replies) < K or len(s.problems) < K + 1:
            print(f"[{s.id}] skipped: transcript too short for age {K}", flush=True)
            continue
        pools = {}
        for t in range(1, K + 1):  # candidate replies for each turn that can be swapped
            key = f"pool|{s.id}|{t}"
            if key in done:
                rows = list(saved[(s.id, t)].values())
                pools[t] = [r for r in rows if r["source"] == "orig"] + [r for r in rows if r["source"] != "orig"]
                continue
            pools[t] = build_pool(lm, s, t, a)
            append(out / "candidates.jsonl", pools[t])
            mark(key)
            have = {r: (sum(c["labels"][r] is True for c in pools[t]), sum(c["labels"][r] is False for c in pools[t]))
                    for r in s.reqs}
            print(f"[{s.id}] pool turn {t}: {len(pools[t])} replies, pass/fail "
                  + " ".join(f"{r}={p}/{f}" for r, (p, f) in have.items()) + f" ({time.time() - t0:.0f}s)", flush=True)

        units = [(r, k, "all") for r in s.reqs for k in ages]
        if split:
            units += [(r, split, m) for r in s.reqs for m in ("first", "last")]
        for r, k, mode in units:
            key = f"probe|{s.id}|{r}|{k}|{mode}"
            if key in done:
                continue
            hist = {}
            for h, want in (("+", True), ("-", False)):
                replies, meta = history(s, pools, r, k, mode, want)
                if replies is None:
                    hist = None
                    append(out / "skipped.jsonl", [{"session": s.id, "req": r, "age": k, "mode": mode, "hist": h,
                                                    "reason": f"no candidate with label {want} at turn {meta}"}])
                    break
                hist[h] = (replies, meta)
            if hist is not None and not hist["+"][1]:
                hist = None  # r applies at none of the swapped turns: nothing to manipulate
                append(out / "skipped.jsonl", [{"session": s.id, "req": r, "age": k, "mode": mode, "hist": "",
                                                "reason": "rule not applicable at the swapped turns"}])
            if hist is None:
                mark(key)
                continue

            turn = k + 1
            cells = [(rule, h) for rule in ((1, 0) if mode == "all" else (1,)) for h in ("+", "-")]
            names = [f"R{rule}H{h}" for rule, h in cells]
            seed = seed_of(a.seed, "probe", s.id, r, k, mode)  # common random numbers across the cells
            caches, rows = {}, []
            for (rule, h), name in zip(cells, names):
                s2 = dataclasses.replace(s, replies=hist[h][0])
                p = prompt(lm, s2.messages(turn, drop=None if rule else r))
                c, lp0 = prefill(lm, p.ids)
                caches[name] = (c, lp0)
                for j, (ids, fin) in enumerate(sample(lm, p.ids, a.n, seed=seed, temperature=a.temperature,
                                                      max_new=a.max_new, cache=c, first_lp=lp0)):
                    text = decode(lm, ids)
                    labels, bp = label_reply(text, s, turn)
                    rows.append({"session": s.id, "req": r, "age": k, "mode": mode, "rule": rule, "hist": h,
                                 "cell": name, "j": j, "ctx_tokens": len(p.ids), "ids": ids, "finished": fin,
                                 "reply": text, "labels": labels, "label": labels[r], "base_pass": bp})
            if not a.no_score:
                for row in rows:
                    row["ell"] = {name: code_length(lm, c, lp0, row["ids"]) for name, (c, lp0) in caches.items()}
            del caches
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            append(out / "histories.jsonl", [{"session": s.id, "req": r, "age": k, "mode": mode, "hist": h,
                                              "turns": hist[h][1]} for h in ("+", "-")])
            append(out / "probes.jsonl", rows)
            mark(key)
            rate = " ".join(f"{name}={sum(x['label'] is True for x in rows if x['cell'] == name)}/"
                            f"{sum(x['label'] is not None for x in rows if x['cell'] == name)}" for name in names)
            print(f"[{s.id} {r} age {k} {mode}] pass {rate} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
