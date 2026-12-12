"""E4, feedback control: can a controller keep a conversation on its rules, and what does it cost?

The precedent swap showed that the next reply follows the model's own recent replies far more than the rule's
text, reply by reply (a chain). So keeping each reply on the rules should keep the whole chain on track,
cheaply once the history is compliant. Restating the rule is the alternative. This script tests both.

For each session (rules, tasks and tag from an E2 transcript run; its replies are NOT used) and rollout, the
conversation is generated afresh, turn by turn, under each condition:

  open     no control: the kept reply is the first draw (the process that made the E2 transcripts)
  loop     verify-and-retry at every turn: the first draw that meets every rule of the session is kept; if
           none of the K draws does, the one meeting the most rules, then passing the base tests
  early    verify-and-retry at the first --early-turns turns only, then open
  restate  open, but every user message from turn 2 on repeats the rules block before its task
  inject<γ>  open, but before every reply the rules' original footprint in the fading memory is added back:
           S ← S + γ·ΔS₀ in every GDN head (proposal U4; e.g. inject1, inject0.5; inject0 must equal open exactly)
  inject<γ>:<R+R..>  the same with the footprint of the named rules only (e.g. inject1:R1+R2+R6): ΔS₀ = states
           with all the session's rules minus with those rules dropped. A session holding none of them gets no
           edit (its rows equal open's).

ΔS₀ (once per session) = recurrent GDN states at the end of the rules block (SYSTEM_TAIL) of the first message,
with the session's rules minus with no rules (same header and closing sentence); conv states are left alone. The
conversation is re-prefilled every turn, so an injection acts on that turn's reply only; its influence carries
forward only through the reply (no build-up in slow heads). The first reply token comes from the unpatched
prefill (the E1 convention), so the edit acts from the second token on.

At every turn K replies are drawn i.i.d. given the history so far, with the same random numbers in every
condition (so the conditions share turn 1 exactly). Each turn therefore gives:
  * the kept reply: what the user sees, and what the next turn conditions on;
  * the model's own compliance given that history: the pass rate over the K draws;
  * for loop: how many attempts a sequential retry loop needs (index of the first compliant draw + 1), and
    the tokens it costs.

The verifier is the same automatic checker used to measure compliance: a best case for the controller.

Outputs (resumable per turn): turns.jsonl, done.txt.

    uv run python scripts/feedback_loop.py --tx runs/tx_Qwen3.5-2B_user_f0 --rollouts 2 --out runs/loop_2b
"""

from __future__ import annotations

import argparse
import re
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
from hid.control import choose, compliant, first_compliant
from hid.model import decode, gdn_states, load, prefill, prompt, sample, set_gdn
from hid.requirements import BY_ID, evaluate

CONDS = ("open", "loop", "early", "restate")
INJECT = re.compile(r"inject(-?\d+(?:\.\d+)?)(?::(\w+(?:\+\w+)*))?")


def gamma_of(cond: str) -> float | None:
    m = INJECT.fullmatch(cond)
    return float(m.group(1)) if m else None


def inject_rules(cond: str) -> tuple[str, ...] | None:
    """The rules whose footprint an inject condition re-injects; None = the whole rules block."""
    m = INJECT.fullmatch(cond)
    return tuple(m.group(2).split("+")) if m and m.group(2) else None


@torch.no_grad()
def rules_footprint(lm, s: S.Session, rules: tuple[str, ...] | None = None) -> dict | None:
    """ΔS₀ per GDN layer: recurrent state after the first message's rules block, with the session's rules minus
    with none (`reqs=[]` keeps the header and the closing sentence), both read at the end of SYSTEM_TAIL.
    With `rules`: minus the session's rules without those (their footprint in context); None if the session
    has none of them."""
    if rules is not None and not set(rules) & set(s.reqs):
        return None
    base = [] if rules is None else [r for r in s.reqs if r not in rules]
    states = []
    for sess in (s, dataclasses.replace(s, reqs=base)):
        p = prompt(lm, sess.messages(1))
        end = p.span(S.SYSTEM_TAIL)[1]
        c, _ = prefill(lm, p.ids[:end])
        states.append(gdn_states(lm, c))
        del c
    return {i: states[0][i][0] - states[1][i][0] for i in states[0]}


@torch.no_grad()
def inject(lm, cache, dS0: dict, gamma: float) -> dict:
    """S ← S + γ·ΔS₀ in place (recurrent states only). Returns the injected share γ|ΔS₀|/|S| per head
    (median and max over all GDN heads), measured against the state before the edit."""
    st = gdn_states(lm, cache)
    shares = []
    for i, (r, cv) in st.items():
        d = gamma * dS0[i].to(r.dtype)
        shares.append(d.flatten(-2).norm(dim=-1) / r.flatten(-2).norm(dim=-1).clamp_min(1e-30))
        st[i] = (r + d, cv)
    set_gdn(lm, cache, st)
    sh = torch.cat([x.flatten() for x in shares]).float()
    return {"median": sh.median().item(), "max": sh.max().item()} if sh.numel() else {}


def seed_of(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode())


def turn_messages(s: S.Session, replies: list[str], turn: int, restate: bool) -> list[dict]:
    msgs = dataclasses.replace(s, replies=replies).messages(turn)
    if restate:
        users = [m for m in msgs if m["role"] == "user"][1:]  # turn 1 already carries the rules
        for m in users:
            m["content"] = f"{s.rules()}\n\n{m['content']}"
    return msgs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tx", required=True, help="E2 transcript run directory (session definitions only)")
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--rollouts", type=int, default=2, help="fresh conversations per session and condition")
    ap.add_argument("--k", type=int, default=4, help="draws per turn (the retry budget)")
    ap.add_argument("--turns", type=int, default=16)
    ap.add_argument("--early-turns", type=int, default=1, help="turns under control in condition 'early'")
    ap.add_argument("--sessions", type=int, default=0, help="only the first N sessions (0: all)")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="runs/loop")
    a = ap.parse_args()
    conds = a.conds.split(",")
    assert all(c in CONDS or gamma_of(c) is not None for c in conds), conds
    unknown = {r for c in conds for r in (inject_rules(c) or ())} - set(BY_ID)
    assert not unknown, f"unknown rule ids in --conds: {sorted(unknown)}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {**vars(a), "code_version": CODE_VERSION}
    if not (out / "config.json").exists():  # the first invocation's settings; later ones add conditions
        json.dump(cfg, open(out / "config.json", "w"), indent=1)
    with open(out / "configs.jsonl", "a") as f:  # every invocation, with its code version
        f.write(json.dumps(cfg) + "\n")
    sessions = S.load(Path(a.tx) / "sessions.jsonl")
    if a.sessions:
        sessions = sessions[: a.sessions]
    turns = min(a.turns, min(len(s.problems) for s in sessions))
    done = set(open(out / "done.txt").read().split()) if (out / "done.txt").exists() else set()
    rows = defaultdict(dict)  # (session, cond, rollout) -> turn -> row; a re-run after a crash resumes per turn
    if (out / "turns.jsonl").exists():
        for line in open(out / "turns.jsonl"):
            r = json.loads(line)
            rows[(r["session"], r["cond"], r["rollout"])][r["turn"]] = r
    lm = load(a.model, threads=a.threads, dtype=a.dtype, device=a.device)
    if any(gamma_of(c) is not None for c in conds):
        assert lm.linear_layers, "inject needs a model with GDN layers"
    footprints = {}  # (session id, rules) -> ΔS₀ (None: nothing to inject), computed when first needed
    t0 = time.time()

    for ro in range(a.rollouts):  # every session once before any session twice: a partial run covers all sessions
        for s in sessions:
            for cond in conds:  # all conditions of one rollout together, so a partial run stays balanced
                key = f"{s.id}|{cond}|{ro}"
                if key in done:
                    continue
                have = rows[(s.id, cond, ro)]
                replies = []
                for t in range(1, turns + 1):
                    if t in have:  # resume
                        r = have[t]
                        replies.append(r["draws"][r["kept"]]["reply"])
                        continue
                    p = prompt(lm, turn_messages(s, replies, t, cond == "restate"))
                    c, lp0 = prefill(lm, p.ids)
                    gamma, which, share = gamma_of(cond), inject_rules(cond), None
                    if gamma is not None:
                        fk = (s.id, which)
                        if fk not in footprints:
                            footprints[fk] = rules_footprint(lm, s, which)
                        share = inject(lm, c, footprints[fk], gamma) if footprints[fk] is not None else {}
                    out_ids = sample(lm, p.ids, a.k, seed=seed_of(a.seed, s.id, ro, t), temperature=a.temperature,
                                     max_new=a.max_new, cache=c, first_lp=lp0)
                    del c
                    prob, ctx = s.problem(t), s.ctx(t)
                    draws = []
                    for ids, fin in out_ids:
                        text = decode(lm, ids)
                        res = analyze(text, prob)
                        labels = evaluate(res, prob, ctx, s.reqs)
                        draws.append({"reply": text, "n_tokens": len(ids), "finished": fin, "labels": labels,
                                      "base_pass": base_pass(res), "compliant": compliant(labels)})
                    control = cond == "loop" or (cond == "early" and t <= a.early_turns)
                    kept = choose(draws) if control else 0
                    fc = first_compliant(draws)
                    row = {"session": s.id, "cond": cond, "rollout": ro, "turn": t, "controlled": control,
                           "ctx_tokens": len(p.ids), "kept": kept, "first_compliant": fc, "draws": draws}
                    if gamma is not None:
                        row.update(gamma=gamma, injected_share=share,
                                   inject_rules=sorted(set(which) & set(s.reqs)) if which else None)
                    with open(out / "turns.jsonl", "a") as f:
                        f.write(json.dumps(row) + "\n")
                    replies.append(draws[kept]["reply"])
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    print(f"[{s.id} {cond} r{ro} t{t}] draws compliant {sum(d['compliant'] for d in draws)}/{a.k}, "
                          f"kept #{kept} ({'meets' if draws[kept]['compliant'] else 'misses'} spec) "
                          f"({time.time() - t0:.0f}s)", flush=True)
                with open(out / "done.txt", "a") as f:
                    f.write(key + "\n")
                done.add(key)


if __name__ == "__main__":
    main()
