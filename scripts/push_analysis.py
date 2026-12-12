"""Teacher-forced push analysis of the fading-memory top-up (U4): toward which rule does it push, how hard, at
what cost, and at what strength? Nothing is sampled: stored replies are scored under controlled contexts, so the
comparison cannot re-roll a trajectory (a reseeded no-control run flips 1 in 5 chat-rule pairs by chance).

For each chat s and probe turn t (default 1, 2, 4, 8, 16):
  history   open's kept replies for turns < t (feedback-loop folder), so the context is the no-control chat
  pool      the distinct finished replies to turn t stored under any condition (≤ --pool), with their rule labels
            and base-test result. Replies from other conditions are plausible answers to the same task; only their
            code lengths under the contexts below are used.
  contexts  code length (bits) of every pool reply. The first reply token is included; under a top-up it comes
            from the unpatched prefill, as in generation.
    F           the chat as in open (all the session's rules)
    A:r         rule r's line removed from the first message (same history)
    all@γ       F, then S ← S + γ·ΔS₀ in every GDN head (ΔS₀: all rules vs none; the run's inject<γ>)
    own:r@γ     F, then S ← S + γ·ΔS₀(r) (rule r's own footprint: all rules vs all but r)
    rand@γ      F plus a random edit with the per-head norms of γ·ΔS₀ (baseline: any edit of that size)
  activations   for one probe reply (open's kept reply at t, or the first pool reply): per layer, the residual-stream
                change each top-up causes (h_c − h_F) vs the change the rule's line causes (h_F − h_A:r), as a
                cosine over all reply tokens and a norm ratio
  state         per rule: the rule's footprint now (S_F − S_A:r at the end of the prompt) vs ΔS₀(r), cosine per
                GDN layer, and both norms relative to ‖S_F‖
Outputs (resumable per chat and turn): push.jsonl, done.txt, config.json. Report: scripts/push_report.py.

    PYTHONPATH=. uv run python scripts/push_analysis.py --loop <loop_dir> --tx <tx_dir> --out runs/push_2b
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feedback_loop import rules_footprint, seed_of, turn_messages

from hid import CODE_VERSION
from hid import sessions as S
from hid.model import LN2, cache_len, gdn_states, gdn_swapped, load, prefill, prompt, score, scratch

ORDER = ["open", "loop", "early", "restate", "inject0.5", "inject1", "inject1:R1+R2+R6", "inject2", "inject4"]


def build_pool(rows_at: dict, cap: int, seed: int) -> list[dict]:
    """Distinct finished replies at one (chat, turn) across conditions; open's kept reply first (the probe)."""
    seen: dict[str, dict] = {}
    conds = sorted(rows_at, key=lambda c: (ORDER.index(c) if c in ORDER else len(ORDER), c))
    if "open" in rows_at:
        o = rows_at["open"]
        d = o["draws"][o["kept"]]
        if d["finished"]:
            seen[d["reply"]] = {"src": f"open#{o['kept']}", "reply": d["reply"], "labels": d["labels"],
                                "base_pass": d["base_pass"]}
    for c in conds:
        for j, d in enumerate(rows_at[c]["draws"]):
            if d["finished"] and d["reply"] not in seen:
                seen[d["reply"]] = {"src": f"{c}#{j}", "reply": d["reply"], "labels": d["labels"],
                                    "base_pass": d["base_pass"]}
    items = list(seen.values())
    if len(items) > cap:
        rest = items[1:]
        random.Random(seed).shuffle(rest)
        items = items[:1] + rest[:cap - 1]
    return items


@torch.no_grad()
def bits(lm, cache, lp0, ids) -> torch.Tensor:
    """Per-token code length (bits) of `ids` after the cache; the first token from lp0."""
    tl, _ = score(lm, cache, ids)
    return torch.cat([lp0[ids[0]].reshape(1), tl.float()]) / -LN2


@torch.no_grad()
def hidden(lm, cache, ids) -> torch.Tensor:
    """Residual stream after every layer at the reply's positions (teacher-forced, rewound): (L, T, d)."""
    with scratch(lm, cache) as c:
        n0 = cache_len(c)
        out = lm.model(input_ids=lm.t([ids[:-1]]), past_key_values=c, use_cache=True, logits_to_keep=1,
                       output_hidden_states=True, position_ids=lm.t(range(n0, n0 + len(ids) - 1))[None])
    return torch.stack([h[0].float() for h in out.hidden_states[1:]])


def flat_cos(a: torch.Tensor, b: torch.Tensor) -> float:
    na, nb = a.norm().item(), b.norm().item()
    return (a * b).sum().item() / (na * nb) if na > 0 and nb > 0 else float("nan")


def per_layer(d: torch.Tensor, ref: torch.Tensor) -> tuple[list[float], list[float]]:
    """Cosine and norm ratio per layer between two (L, T, d) differences."""
    cos = [round(flat_cos(d[i], ref[i]), 4) for i in range(d.shape[0])]
    rat = [round(d[i].norm().item() / max(ref[i].norm().item(), 1e-30), 4) for i in range(d.shape[0])]
    return cos, rat


def scaled(fp: dict, g: float) -> dict:
    return {i: g * v for i, v in fp.items()}


def random_like(fp: dict, g: float, seed: int) -> dict:
    """Random Gaussian edit with the per-head Frobenius norms of g·fp."""
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for i, v in fp.items():
        r = torch.randn(v.shape, generator=gen, dtype=torch.float32).to(v.device, v.dtype)
        r = r * (v.flatten(-2).norm(dim=-1) / r.flatten(-2).norm(dim=-1).clamp_min(1e-30))[..., None, None]
        out[i] = g * r
    return out


def share(states: dict, edit: dict) -> float:
    """Median over heads of ‖edit‖ / ‖S‖ at the reply."""
    sh = torch.cat([(edit[i].flatten(-2).norm(dim=-1) / states[i][0].flatten(-2).norm(dim=-1).clamp_min(1e-30))
                    .flatten() for i in edit]).float()
    return round(sh.median().item(), 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", required=True, help="feedback-loop folder (turns.jsonl with open and other conditions)")
    ap.add_argument("--tx", required=True, help="transcript folder (sessions.jsonl: session definitions)")
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--turns", default="1,2,4,8,16")
    ap.add_argument("--gammas", default="0.5,1,2,4", help="all-rules top-up strengths")
    ap.add_argument("--own-gammas", default="1,2,4", help="per-rule top-up strengths")
    ap.add_argument("--rand-gammas", default="1,4", help="random-edit baselines (norms of the all-rules edit)")
    ap.add_argument("--pool", type=int, default=24, help="max replies scored per (chat, turn)")
    ap.add_argument("--sessions", type=int, default=0, help="only the first N sessions (0: all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="runs/push")
    ap.add_argument("--verbose", action="store_true", help="print the time after every context")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {**vars(a), "code_version": CODE_VERSION}
    if not (out / "config.json").exists():
        (out / "config.json").write_text(json.dumps(cfg, indent=1))
    with open(out / "configs.jsonl", "a") as f:
        f.write(json.dumps(cfg) + "\n")
    done = set((out / "done.txt").read_text().split()) if (out / "done.txt").exists() else set()

    sessions = S.load(Path(a.tx) / "sessions.jsonl")
    if a.sessions:
        sessions = sessions[: a.sessions]
    rows: dict[tuple[str, str, int], dict] = {}
    with open(Path(a.loop) / "turns.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["rollout"] == 0:
                rows[(r["cond"], r["session"], r["turn"])] = r
    turns = [int(x) for x in a.turns.split(",")]
    gammas = [float(x) for x in a.gammas.split(",") if x]
    own_g = [float(x) for x in a.own_gammas.split(",") if x]
    rand_g = [float(x) for x in a.rand_gammas.split(",") if x]
    keep_tok_g = 1.0  # per-token code lengths are kept for F, A:r, all@1 and own:r@1

    lm = load(a.model, threads=a.threads, dtype=a.dtype, device=a.device)
    assert lm.linear_layers, "the push analysis needs a model with GDN layers"
    end_id = lm.tok.convert_tokens_to_ids("<|im_end|>")
    t0 = time.time()

    for s in sessions:
        todo = [t for t in turns if f"{s.id}|{t}" not in done and ("open", s.id, t) in rows]
        if not todo:
            continue
        fp_all = rules_footprint(lm, s)
        fp_own = {r: rules_footprint(lm, s, (r,)) for r in s.reqs}
        for t in todo:
            hist = [rows[("open", s.id, u)]["draws"][rows[("open", s.id, u)]["kept"]]["reply"] for u in range(1, t)]
            sess = dataclasses.replace(s, replies=hist)
            rows_at = {c: rows[(c, s.id, t)] for c in ORDER + sorted({k[0] for k in rows}) if (c, s.id, t) in rows}
            pool = build_pool(rows_at, a.pool, seed_of(a.seed, s.id, t))
            ids = [lm.tok(it["reply"], add_special_tokens=False).input_ids + [end_id] for it in pool]
            probe = ids[0]
            ell: dict[str, list[float]] = {}
            tok: dict[str, list[list[float]]] = {}

            def run(name: str, cache, lp0, keep: bool, ids=ids, ell=ell, tok=tok) -> None:
                vals, toks = [], []
                for x in ids:
                    b = bits(lm, cache, lp0, x)
                    vals.append(round(b.sum().item(), 3))
                    if keep:
                        toks.append([round(v, 3) for v in b.tolist()])
                ell[name] = vals
                if keep:
                    tok[name] = toks
                if a.verbose:
                    print(f"  {name}: {len(ids)} replies ({time.time() - t0:.0f}s)", flush=True)

            pF = prompt(lm, turn_messages(s, hist, t, False))
            cF, lpF = prefill(lm, pF.ids)
            SF = gdn_states(lm, cF)
            run("F", cF, lpF, True)
            hF = hidden(lm, cF, probe)

            dirs, state = {}, {}
            for r in s.reqs:
                pA = prompt(lm, sess.messages(t, drop=r))
                cA, lpA = prefill(lm, pA.ids)
                run(f"A:{r}", cA, lpA, True)
                dirs[r] = hF - hidden(lm, cA, probe)
                SA = gdn_states(lm, cA)
                del cA
                cs, rel_t, rel_0 = [], [], []
                for i in lm.linear_layers:
                    dt = SF[i][0] - SA[i][0]
                    nS = SF[i][0].norm().item()
                    cs.append(round(flat_cos(dt.float(), fp_own[r][i].float()), 4))
                    rel_t.append(round(dt.norm().item() / nS, 5))
                    rel_0.append(round(fp_own[r][i].norm().item() / nS, 5))
                state[r] = {"cos": cs, "rel_now": rel_t, "rel_injected": rel_0}

            edits = {f"all@{g:g}": scaled(fp_all, g) for g in gammas}
            for r in s.reqs:
                for g in own_g:
                    edits[f"own:{r}@{g:g}"] = scaled(fp_own[r], g)
            for g in rand_g:
                edits[f"rand@{g:g}"] = random_like(fp_all, g, seed_of(a.seed, "rand", s.id))
            cos, ratio, shares = {}, {}, {}
            for name, dS in edits.items():
                st = {i: (SF[i][0] + dS[i].to(SF[i][0].dtype), SF[i][1]) for i in SF}
                shares[name] = share(SF, dS)
                keep = name == f"all@{keep_tok_g:g}" or (name.startswith("own:") and name.endswith(f"@{keep_tok_g:g}"))
                with gdn_swapped(lm, cF, st):
                    run(name, cF, lpF, keep)
                    d = hidden(lm, cF, probe) - hF
                cos[name], ratio[name] = {}, {}
                for r in s.reqs:
                    cos[name][r], ratio[name][r] = per_layer(d, dirs[r])
            del cF

            rec = {"session": s.id, "turn": t, "rules": s.reqs, "ctx_tokens": len(pF.ids),
                   "pool": [{"src": it["src"], "labels": it["labels"], "base_pass": it["base_pass"],
                             "n_tokens": len(x)} for it, x in zip(pool, ids)],
                   "tokens": [[lm.tok.decode([v]) for v in x] for x in ids],
                   "ell": ell, "tok": tok, "cos": cos, "ratio": ratio, "share": shares, "state": state,
                   "probe_src": pool[0]["src"]}
            with open(out / "push.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            with open(out / "done.txt", "a") as f:
                f.write(f"{s.id}|{t}\n")
            done.add(f"{s.id}|{t}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[{s.id} t{t}] pool {len(pool)}, contexts {len(ell)} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
