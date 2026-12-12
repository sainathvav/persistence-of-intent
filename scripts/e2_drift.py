"""E2 + E3 (i-iii): drift of each requirement's effect with session age, split by pathway, plus the
decay / erase accounting of its GDN footprint (D1, D2) and the attention mass on its bullet.

Needs transcripts (scripts/build_transcripts.py). For each session and age k in --ages, the probe is turn
k+1, whose context holds the rules and turns 1..k with their transcript replies. Per probe:
  * one prefill of F's context (gates recorded during it), shared by everything below;
  * n replies sampled from that cache, checked for every requirement;
  * every reply scored under F once; then, one requirement at a time (so only its caches are alive):
    caches A, G, K -> per-string and KL effects and Shapley shares (as in E1), and
    D1/D2: dS0 = S_F - S_A at the end of the rules block, transported through the rest of the context with
    F's recorded gates; per layer and head: |dS0|, decay, erase, cosine and norm ratio against the true dS
    at the probe, and the requirement's share of the state |dS|/|S_F| (what the RMS-normalized readout sees);
  * E3-iii: attention mass of the reply's queries on each rule's bullet, under F.
Memory at a 33k-token context: gates on CPU (k in bf16, ~2.6 GB of RAM), one requirement's caches on GPU.

    uv run python scripts/e2_drift.py --tx runs/tx_2b --ages 0,4,16 --n 4 --out runs/e2_2b
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as Fn

from hid import CODE_VERSION
from hid import sessions as S
from hid.checks import analyze, base_pass
from hid.measure import effects, four_caches
from hid.model import GateRecorder, attention_mass, decode, gdn_states, load, prefill, prompt, sample, score
from hid.requirements import evaluate
from hid.transport import halflife, transport


@torch.no_grad()
def prefix_states(lm, ids: list[int]) -> dict:
    return gdn_states(lm, lm.model(input_ids=lm.t([ids]), use_cache=True, logits_to_keep=1).past_key_values)


def stacked_gates(lm, rec: GateRecorder, start: int):
    """Gates of all GDN layers from token `start` on, heads stacked (layer-major), on CPU, without
    holding two full copies at once."""
    L = lm.linear_layers
    g0, _, k0 = rec.cat(L[0])
    T, H, d = g0.shape[0] - start, g0.shape[1], k0.shape[2]
    g = torch.empty(T, len(L) * H)
    b = torch.empty(T, len(L) * H)
    k = torch.empty(T, len(L) * H, d, dtype=k0.dtype)
    del g0, k0
    for li, layer in enumerate(L):
        gl, bl, kl = rec.cat(layer)
        sl = slice(li * H, (li + 1) * H)
        g[:, sl], b[:, sl], k[:, sl] = gl[start:], bl[start:], kl[start:]
        rec.rec[layer] = []  # free as we go
    return g, b, k, H


@torch.no_grad()
def gdn_rows(lm, gates, H: int, s0F: dict, sTF: dict, s0A: dict, sTA: dict) -> list[dict]:
    g, b, k, hl = gates
    L = lm.linear_layers
    dS0 = torch.cat([(s0F[i][0] - s0A[i][0])[0].float() for i in L])
    true = torch.cat([(sTF[i][0] - sTA[i][0])[0].float() for i in L]).cpu()
    tr = transport(dS0, g, b, k)
    cos = Fn.cosine_similarity(tr["dir"].flatten(1), true.flatten(1), dim=1)
    ratio = true.flatten(1).norm(dim=1) / tr["n0"].float().clamp_min(1e-30)
    SF0 = torch.cat([s0F[i][0][0].float() for i in L]).cpu().flatten(1).norm(dim=1)
    SFT = torch.cat([sTF[i][0][0].float() for i in L]).cpu().flatten(1).norm(dim=1)
    rel0 = tr["n0"].float() / SF0.clamp_min(1e-30)
    relT = true.flatten(1).norm(dim=1) / SFT.clamp_min(1e-30)
    # predicted share at the end; below ~1e-6 the true difference of two float32 states is rounding noise,
    # so cos / true_ratio are meaningless for that head (the analysis must drop it, not weight it by n0)
    pred_relT = (tr["logn"].double().exp() / SFT.double().clamp_min(1e-30)).float()
    rows = []
    for li, layer in enumerate(L):
        sl = slice(li * H, (li + 1) * H)
        rows.append({"layer": layer, "T": int(g.shape[0]),
                     "n0": tr["n0"][sl].tolist(), "decay": tr["decay"][sl].tolist(),
                     "erase": tr["erase"][sl].tolist(), "true_ratio": ratio[sl].tolist(),
                     "cos": cos[sl].tolist(), "halflife": hl[sl].tolist(),
                     "rel0": rel0[sl].tolist(), "relT": relT[sl].tolist(),
                     "logn": tr["logn"][sl].tolist(), "pred_relT": pred_relT[sl].tolist(),
                     "resolved": (pred_relT[sl] >= 1e-6).tolist()})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tx", required=True, help="transcript run directory")
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--ages", default="0,4,16")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--dtype", default="float32", help="float32 (CPU default) or bfloat16 (GPU)")
    ap.add_argument("--device", default=None, help="cuda / cpu; default: cuda if available")
    ap.add_argument("--no-kl", action="store_true")
    ap.add_argument("--no-gdn", action="store_true", help="skip the D1/D2 accounting")
    ap.add_argument("--no-attn", action="store_true", help="skip the attention-mass measurement (E3-iii)")
    ap.add_argument("--out", default="runs/e2")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({**vars(a), "code_version": CODE_VERSION}, open(out / "config.json", "w"), indent=1)
    sessions = S.load(Path(a.tx) / "sessions.jsonl")
    ages = [int(x) for x in a.ages.split(",")]
    done = set(open(out / "done.txt").read().split()) if (out / "done.txt").exists() else set()
    lm = load(a.model, threads=a.threads, dtype=a.dtype, device=a.device)
    has_gdn = bool(lm.linear_layers) and not a.no_gdn
    t0 = time.time()
    for si, s in enumerate(sessions):
        for k in ages:
            key = f"{s.id}@{k}"
            if key in done or len(s.replies) < k:
                continue
            buf: dict[str, list] = {"samples": [], "effects": [], "gdn": [], "attn": []}
            turn = k + 1
            p, ctx = s.problem(turn), s.ctx(turn)
            pF = prompt(lm, s.messages(turn))

            # one prefill of F, recording the gates if needed
            with (GateRecorder(lm) if has_gdn else contextlib.nullcontext()) as rec:
                Fpre = prefill(lm, pF.ids)
            if has_gdn:
                endF = pF.span(S.SYSTEM_TAIL)[1]  # just past the rules block's closing sentence
                g, b, kk, H = stacked_gates(lm, rec, endF)
                gates = (g, b, kk, halflife(g))
                del rec
                sTF, s0F = gdn_states(lm, Fpre[0]), prefix_states(lm, pF.ids[:endF])

            replies = sample(lm, pF.ids, a.n, seed=7000 + si * 100 + k, temperature=a.temperature,
                             max_new=a.max_new, cache=Fpre[0], first_lp=Fpre[1])
            labels = []
            for j, (ids, fin) in enumerate(replies):
                text = decode(lm, ids)
                r = analyze(text, p)
                lab = evaluate(r, p, ctx, s.reqs)
                labels.append(lab)
                buf["samples"].append({"session": s.id, "age": k, "j": j, "ids": ids, "finished": fin,
                                       "reply": text, "labels": lab, "base_pass": base_pass(r)})
            ok = [(j, ids) for j, (ids, _) in enumerate(replies) if len(ids) >= 2]
            F_scored = {}  # token log-probs on the device; full rows on the CPU (~0.4 GB per reply at fp32)
            for j, ids in ok:
                lp, full = score(lm, Fpre[0], ids, full=not a.no_kl)
                F_scored[j] = (lp, full.cpu() if full is not None else None)
                del full

            for rid in s.reqs:  # one requirement's caches alive at a time
                pA = prompt(lm, s.messages(turn, drop=rid))
                c = four_caches(lm, pF, pA, F=Fpre)
                for j, ids in ok:
                    e = effects(lm, c, ids, kl=not a.no_kl, F_scored=F_scored[j])
                    e.pop("kl_tok_A", None)
                    buf["effects"].append({"session": s.id, "age": k, "ctx_tokens": len(pF.ids), "req": rid,
                                           "j": j, "label": labels[j][rid], **e})
                if has_gdn:
                    endA = pA.span(S.SYSTEM_TAIL)[1]
                    rows = gdn_rows(lm, gates, H, s0F, sTF, prefix_states(lm, pA.ids[:endA]),
                                    gdn_states(lm, c.A))
                    buf["gdn"].append({"session": s.id, "age": k, "req": rid, "layers": rows})
                del c
            del F_scored

            if not a.no_attn:  # E3-iii: mass of the reply's queries on each rule's bullet, under F
                spans = {rid: pF.span(s.bullet(rid)) for rid in s.reqs}
                for j, ids in ok:
                    m = attention_mass(lm, Fpre[0], ids, spans)
                    for rid in s.reqs:
                        buf["attn"].append({"session": s.id, "age": k, "req": rid, "j": j,
                                            "mass_mean": m[rid].mean().item(),
                                            "mass_by_layer": m[rid].mean(dim=(1, 2)).tolist(),
                                            "prompt_mass_mean": m["_all_prompt"].mean().item()})
            del Fpre
            if has_gdn:
                del gates, g, b, kk
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            for name, rows in buf.items():
                with open(out / f"{name}.jsonl", "a") as f:
                    for row in rows:
                        f.write(json.dumps(row) + "\n")
            with open(out / "done.txt", "a") as f:
                f.write(key + "\n")
            print(f"[{key}] ctx {len(pF.ids)} tok, pass "
                  + " ".join(f"{rid}={sum(l[rid] is True for l in labels)}/{sum(l[rid] is not None for l in labels)}"
                             for rid in s.reqs) + f" ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
