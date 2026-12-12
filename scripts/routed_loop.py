"""Confirmatory run for the routed controller, on fresh chats that mix the core 12 rules with held-out rules.

    PYTHONPATH=. uv run python scripts/routed_loop.py --model Qwen/Qwen3.5-2B --out runs/routed_2b

Chats (drawn once, saved to <out>/sessions.jsonl and reused on resume): --chats chats of --turns turns, 5 rules each,
conflict-free, from the core 12 plus HELD_OUT (rules never used after E1; seed --session-seed, not 100, so the chats
are new). Conditions (all on the same chats; the routed ones share their random numbers attempt by attempt):

  open        no control: K draws per turn, the first is kept (as in scripts/feedback_loop.py)
  loop        check every reply: K draws per turn, the one meeting the most rules is kept (hid.control.choose)
  route-base  the verify-and-repair loop (handout Thm 5.5) with Post = every rule of the chat met AND the base tests
              pass. Per turn: draw one reply; repair what is repairable (hid/repair.py); if Post fails, draw again,
              up to --budget-first draws at turn 1 and --budget later; keep the first reply meeting Post, else the
              best (tests first, then rules met). No top-up.
  route-ind   route-base, and a redraw after a failure of rule r adds rule r's own fading-memory trace γ_r·ΔS₀(r)
              when r is routed to the top-up by a FIXED table cached from earlier chats: γ_match from the push
              analysis for core rules (French 1.7, type annotations 2.2; others not routed), and for held-out rules
              the pre-registered carrier of the rule bank (predicted "G" → γ = 1). This is the inductive router.
  route-tx    the same, but the routing is MEASURED on this chat at turn 1 (the transductive router): for each of the
              chat's rules, the residual-stream change its own trace causes on the chat's first draft vs the change
              the rule's line causes (cosine over the deeper half of the layers). Routed to the top-up when the cosine
              ≥ --sensor-cos, with γ_r = 1 / (median norm ratio there), clipped to [0.5, 2].

Policies that need NO repair (the repair is a tool some rules lack; these use only sampling and the verifier):

  seed<n>     the first n replies are corrected by search: draws in batches of 4 until one meets Post, up to
              --seed-search draws, then (with --teacher) up to --teacher-search draws from a stronger model; if none
              meets Post, the best (tests first, then rules met) is kept. After turn n: no control, with K draws per
              turn so the model's own compliance under the corrected history is measured. seed0 = open.
  oracle<n>   like seed<n>, but the correction may also use the deterministic repair, as a research instrument:
              the most reliable way we have to make the first n replies fully correct. It measures what a correct
              prefix is worth, whatever it costs to obtain; seed<n> measures what the deployable search achieves.
  teach<n>    the first n replies are written by a stronger model (--teacher, required): up to --teacher-search
              teacher draws per turn, keeping the first that meets Post, else the best (tests first, then rules met).
              No base-model draws and no repair at those turns. After turn n: no control, as in seed<n>. Its policy
              FLOPs at the taught turns are the teacher's (the base model's prefill there is executed but not counted).
  monitor     seed, then defend: turn 1 corrected as in seed1; at later turns one draw, and only if it fails Post a
              corrective search of up to --monitor-search draws (and the teacher). The history stays compliant
              wherever the search succeeds, which is where a draw is likeliest to pass (the chain's good state).
  defend      monitor with a reachable target: turn 1 as in monitor (identical draws); at later turns one draw, and
              only if it fails the base tests or breaks a rule the chat currently HOLDS (the rule's most recent
              applicable kept reply met it) a search of up to --defend-search draws, keeping the first that passes
              the tests and breaks no held rule, else the best (tests, then held rules met, then rules met). Rules
              the chat doesn't hold are not chased. The search draws one reply at a time (--defend-batch), so it
              stops as soon as one is accepted. Base model only after turn 1, even with --teacher.
  teach-defend  turn 1 written by the stronger model as in teach1 (identical draws), then defend.

Cost (every row's `cost`): what the run executed and what the policy itself needs. Every model call goes through a
meter: FLOPs are estimated per call as 2 × (parameters of the model's Linear layers) per token, plus the attention
scores of the full-attention layers (4 × heads × head_dim × context per token and layer) and the GDN state updates
(6 × heads × d_k × d_v per token and layer); the LM head counts only for the positions whose logits are computed.
Batched generation is counted per sequence at its own length (padding steps are not counted). Measured times: GPU
(model calls, synchronized) and CPU (checkers, tests, repair) seconds, and the turn's wall time.
  flops, flops_base, flops_teacher   everything executed this turn (incl. the extra draws open and the seed<n> coast
                                     turns sample only to measure the model's own compliance)
  policy_flops, generated_tokens     what the policy itself needs (open: the prefill and one draw; loop: all K draws)
  prompt_tokens, forward_tokens      tokens prefilled; tokens teacher-forced by the sensor
  gen_tokens_run, gpu_s, cpu_s, wall_s

Rows (turns.jsonl) follow scripts/feedback_loop.py (draws, kept), so loop_report and the dashboard can read them; a
draw has a `source` (sample / topup:R6@1.7 / repair). Routed rows add `actions`, `cost` and, at turn 1, `route`
(and `sensor` for route-tx). Resumable per turn. Report: scripts/routed_report.py.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import re
import statistics as st
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feedback_loop
import push_analysis
from feedback_loop import rules_footprint, seed_of, turn_messages

from hid import CODE_VERSION
from hid import model as M
from hid import sessions as S
from hid.checks import analyze, base_pass
from hid.control import choose, compliant
from hid.model import cache_len, decode, gdn_states, gdn_swapped, load, prompt
from hid.repair import REPAIRS
from hid.repair import repair_all as _repair_all
from hid.requirements import BY_ID, CORE12, evaluate

HELD_OUT = ["R1p", "R2p", "R4", "R10p", "R18p", "R12"]
CONDS = ("open", "loop", "route-base", "route-ind", "route-tx", "monitor", "defend", "teach-defend")
SEED = re.compile(r"(seed|oracle|teach)(\d+)")
# the inductive router: cached from the 12 calibration chats (push analysis, runs_v8: γ_match ≤ 2.5), and the rule
# bank's pre-registered carrier for rules never measured
IND_TABLE = {"R6": 1.7, "R3": 2.2}


# ---------------------------------------------------------------- cost meter

class Meter:
    """Per-turn counters for every model call (analytic FLOPs, tokens, synchronized GPU time) and CPU work."""

    def __init__(self):
        self.spec: dict[int, dict] = {}
        self.c: dict[str, float] = {}

    def register(self, lm, who: str) -> dict:
        cfg = getattr(lm.model.config, "text_config", lm.model.config)
        head = lm.model.get_output_embeddings()
        lin = sum(m.weight.numel() for n, m in lm.model.named_modules()
                  if isinstance(m, torch.nn.Linear) and m is not head and "visual" not in n)
        heads = getattr(cfg, "num_attention_heads", 0)
        hd = getattr(cfg, "head_dim", None) or (cfg.hidden_size // max(heads, 1))
        gdn = (getattr(cfg, "linear_num_value_heads", 0) * getattr(cfg, "linear_key_head_dim", 0)
               * getattr(cfg, "linear_value_head_dim", 0))
        spec = {"who": who, "P": lin, "Phead": head.weight.numel() if head is not None else 0,
                "n_attn": len(lm.attn_layers), "attn": heads * hd, "n_gdn": len(lm.linear_layers), "gdn": gdn}
        self.spec[id(lm.model)] = spec
        return spec

    @staticmethod
    def fwd(spec, n, ctx0, logits=1) -> float:
        """FLOPs of one forward over n new tokens after ctx0 cached ones."""
        return (2 * spec["P"] * n + 2 * spec["Phead"] * logits
                + spec["n_attn"] * 4 * spec["attn"] * (n * ctx0 + n * (n + 1) / 2)
                + spec["n_gdn"] * 6 * spec["gdn"] * n)

    def gen_flops(self, spec, prompt_len, new, prefilled=True) -> float:
        f = 0.0 if prefilled else self.fwd(spec, prompt_len, 0)
        # one token per step; the step's context is the prompt plus what was generated before it
        return f + 2 * spec["P"] * new + 2 * spec["Phead"] * new + spec["n_attn"] * 4 * spec["attn"] * (
            new * prompt_len + new * (new - 1) / 2) + spec["n_gdn"] * 6 * spec["gdn"] * new

    def reset(self):
        self.c = {"flops_base": 0.0, "flops_teacher": 0.0, "prompt_tokens": 0, "forward_tokens": 0,
                  "gen_tokens_run": 0, "gpu_s": 0.0, "cpu_s": 0.0}

    def add(self, lm, flops, **tok):
        self.c["flops_" + self.spec[id(lm.model)]["who"]] += flops
        for k, v in tok.items():
            self.c[k] += v

    @contextlib.contextmanager
    def timed(self, key):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter()
        try:
            yield
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.c[key] += time.perf_counter() - t

    def snapshot(self) -> dict:
        out = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.c.items()}
        out["flops"] = self.c["flops_base"] + self.c["flops_teacher"]
        return out


METER = Meter()


def prefill(lm, ids, *args, **kw):
    with METER.timed("gpu_s"):
        out = M.prefill(lm, ids, *args, **kw)
    METER.add(lm, Meter.fwd(METER.spec[id(lm.model)], len(ids), 0), prompt_tokens=len(ids))
    return out


def sample(lm, ids, n, *args, cache=None, first_lp=None, **kw):
    with METER.timed("gpu_s"):
        outs = M.sample(lm, ids, n, *args, cache=cache, first_lp=first_lp, **kw)
    spec = METER.spec[id(lm.model)]
    if cache is None:  # generate() prefilled the prompt itself (once per call)
        METER.add(lm, Meter.fwd(spec, len(ids), 0), prompt_tokens=len(ids))
    for oid, _ in outs:
        METER.add(lm, METER.gen_flops(spec, len(ids), len(oid)), gen_tokens_run=len(oid))
    return outs


def hidden(lm, cache, ids):
    n0 = cache_len(cache)
    with METER.timed("gpu_s"):
        out = push_analysis.hidden(lm, cache, ids)
    METER.add(lm, Meter.fwd(METER.spec[id(lm.model)], len(ids) - 1, n0), forward_tokens=len(ids) - 1)
    return out


def repair_all(*args, **kw):
    with METER.timed("cpu_s"):
        return _repair_all(*args, **kw)


feedback_loop.prefill = prefill  # rules_footprint's prefills are metered too


def inductive_route(rules):
    out = {}
    for r in rules:
        if r in IND_TABLE:
            out[r] = IND_TABLE[r]
        elif r not in CORE12 and BY_ID[r].predicted == "G":
            out[r] = 1.0
    return out


def best_index(draws) -> int:
    """When no draw meets Post: tests first, then rules met, then the earliest."""
    return max(range(len(draws)), key=lambda i: (draws[i]["base_pass"],
                                                 sum(v is not False for v in draws[i]["labels"].values()), -i))


def search_fix(lm, teacher, s, hist, t, p_ids, cF, lp0, a, seeds, budget, use_repair=False, accept=None, batch=4):
    """Corrective search: batches of up to `batch` draws until one is accepted (default: meets Post), base model then
    the teacher; with use_repair each failing draw is also repaired (oracle conditions only). Returns draws, the kept
    index (the first accepted, else best_index), the cost."""
    accept = accept or post
    prob, ctx = s.problem(t), s.ctx(t)
    draws, cost = [], {"generated_tokens": 0, "samples": 0, "teacher_tokens": 0, "teacher_samples": 0}
    for who, model, limit in (("sample", lm, budget), ("teacher", teacher, a.teacher_search if teacher else 0)):
        if model is None:
            continue
        ids = p_ids if model is lm else prompt(model, turn_messages(s, hist, t, False)).ids
        b = 0
        while b < limit:
            n = min(batch, limit - b)
            kw = {"cache": cF, "first_lp": lp0} if model is lm else {}
            outs = sample(model, ids, n, seed=seed_of(*seeds, who, b), temperature=a.temperature, max_new=a.max_new,
                          **kw)
            b += n
            for oid, fin in outs:
                d = judge(model, decode(model, oid), oid, fin, prob, ctx, s.reqs, who)
                draws.append(d)
                if use_repair and fin and not post(d):
                    new = repair_all(d["reply"], prob, ctx, s.reqs, d["labels"])
                    if new != d["reply"]:
                        draws.append(judge(model, new, oid, fin, prob, ctx, s.reqs, f"repair of #{len(draws) - 1}"))
                        cost["repairs"] = cost.get("repairs", 0) + 1
                key = "teacher_" if who == "teacher" else ""
                cost[f"{key}tokens" if key else "generated_tokens"] += len(oid)
                cost[f"{key}samples" if key else "samples"] += 1
            hit = next((i for i, d in enumerate(draws) if accept(d)), None)
            if hit is not None:
                return draws, hit, cost
    return draws, (best_index(draws) if draws else None), cost


def post(d) -> bool:
    return d["compliant"] and d["base_pass"]


def guard(lm, teacher, s, hist, t, p_ids, cF, lp0, a, seeds, budget, accept, best, batch=4):
    """One draw; only if `accept` rejects it, a corrective search of up to `budget` draws in batches of `batch`.
    Keeps the first accepted draw, else `best(draws)`. Used by monitor (accept = Post, batches of 4) and defend
    (accept = tests + held rules, one draw at a time: each extra draw costs only its generation, the prefill is
    shared)."""
    prob, ctx = s.problem(t), s.ctx(t)
    ids, fin = sample(lm, p_ids, 1, seed=seed_of(*seeds, 0), temperature=a.temperature, max_new=a.max_new, cache=cF,
                      first_lp=lp0)[0]
    first = judge(lm, decode(lm, ids), ids, fin, prob, ctx, s.reqs, "sample")
    cost = {"generated_tokens": len(ids), "samples": 1, "teacher_tokens": 0, "teacher_samples": 0}
    if accept(first):
        return [first], 0, cost
    more, k2, c2 = search_fix(lm, teacher, s, hist, t, p_ids, cF, lp0, a, seeds, budget, accept=accept, batch=batch)
    draws = [first] + more
    kept = 1 + k2 if k2 is not None and accept(more[k2]) else best(draws)
    for ck, v in c2.items():
        cost[ck] = cost.get(ck, 0) + v
    return draws, kept, cost


def update_held(held: set, labels: dict) -> None:
    """A rule is held while its most recent applicable kept reply met it."""
    for r, v in labels.items():
        if v is True:
            held.add(r)
        elif v is False:
            held.discard(r)


def defend_ok(held):
    return lambda d: d["base_pass"] and all(d["labels"].get(r) is not False for r in held)


def defend_best(held):
    return lambda draws: max(range(len(draws)), key=lambda i: (
        draws[i]["base_pass"], sum(draws[i]["labels"].get(r) is not False for r in held),
        sum(v is not False for v in draws[i]["labels"].values()), -i))


def judge(lm, text, ids, finished, prob, ctx, rules, source) -> dict:
    with METER.timed("cpu_s"):  # checkers and the base tests (the code is executed)
        r = analyze(text, prob)
        labels = evaluate(r, prob, ctx, rules)
    return {"reply": text, "n_tokens": len(ids) if ids is not None else None, "finished": finished,
            "labels": labels, "base_pass": base_pass(r), "compliant": compliant(labels), "source": source}


@torch.no_grad()
def sensor(lm, s, cF, fp_own, draft_ids, hist, cos_min):
    """Per rule: cosine (deeper half of the layers) between the residual change the rule's own trace causes on the
    first draft and the change the rule's line causes; γ from the size ratio there."""
    if len(draft_ids) < 2:
        return {}, {}, 0
    hF = hidden(lm, cF, draft_ids)
    SF = gdn_states(lm, cF)
    L = hF.shape[0]
    deep = range(L // 2, L)
    sess = dataclasses.replace(s, replies=hist)
    route, info, n_tok = {}, {}, 0
    for r in s.reqs:
        ids_a = prompt(lm, sess.messages(1, drop=r)).ids
        n_tok += len(ids_a) + 2 * len(draft_ids)
        cA, _ = prefill(lm, ids_a)
        ref = hF - hidden(lm, cA, draft_ids)
        del cA
        st_ = {i: (SF[i][0] + fp_own[r][i].to(SF[i][0].dtype), SF[i][1]) for i in SF}
        with gdn_swapped(lm, cF, st_):
            d = hidden(lm, cF, draft_ids) - hF
        cos, rat = [], []
        for i in deep:
            na, nb = d[i].norm().item(), ref[i].norm().item()
            if na > 0 and nb > 0:
                cos.append((d[i] * ref[i]).sum().item() / (na * nb))
                rat.append(na / nb)
        c = st.mean(cos) if cos else float("nan")
        ratio = st.median(rat) if rat else float("nan")
        info[r] = {"cos": round(c, 4), "ratio": round(ratio, 4)}
        if not math.isnan(c) and c >= cos_min and ratio > 0:
            route[r] = round(min(2.0, max(0.5, 1.0 / ratio)), 3)
    return route, info, n_tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--chats", type=int, default=16)
    ap.add_argument("--turns", type=int, default=12)
    ap.add_argument("--session-seed", type=int, default=200)
    ap.add_argument("--rollouts", type=int, default=1)
    ap.add_argument("--only", default="", help="comma-separated chat ids to run (default: all)")
    ap.add_argument("--k", type=int, default=4, help="draws per turn for open and loop")
    ap.add_argument("--budget-first", type=int, default=4, help="routed: max draws at turn 1")
    ap.add_argument("--budget", type=int, default=2, help="routed: max draws per later turn")
    ap.add_argument("--sensor-cos", type=float, default=0.4)
    ap.add_argument("--seed-search", type=int, default=16, help="seed<n>/monitor: max base draws to correct a reply")
    ap.add_argument("--monitor-search", type=int, default=4, help="monitor: max base draws after a failed reply")
    ap.add_argument("--defend-search", type=int, default=4, help="defend: max base draws after a rejected reply")
    ap.add_argument("--defend-batch", type=int, default=1, help="defend: draws per batch in that search")
    ap.add_argument("--teacher", default="", help="optional stronger model for the corrective search")
    ap.add_argument("--teacher-dtype", default="bfloat16")
    ap.add_argument("--teacher-search", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="runs/routed")
    a = ap.parse_args()

    conds = [c for c in a.conds.split(",") if c]
    assert all(c in CONDS or SEED.fullmatch(c) for c in conds), conds
    if any(c.startswith("teach") for c in conds) and not a.teacher:
        ap.error("teach<n> and teach-defend need --teacher (a stronger model, e.g. Qwen/Qwen3.5-4B)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {**vars(a), "held_out": HELD_OUT, "ind_table": IND_TABLE, "code_version": CODE_VERSION}
    if not (out / "config.json").exists():
        (out / "config.json").write_text(json.dumps(cfg, indent=1))
    with open(out / "configs.jsonl", "a") as f:
        f.write(json.dumps(cfg) + "\n")
    if (out / "sessions.jsonl").exists():
        sessions = S.load(out / "sessions.jsonl")
    else:
        sessions = S.draw_sessions(a.chats, 5, CORE12 + HELD_OUT, turns=a.turns, seed=a.session_seed, prefix="u",
                                   placement="user")
        S.save(sessions, out / "sessions.jsonl")
    if a.only:
        sessions = [s for s in sessions if s.id in set(a.only.split(","))]
    done = set((out / "done.txt").read_text().split()) if (out / "done.txt").exists() else set()
    have: dict[tuple, dict] = {}
    if (out / "turns.jsonl").exists():
        with open(out / "turns.jsonl") as f:
            for line in f:
                r = json.loads(line)
                have.setdefault((r["session"], r["cond"], r["rollout"]), {})[r["turn"]] = r

    lm = load(a.model, threads=a.threads, dtype=a.dtype, device=a.device)
    teacher = load(a.teacher, threads=a.threads, dtype=a.teacher_dtype, device=a.device) if a.teacher else None
    spec_base = METER.register(lm, "base")
    if teacher is not None:
        METER.register(teacher, "teacher")
    print(f"meter: base {spec_base['P'] / 1e9:.2f}B linear params + head {spec_base['Phead'] / 1e6:.0f}M, "
          f"{spec_base['n_attn']} attention layers × {spec_base['attn']}, {spec_base['n_gdn']} GDN layers", flush=True)
    if any(c in ("route-ind", "route-tx") for c in conds):
        assert lm.linear_layers, "the top-up needs a model with GDN layers"
    t0 = time.time()

    def write(row):
        with open(out / "turns.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")

    for ro in range(a.rollouts):
        for s in sessions:
            fp_cache: dict[str, dict] = {}

            def fp(r, s=s, fp_cache=fp_cache):
                if r not in fp_cache:
                    fp_cache[r] = rules_footprint(lm, s, (r,))
                return fp_cache[r]

            for cond in conds:
                key = f"{s.id}|{cond}|{ro}"
                if key in done:
                    continue
                rows = have.get((s.id, cond, ro), {})
                hist, route, held = [], None, set()
                for t in range(1, a.turns + 1):
                    if t in rows:  # resume
                        r = rows[t]
                        hist.append(r["draws"][r["kept"]]["reply"])
                        update_held(held, r["draws"][r["kept"]]["labels"])
                        route = r.get("route", route)
                        continue
                    prob, ctx = s.problem(t), s.ctx(t)
                    METER.reset()
                    t_turn = time.perf_counter()
                    p = prompt(lm, turn_messages(s, hist, t, False))
                    cF, lp0 = prefill(lm, p.ids)
                    row = {"session": s.id, "cond": cond, "rollout": ro, "turn": t, "ctx_tokens": len(p.ids)}
                    m = SEED.fullmatch(cond)
                    fix_now = bool(m and t <= int(m.group(2))) or (cond in ("monitor", "defend", "teach-defend")
                                                                  and t == 1)
                    teach = fix_now and ((bool(m) and m.group(1) == "teach") or cond == "teach-defend")
                    if fix_now:  # teach: no base-model draws, only the teacher's; defend's turn 1 = monitor's
                        draws, kept, c2 = search_fix(lm, None if cond == "defend" else teacher, s, hist, t, p.ids, cF,
                                                     lp0, a, (a.seed, s.id, ro, t), 0 if teach else a.seed_search,
                                                     use_repair=bool(m) and m.group(1) == "oracle")
                        row.update(controlled=True, seeded=True, kept=kept, draws=draws,
                                   cost={"repairs": 0, **c2, "prefill_tokens": len(p.ids), "topups": 0})
                        if teach:
                            row["teacher"] = a.teacher
                    elif cond == "monitor":
                        draws, kept, cost = guard(lm, teacher, s, hist, t, p.ids, cF, lp0, a, (a.seed, s.id, ro, t),
                                                  a.monitor_search, post, best_index)
                        row.update(controlled=True, kept=kept, draws=draws,
                                   cost={**cost, "prefill_tokens": len(p.ids), "repairs": 0, "topups": 0})
                    elif cond in ("defend", "teach-defend"):
                        draws, kept, cost = guard(lm, None, s, hist, t, p.ids, cF, lp0, a, (a.seed, s.id, ro, t),
                                                  a.defend_search, defend_ok(held), defend_best(held),
                                                  batch=a.defend_batch)
                        row.update(controlled=True, kept=kept, draws=draws, held=sorted(held),
                                   cost={**cost, "prefill_tokens": len(p.ids), "repairs": 0, "topups": 0})
                    elif cond in ("open", "loop") or m:
                        outs = sample(lm, p.ids, a.k, seed=seed_of(a.seed, s.id, ro, t), temperature=a.temperature,
                                      max_new=a.max_new, cache=cF, first_lp=lp0)
                        draws = [judge(lm, decode(lm, ids), ids, fin, prob, ctx, s.reqs, "sample") for ids, fin in outs]
                        kept = choose(draws) if cond == "loop" else 0
                        gen = sum(d["n_tokens"] for d in draws) if cond == "loop" else draws[0]["n_tokens"]
                        row.update(controlled=cond == "loop", kept=kept, draws=draws, seeded=False,
                                   cost={"generated_tokens": gen, "samples": a.k if cond == "loop" else 1,
                                         "prefill_tokens": len(p.ids), "repairs": 0, "topups": 0})
                    else:
                        budget = a.budget_first if t == 1 else a.budget
                        if route is None and cond == "route-ind":
                            route = inductive_route(s.reqs)
                        draws, actions, cost = [], [], {"generated_tokens": 0, "samples": 0,
                                                       "prefill_tokens": len(p.ids), "repairs": 0, "topups": 0}
                        kept, failing = None, []
                        for k in range(budget):
                            top = {r: route[r] for r in failing if route and r in route} if k > 0 else {}
                            seed = seed_of(a.seed, s.id, ro, t, k)
                            if top:
                                SF = gdn_states(lm, cF)
                                edit = {i: sum(g * fp(r)[i] for r, g in top.items()) for i in SF}
                                st_ = {i: (SF[i][0] + edit[i].to(SF[i][0].dtype), SF[i][1]) for i in SF}
                                with gdn_swapped(lm, cF, st_):
                                    ids, fin = sample(lm, p.ids, 1, seed=seed, temperature=a.temperature,
                                                      max_new=a.max_new, cache=cF, first_lp=lp0)[0]
                                src = "topup:" + "+".join(f"{r}@{g:g}" for r, g in top.items())
                                cost["topups"] += 1
                            else:
                                ids, fin = sample(lm, p.ids, 1, seed=seed, temperature=a.temperature,
                                                  max_new=a.max_new, cache=cF, first_lp=lp0)[0]
                                src = "sample"
                            cost["samples"] += 1
                            cost["generated_tokens"] += len(ids)
                            d = judge(lm, decode(lm, ids), ids, fin, prob, ctx, s.reqs, src)
                            draws.append(d)
                            if t == 1 and k == 0 and cond == "route-tx" and route is None:
                                fp_all = {r: fp(r) for r in s.reqs}
                                route, info, _ = sensor(lm, s, cF, fp_all, ids, hist, a.sensor_cos)
                                row["sensor"] = info
                                actions.append(f"sensor routed {sorted(route)} to the top-up")
                            cand = d
                            bad = [r for r, v in d["labels"].items() if v is False and r in REPAIRS]
                            if bad and fin:
                                new = repair_all(d["reply"], prob, ctx, s.reqs, d["labels"])
                                if new != d["reply"]:
                                    cand = judge(lm, new, ids, fin, prob, ctx, s.reqs, f"repair of #{len(draws) - 1}")
                                    draws.append(cand)
                                    cost["repairs"] += 1
                            actions.append(f"#{k} {src}: rules {'ok' if cand['compliant'] else 'fail'}, "
                                           f"tests {'pass' if cand['base_pass'] else 'fail'}")
                            if post(cand):
                                kept = len(draws) - 1
                                break
                            failing = [r for r, v in cand["labels"].items() if v is False]
                        if kept is None:  # none met Post: tests first, then rules met, then the earliest
                            kept = max(range(len(draws)), key=lambda i: (
                                draws[i]["base_pass"], sum(v is not False for v in draws[i]["labels"].values()), -i))
                        row.update(controlled=True, kept=kept, draws=draws, actions=actions, cost=cost)
                        if t == 1:
                            row["route"] = route or {}
                    del cF
                    snap = METER.snapshot()
                    kd = row["draws"][row["kept"]]
                    if cond == "open" or (m and not fix_now):  # the policy keeps one draw; the rest only measure
                        pol = (Meter.fwd(spec_base, len(p.ids), 0)
                               + METER.gen_flops(spec_base, len(p.ids), kd["n_tokens"] or 0))
                    elif teach:  # the base model's prefill of this turn is executed but not needed
                        pol = snap["flops"] - Meter.fwd(spec_base, len(p.ids), 0)
                    else:
                        pol = snap["flops"]
                    row["cost"].update(snap, policy_flops=pol, wall_s=round(time.perf_counter() - t_turn, 3))
                    write(row)
                    hist.append(row["draws"][row["kept"]]["reply"])
                    update_held(held, row["draws"][row["kept"]]["labels"])
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    kd = row["draws"][row["kept"]]
                    print(f"[{s.id} {cond} r{ro} t{t}] kept #{row['kept']} ({kd['source']}): rules "
                          f"{sum(v is not False for v in kd['labels'].values())}/{len(kd['labels'])}, tests "
                          f"{'pass' if kd['base_pass'] else 'fail'}; samples {row['cost']['samples']}"
                          f"{' + ' + str(row['cost']['teacher_samples']) + ' teacher' if row['cost'].get('teacher_samples') else ''} "
                          f"({time.time() - t0:.0f}s)", flush=True)
                with open(out / "done.txt", "a") as f:
                    f.write(key + "\n")
                done.add(key)


if __name__ == "__main__":
    main()
