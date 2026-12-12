"""Step 1 of docs/intent_direction_proposal.md: the residual stream at the last prompt token of every context.

Rebuilds every context of the earlier runs from the stored replies (hid/intent.py) and prefills it once. Nothing is
sampled. For each context it keeps:
  h      the residual stream after every decoder layer at the LAST prompt token (the position whose output is the
         first reply token), (layers, d), float16 (float32 if a value overflows float16)
  first  the 10 likeliest first reply tokens and their log-probs, and the entropy of that distribution (bits)

Contexts (see hid/intent.py): hist (turn >= 2, every distinct history of the feedback-loop and routed runs except
restate / inject), turn1, drop (open's turn-1 and turn-2 prompts with each rule's line removed: the rule's own
direction), swap (the precedent swap's age-1 contexts, rule line kept).

The rebuilt prompt must have the length the run recorded (ctx_tokens); mismatches are counted and reported, and
--check-only runs that check with the tokenizer alone (no model), e.g. on a laptop before the GPU run.

Outputs (resumable; a re-run skips contexts already saved): contexts.jsonl (one row per context, with its outcome
labels and where its vectors are), resid/shard_*.pt, config.json. Analysis: scripts/intent_report.py.

    PYTHONPATH=. uv run python scripts/intent_direction.py --runs runs/runs_v11/hybrid_intent_drift_runs --check-only
    PYTHONPATH=. uv run python scripts/intent_direction.py --runs <runs dir> --out <runs dir>/intent_Qwen3.5-2B
"""

from __future__ import annotations

import argparse
import json
import math
import time
import types
from pathlib import Path

import torch

from hid import CODE_VERSION
from hid import intent as I
from hid import model as M

KINDS = ("hist", "turn1", "drop", "swap")


def decoder_layers(model) -> torch.nn.ModuleList:
    cfg = getattr(model.config, "text_config", model.config)
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and name.endswith("layers") and len(mod) == cfg.num_hidden_layers:
            return mod
    raise RuntimeError("decoder layers not found")


class LastToken:
    """Forward hooks that keep each decoder layer's output at the last position of the latest forward call (with a
    chunked prefill, the last chunk's last position: the last prompt token)."""

    def __init__(self, model):
        self.h: list[torch.Tensor | None] = []
        self.hooks = []
        for i, layer in enumerate(decoder_layers(model)):
            self.h.append(None)
            self.hooks.append(layer.register_forward_hook(self._hook(i)))

    def _hook(self, i):
        def f(mod, args, out):
            x = out[0] if isinstance(out, tuple) else out
            self.h[i] = x[0, -1].detach().float().cpu()
        return f

    def stack(self) -> torch.Tensor:
        return torch.stack(self.h)

    def remove(self) -> None:
        for h in self.hooks:
            h.remove()


def all_contexts(runs: Path, tx: Path | None, kinds) -> tuple[list[I.Context], dict]:
    sessions = I.load_sessions(runs, tx)
    hist = I.history_contexts(runs)
    out = [c for c in hist if c.kind in kinds]
    if "drop" in kinds:
        out += I.drop_contexts(hist, sessions)
    if "swap" in kinds:
        out += I.swap_contexts(runs / I.SWAP, sessions)
    return out, sessions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="folder holding the loop, routed, swap and tx run folders")
    ap.add_argument("--tx", default=None, help="transcript run with the t chats' sessions.jsonl (default <runs>/tx_...)")
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--limit", type=int, default=0, help="only the first N contexts of each kind (smoke tests)")
    ap.add_argument("--check-only", action="store_true", help="tokenizer only: check every rebuilt prompt's length")
    ap.add_argument("--shard", type=int, default=32, help="contexts per saved shard")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="runs/intent")
    a = ap.parse_args()
    runs = Path(a.runs)
    kinds = tuple(a.kinds.split(","))
    ctxs, sessions = all_contexts(runs, Path(a.tx) if a.tx else None, kinds)
    if a.limit:
        ctxs = [c for k in kinds for c in [x for x in ctxs if x.kind == k][: a.limit]]
    by_kind = {k: sum(c.kind == k for c in ctxs) for k in kinds}
    print(f"{len(ctxs)} contexts: {by_kind}", flush=True)

    if a.check_only:
        import transformers
        lm = types.SimpleNamespace(tok=transformers.AutoTokenizer.from_pretrained(a.model))
        bad, total = [], 0
        for c in ctxs:
            n = len(M.prompt(lm, I.messages(c, sessions[c.chat_id])).ids)
            total += n
            if c.ctx_tokens is not None and n != c.ctx_tokens:
                bad.append((c.key, n, c.ctx_tokens))
        checked = sum(c.ctx_tokens is not None for c in ctxs)
        print(f"rebuilt prompts: {total} tokens; length matches the run's record for {checked - len(bad)}/{checked}")
        for b in bad[:20]:
            print("  MISMATCH", b)
        return

    out = Path(a.out)
    (out / "resid").mkdir(parents=True, exist_ok=True)
    cfg = {**vars(a), "code_version": CODE_VERSION, "n_contexts": len(ctxs), "by_kind": by_kind}
    if not (out / "config.json").exists():
        json.dump(cfg, open(out / "config.json", "w"), indent=1)
    with open(out / "configs.jsonl", "a") as f:
        f.write(json.dumps(cfg) + "\n")
    done = set()
    if (out / "contexts.jsonl").exists():
        done = {json.loads(line)["key"] for line in open(out / "contexts.jsonl")}
    todo = [c for c in ctxs if c.key not in done]
    shard_no = len(list((out / "resid").glob("shard_*.pt")))
    print(f"{len(done)} saved, {len(todo)} to do", flush=True)
    if not todo:
        return

    lm = M.load(a.model, threads=a.threads, dtype=a.dtype, device=a.device)
    grab = LastToken(lm.model)
    buf_h, buf_meta, t0, mism = [], [], time.time(), 0

    def flush():
        nonlocal shard_no, buf_h, buf_meta
        if not buf_h:
            return
        name = f"shard_{shard_no:05d}.pt"
        torch.save(buf_h, out / "resid" / name)
        with open(out / "contexts.jsonl", "a") as f:
            for i, m in enumerate(buf_meta):
                f.write(json.dumps({**m, "shard": name, "index": i}) + "\n")
        shard_no += 1
        buf_h, buf_meta = [], []

    try:
        for n, c in enumerate(todo):
            ids = M.prompt(lm, I.messages(c, sessions[c.chat_id])).ids
            if c.ctx_tokens is not None and len(ids) != c.ctx_tokens:
                mism += 1
            _, lp0 = M.prefill(lm, ids)
            h = grab.stack()
            h16 = h.half()
            buf_h.append(h16 if torch.isfinite(h16).all() else h)
            top = lp0.topk(10)
            p = lp0.exp()
            buf_meta.append({**c.meta(), "n_tokens": len(ids), "len_ok": c.ctx_tokens in (None, len(ids)),
                             "first": {"ids": top.indices.tolist(), "lp": [round(x, 4) for x in top.values.tolist()],
                                       "tokens": [lm.tok.decode([i]) for i in top.indices.tolist()],
                                       "entropy_bits": round(float(-(p * lp0).sum()) / math.log(2), 4)}})
            if len(buf_h) >= a.shard:
                flush()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if n % 25 == 0 or n == len(todo) - 1:
                el = time.time() - t0
                print(f"[{n + 1}/{len(todo)}] {c.key} {len(ids)} tok  ({el:.0f}s, ~{el / (n + 1) * (len(todo) - n - 1):.0f}s left;"
                      f" length mismatches {mism})", flush=True)
    finally:
        flush()
        grab.remove()
    print(f"done: {len(todo)} contexts in {time.time() - t0:.0f}s; length mismatches {mism}", flush=True)


if __name__ == "__main__":
    main()
