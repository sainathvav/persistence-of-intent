"""E2 preparation: generate each session's transcript once, under the full system prompt.

Turn t's reply is sampled given the system prompt, all earlier turns (with their generated replies) and
user turn t. Every later condition teacher-forces these same replies, so conditions differ only in the
system prompt or in patched states. Compliance of each transcript reply is recorded too (it is itself a
first look at drift, from one sample per turn).

    uv run python scripts/build_transcripts.py --sessions 20 --turns 16 --filler 0 --out runs/tx_2b
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from hid import CODE_VERSION
from hid import sessions as S
from hid.checks import analyze, base_pass
from hid.model import decode, load, prompt, sample
from hid.requirements import CORE12, evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--sessions", type=int, default=20)
    ap.add_argument("--turns", type=int, default=16, help="K: replies to generate (probe = turn K+1)")
    ap.add_argument("--filler", type=int, default=0, help="approx. filler tokens before each task from turn 2")
    ap.add_argument("--core", action="store_true", help="draw requirements from the core 12 only")
    ap.add_argument("--reqs", default="", help="comma-separated requirement pool (overrides --core)")
    ap.add_argument("--placement", default="system", choices=["system", "user"])
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--dtype", default="float32", help="float32 (CPU default) or bfloat16 (GPU)")
    ap.add_argument("--device", default=None, help="cuda / cpu; default: cuda if available")
    ap.add_argument("--out", default="runs/tx")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "sessions.jsonl"
    sessions = S.load(path) if path.exists() else S.draw_sessions(
        a.sessions, turns=a.turns + 1, seed=a.seed, filler_tokens=a.filler,
        req_pool=a.reqs.split(",") if a.reqs else (CORE12 if a.core else None), prefix="t",
        placement=a.placement)
    json.dump({**vars(a), "code_version": CODE_VERSION}, open(out / "config.json", "w"), indent=1)
    lm = load(a.model, threads=a.threads, dtype=a.dtype, device=a.device)
    t0 = time.time()
    for si, s in enumerate(sessions):
        while len(s.replies) < a.turns:
            t = len(s.replies) + 1
            p = prompt(lm, s.messages(t))
            ids, finished = sample(lm, p.ids, 1, seed=a.seed * 10000 + si * 100 + t,
                                   temperature=a.temperature, max_new=a.max_new)[0]
            text = decode(lm, ids)
            s.replies.append(text)
            prob = s.problem(t)
            r = analyze(text, prob)
            with open(out / "turns.jsonl", "a") as f:
                f.write(json.dumps({"session": s.id, "turn": t, "ctx_tokens": len(p.ids), "finished": finished,
                                    "labels": evaluate(r, prob, s.ctx(t), s.reqs),
                                    "base_pass": base_pass(r)}) + "\n")
            S.save(sessions, path)  # resumable after every turn
            print(f"[{s.id}] turn {t}: ctx {len(p.ids)} tok ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
