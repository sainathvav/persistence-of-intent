"""Precedent swap: choosing the replies that replace a transcript's earlier replies (scripts/precedent_swap.py).

A pool for turn t is a list of candidate replies to that turn, each a dict with "reply", "source" ("orig" for
the transcript's own reply, always first), "j", "labels" (rule id -> True / False / None), "base_pass",
"finished" and "n_tokens".
"""

from __future__ import annotations

from hid.sessions import Session


def pick(pool: list[dict], r: str, want: bool, reqs: list[str]) -> dict | None:
    """A reply whose label on rule r is `want`: the transcript's own if it has it, else the candidate that best
    matches the transcript reply on the other rules, then on the base tests, being finished, coming from the
    full prompt (not "A:r"), and length. None if no candidate has the label."""
    orig = pool[0]
    if orig["labels"][r] is want:
        return orig
    ok = [c for c in pool[1:] if c["labels"][r] is want]
    if not ok:
        return None

    def key(c):
        match = sum(c["labels"][q] == orig["labels"][q] for q in reqs if q != r)
        return (match, c["base_pass"] == orig["base_pass"], c["finished"], not c["source"].startswith("A"),
                -abs(c["n_tokens"] - orig["n_tokens"]))
    return max(ok, key=key)


def history(s: Session, pools: dict, r: str, k: int, mode: str, want: bool):
    """The transcript's replies with rule r's precedent set to `want` at the turns of `mode` ("all": 1..k,
    "first": 1, "last": k), skipping turns where r does not apply to the transcript reply (label None).
    Returns (replies, per-turn records), or (None, the first turn with no candidate) if impossible."""
    turns = {"all": range(1, k + 1), "first": [1], "last": [k]}[mode]
    replies, meta = list(s.replies), []
    for t in turns:
        pool = pools[t]
        if pool[0]["labels"][r] is None:
            continue
        c = pick(pool, r, want, s.reqs)
        if c is None:
            return None, t
        replies[t - 1] = c["reply"]
        meta.append({"turn": t, "source": c["source"], "j": c["j"], "label": c["labels"][r],
                     "orig_label": pool[0]["labels"][r],
                     "other_match": sum(c["labels"][q] == pool[0]["labels"][q] for q in s.reqs if q != r),
                     "n_other": len(s.reqs) - 1, "base_pass_match": c["base_pass"] == pool[0]["base_pass"]})
    return replies, meta
