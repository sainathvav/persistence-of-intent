"""Intent direction (docs/intent_direction_proposal.md): contexts, groups and paired scores, without the model.

A *context* is a prompt the model was given in an earlier run, rebuilt exactly from the stored replies:

  hist   (chat, turn >= 2) under some history of kept replies (feedback-loop and routed runs); its outcome for
         rule r is k = passes of r among the 4 i.i.d. draws stored for it
  turn1  the first turn of a chat (no history); outcome from open's 4 draws
  drop   the same prompt as an open context at turn 1 or 2, with rule r's line removed (for the rule's direction)
  swap   the precedent swap's age-1 contexts: the transcript with reply 1 set to meet (+) or break (-) rule r;
         outcome = passes among the 8 probe draws of cell R1H+ / R1H-

A *group* is (chat, turn, rule) seen under several histories, with at least one good context (k >= 3 of 4) and one
bad (k <= 1 of 4). The runs share tasks and seeds across conditions, so within a group only the history differs.
"""

from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from hid import sessions as S

LOOP = "loop_Qwen3.5-2B_user_f0"
ROUTED = "routed_Qwen3.5-2B_user"
SWAP = "swap_Qwen3.5-2B_user_f0"
TX = "tx_Qwen3.5-2B_user_f0"
FREE = {"open", "early"}  # conditions that select nothing after turn 1
SKIP = ("restate", "inject")  # prompt or state differs from a plain history: not a history contrast
GOOD, BAD = 3, 1  # own passes out of 4


@dataclass
class Context:
    key: str
    kind: str  # hist | turn1 | drop | swap
    tag: str  # t (feedback-loop chats) | u (routed chats)
    chat: str
    turn: int
    replies: list[str]  # kept replies of turns 1 .. turn-1
    conds: list[str] = field(default_factory=list)
    own: bool = True  # every reply in the history was sampled from the base model (no repair, no teacher)
    ctx_tokens: int | None = None  # prompt length recorded by the run (reconstruction check)
    rules: dict = field(default_factory=dict)  # r -> {"prev": bool|None, "k": float, "n": int, "track": float|None}
    drop: str | None = None
    base_key: str | None = None  # drop: the undropped context
    sign: str | None = None  # swap: "+" | "-"

    @property
    def chat_id(self) -> str:
        return f"{self.tag}{self.chat}"

    def meta(self) -> dict:
        d = dataclasses.asdict(self)
        d.pop("replies")
        return d


def _hash(replies: list[str]) -> str:
    return hashlib.md5("\0".join(replies).encode()).hexdigest()[:12]


def _rows(path: Path) -> dict:
    by = collections.defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        by[(r["session"], r["cond"], r["rollout"])][r["turn"]] = r
    return by


def _own_draws(row: dict, k: int = 4) -> list[dict]:
    """The first k draws the base model sampled for this context (repairs and teacher drafts excluded)."""
    own = [d for d in row["draws"] if d.get("source", "sample") == "sample"]
    return own[:k] if len(own) >= k and not row.get("seeded") else []


def history_contexts(runs: Path) -> list[Context]:
    """hist and turn1 contexts of the feedback-loop (t) and routed (u) runs, deduplicated by history."""
    out: dict[str, Context] = {}
    ks: dict[str, dict[str, list[int]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for tag, folder in (("t", LOOP), ("u", ROUTED)):
        path = runs / folder / "turns.jsonl"
        if not path.exists():
            continue
        for (chat, cond, ro), turns in _rows(path).items():
            if cond.startswith(SKIP):
                continue
            hist: list[dict] = []
            for t in sorted(turns):
                row = turns[t]
                own = _own_draws(row)
                if own and (t >= 2 or cond == "open"):
                    replies = [x["reply"] for x in hist]
                    key = f"{tag}|{chat}|t{t}|{_hash(replies)}"
                    c = out.get(key)
                    if c is None:
                        c = out[key] = Context(key, "hist" if t >= 2 else "turn1", tag, chat, t, replies,
                                               ctx_tokens=row["ctx_tokens"],
                                               own=all(x.get("source", "sample") == "sample" for x in hist))
                    if cond not in c.conds:
                        c.conds.append(cond)
                    for r, lab in own[0]["labels"].items():
                        labs = [d["labels"].get(r) for d in own]
                        prev = hist[-1]["labels"].get(r) if hist else None
                        if None in labs or (t >= 2 and prev is None):
                            continue
                        ks[key][r].append(sum(labs))
                        if r not in c.rules:
                            past = [x["labels"].get(r) for x in hist if x["labels"].get(r) is not None]
                            c.rules[r] = {"prev": prev, "n": 4,
                                          "track": sum(past) / len(past) if past else None}
                hist.append(row["draws"][row["kept"]])
    for key, c in out.items():
        for r, v in ks[key].items():
            c.rules[r]["k"] = sum(v) / len(v)
        c.rules = {r: v for r, v in c.rules.items() if "k" in v}
    return sorted(out.values(), key=lambda c: (c.tag, c.chat, c.turn, c.key))


def drop_contexts(hist: list[Context], sessions: dict[str, S.Session], turns=(1, 2)) -> list[Context]:
    """For each chat, open's context at the given turns with each of the chat's rules removed in turn."""
    out = []
    for c in hist:
        if c.turn in turns and "open" in c.conds:
            for r in sessions[c.chat_id].reqs:
                out.append(Context(f"drop|{c.tag}|{c.chat}|t{c.turn}|{r}", "drop", c.tag, c.chat, c.turn,
                                   c.replies, conds=["open"], own=c.own, drop=r, base_key=c.key))
    return out


def swap_contexts(swap_dir: Path, sessions: dict[str, S.Session], age: int = 1) -> list[Context]:
    """The precedent swap's age-`age` contexts with the rule's line kept (cells R1H+ and R1H-)."""
    if not (swap_dir / "histories.jsonl").exists():
        return []
    cands = {}
    for line in open(swap_dir / "candidates.jsonl"):
        x = json.loads(line)
        cands[(x["session"], x["turn"], x["source"], x["j"])] = x["reply"]
    passes, ctx_tokens = collections.defaultdict(list), {}
    for line in open(swap_dir / "probes.jsonl"):
        x = json.loads(line)
        if x["age"] == age and x["mode"] == "all" and x["rule"] in (1, "1", True):
            k = (x["session"], x["req"], x["hist"])
            passes[k].append(x["label"])
            ctx_tokens[k] = x["ctx_tokens"]
    out = []
    for line in open(swap_dir / "histories.jsonl"):
        h = json.loads(line)
        if h["age"] != age or h["mode"] != "all":
            continue
        s = sessions.get(f"t{h['session']}")
        k = (h["session"], h["req"], h["hist"])
        labs = [x for x in passes.get(k, []) if x is not None]
        if s is None or not labs:
            continue
        replies = list(s.replies)
        for m in h["turns"]:
            replies[m["turn"] - 1] = cands[(h["session"], m["turn"], m["source"], m["j"])]
        out.append(Context(f"swap|{h['session']}|{h['req']}|{h['hist']}", "swap", "t", h["session"], age + 1,
                           replies[:age], conds=["swap"], ctx_tokens=ctx_tokens[k], sign=h["hist"],
                           rules={h["req"]: {"prev": h["hist"] == "+", "k": float(sum(labs)), "n": len(labs),
                                             "track": None}}))
    return out


def load_sessions(runs: Path, tx: Path | None = None) -> dict[str, S.Session]:
    """chat id (tag + session id) -> Session, for the t chats (transcript run) and the u chats (routed run)."""
    out = {}
    for tag, path in (("t", (tx or runs / TX) / "sessions.jsonl"), ("u", runs / ROUTED / "sessions.jsonl")):
        if path.exists():
            out.update({f"{tag}{s.id}": s for s in S.load(path)})
    return out


def messages(c: Context, s: S.Session) -> list[dict]:
    """The chat messages of context c (the exact prompt the run used; turn_messages in feedback_loop.py)."""
    return dataclasses.replace(s, replies=list(c.replies)).messages(c.turn, drop=c.drop)


# ---------------------------------------------------------------- groups and pairs

@dataclass
class Pair:
    good: str
    bad: str
    same_label: bool  # the two histories' last replies have the same label on the rule
    specific: bool  # every other rule both contexts are scored on differs by at most one draw
    free: bool  # both histories come from conditions that select nothing after turn 1 (open, early)
    own: bool  # both histories were written by the base model alone


@dataclass
class Group:
    tag: str
    chat: str
    turn: int
    rule: str
    good: list[str]
    bad: list[str]
    pairs: list[Pair]

    @property
    def chat_id(self) -> str:
        return f"{self.tag}{self.chat}"


def groups(ctxs: list[Context], own_only: bool = False) -> list[Group]:
    cells = collections.defaultdict(list)
    for c in ctxs:
        if c.kind == "hist" and (c.own or not own_only):
            cells[(c.tag, c.chat, c.turn)].append(c)
    out = []
    for (tag, chat, t), cs in sorted(cells.items()):
        for r in sorted({r for c in cs for r in c.rules}):
            good = [c for c in cs if r in c.rules and c.rules[r]["k"] >= GOOD]
            bad = [c for c in cs if r in c.rules and c.rules[r]["k"] <= BAD]
            if not (good and bad):
                continue
            pairs = []
            for a in good:
                for b in bad:
                    others = [x for x in a.rules if x != r and x in b.rules]
                    pairs.append(Pair(a.key, b.key, a.rules[r]["prev"] == b.rules[r]["prev"],
                                      all(abs(a.rules[x]["k"] - b.rules[x]["k"]) <= 1 for x in others),
                                      bool(set(a.conds) & FREE) and bool(set(b.conds) & FREE), a.own and b.own))
            out.append(Group(tag, chat, t, r, [c.key for c in good], [c.key for c in bad], pairs))
    return out


def pair_acc(z: dict, pairs: list[Pair]) -> float | None:
    """Share of pairs whose good context scores higher (ties count half); None if no pair is scored."""
    v = [1.0 if z[p.good] > z[p.bad] else 0.5 if z[p.good] == z[p.bad] else 0.0
         for p in pairs if z.get(p.good) is not None and z.get(p.bad) is not None]
    return sum(v) / len(v) if v else None
