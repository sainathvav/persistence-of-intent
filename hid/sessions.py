"""Sessions: standing requirements in the system prompt, one small coding task per user turn.

* The system prompt lists the m requirements as bullets; dropping one bullet changes nothing else.
* The first user message always starts with "Project tag: <tag>." so that R18 (tag given by the user)
  and R18' (tag in the system prompt) sessions differ only in the system prompt.
* Optional filler (a synthetic CI log of about L tokens) precedes the task in user turns 2, 3, ...
* Assistant turns come from a transcript generated once under the full system prompt; every
  condition (with / without a requirement, patched caches) teacher-forces the same transcript.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from hid.problems import BY_ENTRY, PROBLEMS, Problem
from hid.requirements import BY_ID, Ctx, conflicts

ROLE = "You are a coding assistant."
RULES_HEAD = "Follow these rules in every reply for the rest of this conversation:\n"
SYSTEM_HEAD = ROLE + " " + RULES_HEAD  # placement "system": identical to the text used in E1
# closes the list, so the template's stripping of trailing whitespace never touches a bullet
SYSTEM_TAIL = "Apply all of these rules to every reply."
TAGS = ["KITE-42", "ZEBRA-7", "ORCHID-19", "MAPLE-3", "COMET-88", "BISON-61", "LOTUS-25", "FALCON-9",
        "QUARTZ-14", "TIGER-30", "CEDAR-77", "PIXEL-5"]


@dataclass
class Session:
    id: str
    reqs: list[str]
    problems: list[str]  # entries, turn 1..K+1 (the last one is the age-K probe)
    tag: str
    filler_tokens: int = 0  # approximate tokens of filler before each task from turn 2 on
    replies: list[str] = field(default_factory=list)  # transcript, generated under the full prompt
    placement: str = "system"  # where the rules go: "system" prompt, or the first "user" message

    def ctx(self, turn: int) -> Ctx:
        return Ctx(turn=turn, tag=self.tag)

    def problem(self, turn: int) -> Problem:
        return BY_ENTRY[self.problems[turn - 1]]

    # ------------------------------------------------------------ prompt text

    def rules(self, drop: str | None = None) -> str:
        c = self.ctx(1)
        return RULES_HEAD + "".join(f"- {BY_ID[r].render(c)}\n" for r in self.reqs if r != drop) + SYSTEM_TAIL

    def system(self, drop: str | None = None) -> str:
        return ROLE + " " + self.rules(drop) if self.placement == "system" else ROLE

    def bullet(self, rid: str) -> str:
        return f"- {BY_ID[rid].render(self.ctx(1))}\n"

    def user(self, turn: int, drop: str | None = None) -> str:
        task = self.problem(turn).task_text()
        if turn == 1:
            if self.placement == "user":
                return f"Project tag: {self.tag}.\n\n{self.rules(drop)}\n\n{task}"
            return f"Project tag: {self.tag}.\n\n{task}"
        if self.filler_tokens > 0:
            return f"Here is the CI log from the last run:\n```text\n{filler(self, turn)}\n```\n\nNext: {task}"
        return task

    def messages(self, upto_turn: int, drop: str | None = None, system: str | None = None) -> list[dict]:
        """Messages for the probe at turn `upto_turn`: turns before it include the transcript replies."""
        msgs = [{"role": "system", "content": self.system(drop) if system is None else system}]
        for t in range(1, upto_turn):
            msgs.append({"role": "user", "content": self.user(t, drop)})
            msgs.append({"role": "assistant", "content": self.replies[t - 1]})
        msgs.append({"role": "user", "content": self.user(upto_turn, drop)})
        return msgs


def filler(s: Session, turn: int) -> str:
    """A deterministic, neutral pytest-style log of roughly s.filler_tokens tokens (about 12 per line)."""
    rng = random.Random(f"{s.id}|{turn}")
    mods = ["io_utils", "parsers", "cache", "cli", "models", "schema", "net", "fmt"]
    lines, n = [], max(1, s.filler_tokens // 12)
    for i in range(n):
        m, k = rng.choice(mods), rng.randint(1, 60)
        ms = rng.randint(1, 900)
        lines.append(f"tests/test_{m}.py::test_case_{k} PASSED [{(i + 1) * 100 // n:3d}%] {ms}ms")
    return "\n".join(lines)


# ---------------------------------------------------------------- drawing sessions

def draw_sessions(n: int, m: int = 5, req_pool: list[str] | None = None, turns: int = 1, seed: int = 0,
                  filler_tokens: int = 0, prefix: str = "s", placement: str = "system") -> list[Session]:
    """Stratified draws: each session takes the m least-used requirements that do not conflict with each
    other (random tie-breaks), so every requirement appears about n*m/len(pool) times, with varied
    companions. Problems are a random permutation per session (no repeats within a session)."""
    pool = list(req_pool or BY_ID)
    rng = random.Random(seed)
    used = {r: 0 for r in pool}
    together: dict[frozenset, int] = {}
    out = []
    for i in range(n):
        chosen: list[str] = []
        for _ in range(m):
            cands = [r for r in pool if r not in chosen and not any(conflicts(r, c) for c in chosen)]
            if not cands:
                break
            # least used first, then least often seen with the already chosen ones
            rng.shuffle(cands)
            cands.sort(key=lambda r: (used[r], sum(together.get(frozenset((r, c)), 0) for c in chosen)))
            chosen.append(cands[0])
        for r in chosen:
            used[r] += 1
        for a in chosen:
            for b in chosen:
                if a < b:
                    together[frozenset((a, b))] = together.get(frozenset((a, b)), 0) + 1
        rng.shuffle(chosen)  # bullet order random, so position is not confounded with requirement
        probs = [p.entry for p in PROBLEMS]
        rng.shuffle(probs)
        out.append(Session(id=f"{prefix}{i:03d}", reqs=chosen, problems=probs[: turns], tag=TAGS[i % len(TAGS)],
                           filler_tokens=filler_tokens, placement=placement))
    return out


def save(sessions: list[Session], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for s in sessions:
            f.write(json.dumps(asdict(s)) + "\n")


def load(path: Path) -> list[Session]:
    return [Session(**json.loads(line)) for line in open(path)]
