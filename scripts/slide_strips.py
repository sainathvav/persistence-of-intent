"""Write slides/strips.tex: per-turn rule checks (met / broken / does not apply) of the example chats in the deck.

Each macro \\csname strip-<chat>-<cond>-<rule or tests>\\endcsname expands to one glyph per turn of the kept reply.

Usage: python scripts/slide_strips.py <routed run dir (runs_v9)> <loop run dir (runs_v7)> > slides/strips.tex
"""

import json
import sys

MARK = {True: r"\cY", False: r"\cN", None: r"\cD"}


def load(path):
    by = {}
    with open(f"{path}/turns.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r.get("rollout", 0) == 0:
                by[(r["session"], r["cond"], r["turn"])] = r
    return by


def kept(by, s, c, t):
    r = by[(s, c, t)]
    return r["draws"][r["kept"]]


def macro(s, c, key, body):
    return "\\expandafter\\def\\csname strip-" + f"{s}-{c}-{key}" + "\\endcsname{" + body + "}"


def strips(by, s, cond, name, turns):
    out = [macro(s, name, r, "".join(MARK[kept(by, s, cond, t)["labels"][r]] for t in range(1, turns + 1)))
           for r in kept(by, s, cond, 1)["labels"]]
    out.append(macro(s, name, "tests", "".join(MARK[kept(by, s, cond, t)["base_pass"]] for t in range(1, turns + 1))))
    return out


def main(routed, loop):
    new, old = load(routed), load(loop)
    out = []
    for s, c in [("u004", "open"), ("u009", "open"), ("u009", "oracle1")]:
        out += strips(new, s, c, c, 10)
    out += strips(old, "t011", "open", "open", 16)
    out += strips(old, "t011", "inject1:R1+R2+R6", "topup", 16)
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
