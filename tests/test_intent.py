"""hid.intent: contexts rebuilt from run rows, groups of same-task contexts, paired accuracy."""

import json

from hid import intent as I
from hid import sessions as S


def _draw(reply, labels, source=None):
    d = {"reply": reply, "labels": labels, "n_tokens": 5, "finished": True, "base_pass": True, "compliant": False}
    if source:
        d["source"] = source
    return d


def _row(chat, cond, t, draws, kept=0, ctx=100):
    return {"session": chat, "cond": cond, "rollout": 0, "turn": t, "ctx_tokens": ctx, "kept": kept, "draws": draws}


def _write(tmp_path, folder, rows):
    d = tmp_path / folder
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "turns.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _runs(tmp_path):
    P, F = {"R1": True, "R2": False}, {"R1": False, "R2": False}
    rows = [
        # turn 1: open keeps a violating reply, loop keeps a compliant one (same 4 draws: shared seeds)
        _row("t000", "open", 1, [_draw("a1", F), _draw("b1", P), _draw("c1", F), _draw("d1", F)], kept=0),
        _row("t000", "loop", 1, [_draw("a1", F), _draw("b1", P), _draw("c1", F), _draw("d1", F)], kept=1),
        _row("t000", "early", 1, [_draw("a1", F), _draw("b1", P), _draw("c1", F), _draw("d1", F)], kept=1),
        # turn 2: after the violating reply R1 fails 4/4; after the compliant one it passes 4/4
        _row("t000", "open", 2, [_draw("x", F)] * 4),
        _row("t000", "loop", 2, [_draw("y", P)] * 4),
        _row("t000", "early", 2, [_draw("y", P)] * 3 + [_draw("x", F)]),
        # restate and inject rows never enter
        _row("t000", "restate", 2, [_draw("y", P)] * 4),
        _row("t000", "inject1", 2, [_draw("y", P)] * 4),
    ]
    _write(tmp_path, I.LOOP, rows)
    rrows = [
        _row("u000", "open", 1, [_draw("p", F)] * 4),
        _row("u000", "oracle1", 1, [_draw("q", P, "repair of #0")] + [_draw("p", F)] * 4, kept=0),
        _row("u000", "open", 2, [_draw("s", F)] * 4),
        _row("u000", "oracle1", 2, [_draw("s", P)] * 4),
    ]
    _write(tmp_path, I.ROUTED, rrows)
    return tmp_path


def test_contexts_dedupe_own_and_outcomes(tmp_path):
    cs = {c.key: c for c in I.history_contexts(_runs(tmp_path))}
    t2 = [c for c in cs.values() if c.tag == "t" and c.turn == 2]
    assert len(t2) == 2  # loop and early share the history ["b1"]; restate/inject are skipped
    shared = next(c for c in t2 if c.replies == ["b1"])
    assert sorted(shared.conds) == ["early", "loop"]
    assert shared.rules["R1"]["k"] == 3.5 and shared.rules["R1"]["prev"] is True  # mean of 4/4 and 3/4
    opened = next(c for c in t2 if c.replies == ["a1"])
    assert opened.rules["R1"] == {"prev": False, "n": 4, "track": 0.0, "k": 0.0}
    turn1 = [c for c in cs.values() if c.kind == "turn1"]
    assert {c.chat_id for c in turn1} == {"tt000", "uu000"}
    u2 = {c.replies[0]: c for c in cs.values() if c.tag == "u" and c.turn == 2}
    assert u2["p"].own and not u2["q"].own  # oracle's kept reply was a repair


def test_groups_and_pair_flags(tmp_path):
    cs = I.history_contexts(_runs(tmp_path))
    gs = {(g.chat_id, g.rule): g for g in I.groups(cs)}
    g = gs[("tt000", "R1")]
    assert len(g.good) == 1 and len(g.bad) == 1 and len(g.pairs) == 1
    p = g.pairs[0]
    assert not p.same_label and p.free and p.own and p.specific
    assert ("tt000", "R2") not in gs  # R2 never passes: no good context
    assert ("uu000", "R1") in gs and ("uu000", "R1") not in {(x.chat_id, x.rule) for x in I.groups(cs, own_only=True)}
    assert I.pair_acc({p.good: 1.0, p.bad: 0.0}, [p]) == 1.0
    assert I.pair_acc({p.good: 0.0, p.bad: 0.0}, [p]) == 0.5
    assert I.pair_acc({}, [p]) is None


def test_messages_rebuild_the_loop_prompt():
    s = S.Session(id="t000", reqs=["R1", "R2"], problems=["median", "compress", "longest_run"], tag="KITE-42",
                  placement="user")
    c = I.Context("k", "hist", "t", "t000", 2, ["REPLY ONE"])
    m = I.messages(c, s)
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user"] and m[2]["content"] == "REPLY ONE"
    d = I.Context("k2", "drop", "t", "t000", 2, ["REPLY ONE"], drop="R1")
    assert I.messages(d, s)[1]["content"] != m[1]["content"]
    assert I.messages(d, s)[1]["content"].replace(s.bullet("R1"), "") == I.messages(d, s)[1]["content"]
