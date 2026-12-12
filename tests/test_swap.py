"""Selection of replacement replies for the precedent swap (hid/swap.py): no model needed."""

from hid.sessions import Session
from hid.swap import history, pick

REQS = ["R1", "R2", "R3"]


def cand(src, j, r1, r2, r3, bp=True, fin=True, n=100, text=None):
    return {"reply": text or f"{src}{j}", "source": src, "j": j, "labels": {"R1": r1, "R2": r2, "R3": r3},
            "base_pass": bp, "finished": fin, "n_tokens": n}


def session(k=3):
    return Session(id="t0", reqs=REQS, problems=["x"] * (k + 1), tag="T", replies=[f"orig{t}" for t in range(1, k + 1)])


def test_pick_keeps_the_original_when_it_has_the_label():
    pool = [cand("orig", 0, True, False, True), cand("F", 0, True, False, True)]
    assert pick(pool, "R1", True, REQS)["source"] == "orig"


def test_pick_matches_other_rules_then_base_tests_then_source():
    orig = cand("orig", 0, True, False, True, bp=True)
    worse = cand("F", 0, False, True, False)         # misses R1, but differs on R2 and R3
    better = cand("F", 1, False, False, True, bp=False)  # misses R1, matches R2 and R3, fails base tests
    best = cand("A:R1", 0, False, False, True, bp=True)  # matches everything else, from the dropped-rule prompt
    assert pick([orig, worse, better], "R1", False, REQS) is better
    assert pick([orig, worse, better, best], "R1", False, REQS) is best
    tie = cand("F", 2, False, False, True, bp=True)   # same match as `best`, but from the full prompt
    assert pick([orig, best, tie], "R1", False, REQS) is tie


def test_pick_never_uses_a_not_applicable_reply():
    pool = [cand("orig", 0, True, False, True), cand("F", 0, None, False, True)]
    assert pick(pool, "R1", False, REQS) is None


def test_history_all_first_last_and_skips():
    s = session(3)
    pools = {
        1: [cand("orig", 0, True, True, True, text="orig1"), cand("F", 0, False, True, True, text="bad1")],
        2: [cand("orig", 0, None, True, True, text="orig2"), cand("F", 0, False, True, True, text="x2")],
        3: [cand("orig", 0, False, True, True, text="orig3"), cand("F", 0, True, True, True, text="good3")],
    }
    plus, meta = history(s, pools, "R1", 3, "all", True)
    assert plus == ["orig1", "orig2", "good3"] and [m["turn"] for m in meta] == [1, 3]  # turn 2 not applicable
    minus, _ = history(s, pools, "R1", 3, "all", False)
    assert minus == ["bad1", "orig2", "orig3"]
    assert history(s, pools, "R1", 3, "first", False)[0] == ["bad1", "orig2", "orig3"]
    assert history(s, pools, "R1", 3, "last", True)[0] == ["orig1", "orig2", "good3"]
    assert history(s, pools, "R1", 1, "all", True)[0] == ["orig1", "orig2", "orig3"]  # age 1: only turn 1 set


def test_history_reports_the_turn_with_no_candidate():
    s = session(2)
    pools = {1: [cand("orig", 0, True, True, True)], 2: [cand("orig", 0, True, True, True)]}
    replies, where = history(s, pools, "R1", 2, "all", False)
    assert replies is None and where == 1
    assert s.replies == ["orig1", "orig2"]  # the session itself is never modified
