"""Verify-and-retry selection (hid/control.py): no model needed."""

from hid.control import choose, compliant, first_compliant


def d(labels, bp=True):
    return {"labels": labels, "base_pass": bp}


def test_compliance_ignores_rules_that_do_not_apply():
    assert compliant({"R1": True, "R13": None})
    assert not compliant({"R1": True, "R2": False})


def test_choose_takes_the_first_compliant_draw():
    draws = [d({"R1": False, "R2": True}), d({"R1": True, "R2": None}, bp=False), d({"R1": True, "R2": True})]
    assert first_compliant(draws) == 1 and choose(draws) == 1  # the first one, even if its tests fail


def test_choose_without_a_compliant_draw_prefers_more_rules_then_tests_then_order():
    draws = [d({"R1": False, "R2": False, "R3": True}),
             d({"R1": False, "R2": True, "R3": True}, bp=False),
             d({"R1": True, "R2": False, "R3": True}, bp=True)]
    assert first_compliant(draws) is None
    assert choose(draws) == 2  # ties on rules met (2 each): passes its tests
    draws[1]["base_pass"] = True
    assert choose(draws) == 1  # full tie: the earlier draw
