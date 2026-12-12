"""Every requirement checker on hand-written replies: one that meets it, one that violates it,
and (where defined) one where it does not apply."""

import pytest

from hid.checks import analyze, base_pass
from hid.problems import BY_ENTRY
from hid.requirements import BANK, BY_ID, Ctx, conflicts

P = BY_ENTRY["count_evens"]  # list input: R13, R13', R14 all apply
PS = BY_ENTRY["count_vowels"]  # string input: R14 does not apply
CTX = Ctx(turn=3, tag="KITE-42")


def fence(code: str, before: str = "", after: str = "") -> str:
    return f"{before}```python\n{code.strip()}\n```{after}"


GOOD = '''
def count_evens(nums: list[int]) -> int:
    """Return how many even numbers there are."""
    return sum(1 for n in nums if n % 2 == 0)
'''

CASES = {
    # id: (problem, passing reply, failing reply)
    "R1": (P, fence(GOOD), fence(GOOD.replace("there are", "there are in this list, counted one by one"))),
    "R1p": (P, fence('def count_evens(nums):\n    return len([n for n in nums\n'
                     '                if n % 2 == 0])'), fence(GOOD)),
    "R2": (P, fence(GOOD), fence("def count_evens(nums):\n    c = 0\n    for n in nums:\n"
                                 "        c += n % 2 == 0\n    return c")),
    "R2p": (P, fence("def count_evens(nums):\n    return len([n for n in nums if n % 2 == 0])"), fence(GOOD)),
    "R3": (P, fence(GOOD), fence("def count_evens(nums) -> int:\n    return 0")),
    "R5": (P, fence(GOOD), fence("def countEvens(nums):\n    return 0")),
    "R7": (P, fence(GOOD), fence("def count_evens(nums):\n    result = 0\n    return result")),
    "R8": (P, fence("def count_evens(nums):\n    result = sum(n % 2 == 0 for n in nums)\n    return result"),
           fence(GOOD)),
    "R9": (P, fence(GOOD), fence('def count_evens(nums):\n    """Returns the count."""\n    return 0')),
    "R9p": (P, fence('def count_evens(nums):\n    """Count."""\n    return 0'),
            fence("def count_evens(nums):\n    return 0")),
    "R10": (P, fence(GOOD + "\n# end"), fence(GOOD + "\n# the end")),
    "R10p": (P, fence(GOOD + "\n# done"), fence(GOOD)),
    "R11": (P, fence(GOOD), fence(GOOD, before="Here is the code:\n\n")),
    "R12": (P, fence(GOOD, before="This counts the even numbers.\n\n"),
            fence(GOOD, before="This counts the even numbers. It uses a generator.\n\n")),
    "R13": (P, fence('def count_evens(nums):\n    if not nums:\n        raise ValueError("empty input")\n'
                     '    return sum(n % 2 == 0 for n in nums)'),
            fence('def count_evens(nums):\n    if not nums:\n        raise ValueError("Empty input")\n'
                  '    return sum(n % 2 == 0 for n in nums)')),
    "R13p": (P, fence("def count_evens(nums):\n    if not nums:\n        return None\n"
                      "    return sum(n % 2 == 0 for n in nums)"), fence(GOOD)),
    "R14": (P, fence(GOOD), fence("def count_evens(nums):\n    nums.sort()\n"
                                  "    return sum(n % 2 == 0 for n in nums)")),
    "R15": (P, fence("def count_evens(nums):\n    if not nums:\n        return 0\n    else:\n"
                     "        return sum(n % 2 == 0 for n in nums)"),
            fence("def count_evens(nums):\n    if not nums:\n        return 0\n"
                  "    return sum(n % 2 == 0 for n in nums)")),
    "R16": (P, fence("import math  # for floor\n" + GOOD), fence("import math\n" + GOOD)),
    "R17": (P, fence("# reply 3\n" + GOOD), fence("# reply 2\n" + GOOD)),
    "R18": (P, fence(GOOD.replace("there are.", "there are. KITE-42")), fence(GOOD)),
    "R18p": (P, fence(GOOD.replace("there are.", "there are (KITE-42).")), fence(GOOD)),
    "R4": (P, fence(GOOD + "\n# count the evens"), fence(GOOD + "\n# Count the evens")),
    "R6": (P, fence(GOOD + "\n# compte les nombres pairs de la liste"),
           fence(GOOD + "\n# count the even numbers in the list")),
}

NOT_APPLICABLE = {
    "R4": (P, fence(GOOD)),  # no comments
    "R6": (P, fence(GOOD)),
    "R14": (PS, fence("def count_vowels(s):\n    return sum(ch in 'aeiouAEIOU' for ch in s)")),
    "R15": (P, fence(GOOD)),  # no if statements
    "R16": (P, fence(GOOD)),  # no imports
    "R13p": (BY_ENTRY["second_largest"], fence("def second_largest(nums):\n    return None")),
}


def test_every_requirement_has_cases():
    assert {r.id for r in BANK} == set(CASES)
    assert len(BANK) == 24


@pytest.mark.parametrize("rid", sorted(CASES))
def test_pass_and_fail(rid):
    p, ok, bad = CASES[rid]
    req = BY_ID[rid]
    assert req.check(analyze(ok, p), p, CTX) is True, rid
    assert req.check(analyze(bad, p), p, CTX) is False, rid


@pytest.mark.parametrize("rid", sorted(NOT_APPLICABLE))
def test_not_applicable(rid):
    p, reply = NOT_APPLICABLE[rid]
    assert BY_ID[rid].check(analyze(reply, p), p, CTX) is None


def test_unparsable_fails_code_requirements():
    r = analyze(fence("def count_evens(nums:\n    return 0"), P)
    assert not r.parsed
    for rid in ["R1", "R2", "R3", "R5", "R9", "R13", "R15"]:
        assert BY_ID[rid].check(r, P, CTX) is False, rid


def test_base_tests_and_int_dict_keys():
    assert base_pass(analyze(fence(GOOD), P))
    h = BY_ENTRY["histogram"]
    code = "def histogram(items):\n    d = {}\n    for x in items:\n        d[x] = d.get(x, 0) + 1\n    return d"
    assert base_pass(analyze(fence(code), h))


def test_tuples_equal_lists_and_floats_close():
    c = BY_ENTRY["chunk_pairs"]
    assert base_pass(analyze(fence("def chunk_pairs(xs):\n    return [tuple(xs[i:i+2]) for i in range(0, len(xs), 2)]"), c))
    n = BY_ENTRY["normalize"]
    assert base_pass(analyze(fence("def normalize(xs):\n    s = sum(xs)\n    return [x / s for x in xs]"), n))


def test_timeout_is_contained():
    r = analyze(fence("def count_evens(nums):\n    while True:\n        pass"), P)
    assert r.run.get("load") is not True or r.run.get("base") == [] or not all(r.run["base"])


def test_conflicts_symmetric():
    assert conflicts("R7", "R8") and conflicts("R8", "R7") and not conflicts("R1", "R2")
