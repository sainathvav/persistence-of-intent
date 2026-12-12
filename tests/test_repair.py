"""Deterministic repairs (hid/repair.py) on hand-written replies: each repair makes its rule pass, keeps the prose,
the fences and the base tests, leaves the program unchanged except where the rule demands, and refuses what it
cannot do soundly."""

import ast

import pytest

from hid.checks import analyze, base_pass, extract
from hid.problems import BY_ENTRY
from hid.repair import REPAIRS, repair, repair_all
from hid.requirements import BY_ID, Ctx

P = BY_ENTRY["count_evens"]  # list input
PS = BY_ENTRY["count_vowels"]  # string input
CTX = Ctx(turn=3, tag="KITE-42")
BEFORE, AFTER = "Here is the code.\n\n", "\n\nHope this helps."


def fence(code: str) -> str:
    return f"{BEFORE}```python\n{code.strip()}\n```{AFTER}"


def code(text: str) -> str:
    return extract(text)[0]


def check(rid, text, p=P, execute=False):
    return BY_ID[rid].check(analyze(text, p, execute=execute), p, CTX)


PLAIN = '''
def count_evens(nums):
    total = 0
    for n in nums:
        if n % 2 == 0:
            total += 1
    return total
'''

DOC = '''
def count_evens(nums):
    """Count the even numbers."""
    return sum(1 for n in nums if n % 2 == 0)
'''

LONG = '''
def count_evens(nums):
    """Count how many of the integers in the given list are even numbers, one by one."""
    # walk over the list and count every number that is divisible by two
    evens = [n for n in nums if n % 2 == 0 and isinstance(n, int) and n is not None]
    return len(evens)  # the number of even integers we found
'''

UPPER = '''
def count_evens(nums):
    # Count The Even Numbers
    return sum(1 for n in nums if n % 2 == 0)  # One Pass
'''

CASES = {  # rule: a reply that violates it
    "R1": fence(LONG), "R3": fence(PLAIN), "R9": fence(DOC), "R9p": fence(PLAIN), "R10": fence(PLAIN),
    "R13": fence(PLAIN), "R13p": fence(PLAIN), "R15": fence(PLAIN), "R17": fence(PLAIN), "R18": fence(DOC),
    "R1p": fence(LONG), "R4": fence(UPPER), "R10p": fence(PLAIN), "R18p": fence(DOC),
}
RUN = {"R13", "R13p"}  # checkers that run the code


def test_every_repair_has_a_case():
    assert set(CASES) == set(REPAIRS)


@pytest.mark.parametrize("rid", sorted(CASES))
def test_repair_fixes_the_rule_and_keeps_the_rest(rid):
    text = CASES[rid]
    assert check(rid, text, execute=rid in RUN) is False
    new = repair(rid, text, P, CTX)
    assert new is not None and new != text
    assert check(rid, new, execute=rid in RUN) is True
    assert new.startswith(BEFORE + "```python\n") and new.endswith("```" + AFTER)  # prose and fences kept
    assert new.count("```") == 2
    assert base_pass(analyze(new, P))
    assert repair(rid, new, P, CTX) == new  # idempotent


@pytest.mark.parametrize("rid", ["R2", "R6", "R2p", "R12", "nonexistent"])
def test_no_repair(rid):
    assert repair(rid, fence(PLAIN), P, CTX) is None


@pytest.mark.parametrize("rid", ["R1", "R3", "R9", "R9p", "R13", "R13p", "R15", "R18"])
def test_unparsable_code_is_not_repaired(rid):
    assert repair(rid, fence("def count_evens(nums:\n    return 0"), P, CTX) is None


# ---------------------------------------------------------------- comment rules

def test_r10_appends_or_normalizes_end_and_works_without_parsing():
    assert code(repair("R10", fence(PLAIN), P, CTX)).rstrip().endswith("return total\n# end")
    assert code(repair("R10", fence(PLAIN.strip() + "\n# End."), P, CTX)).rstrip().endswith("return total\n# end")
    broken = fence("def count_evens(nums:\n    return 0")
    assert check("R10", repair("R10", broken, P, CTX)) is True


def test_r10_unclosed_fence_and_no_fence():
    t = "```python\ndef count_evens(nums):\n    return 0\n"
    assert repair("R10", t, P, CTX) == t + "# end\n"
    assert repair("R10", "def count_evens(nums):\n    return 0", P, CTX).endswith("return 0\n# end")


def test_r17_inserts_or_fixes_the_counter():
    assert code(repair("R17", fence(PLAIN), P, CTX)).startswith("# reply 3\ndef count_evens")
    assert code(repair("R17", fence("# reply 2\n" + PLAIN), P, CTX)).startswith("# reply 3\n\ndef count_evens")


# ---------------------------------------------------------------- docstring rules

def test_r9_rewrites_return_verbs_in_place():
    for word in ["Returns", "return", "Retourne"]:
        new = repair("R9", fence(DOC.replace("Count", word)), P, CTX)
        assert '"""Return the even numbers."""' in new


def test_r9_prepends_a_summary_and_inserts_missing_docstrings():
    new = code(repair("R9", fence(DOC), P, CTX))
    assert '"""Return how many even integers a list contains.\n\n    Count the even numbers."""' in new
    nested = "def count_evens(nums):\n    def is_even(n):\n        return n % 2 == 0\n" \
             "    return sum(map(is_even, nums))"
    new = code(repair("R9", fence(nested), P, CTX))
    assert '"""Return how many even integers a list contains."""' in new
    assert '        """Return the result of is_even."""' in new


def test_r9p_docstrings_fit_in_60_characters():
    p = BY_ENTRY["max_subarray_sum"]
    new = repair("R9p", fence("def max_subarray_sum(nums):\n    return max(nums)"), p, CTX)
    assert all(len(ln) <= 60 for ln in code(new).splitlines())
    assert "Return the largest sum of a non-empty contiguous" in new
    assert check("R9p", new, p) is True and check("R1", new, p) is True


def test_one_line_def_is_refused():
    assert repair("R9p", fence("def count_evens(nums): return 0"), P, CTX) is None


def test_r18_appends_the_tag_as_its_own_paragraph():
    new = code(repair("R18", fence(DOC), P, CTX))
    assert '"""Count the even numbers.\n\n    Project tag: KITE-42.\n    """' in new
    multi = 'def count_evens(nums):\n    """\n    Count the even numbers.\n    """\n    return 0'
    new = code(repair("R18", fence(multi), P, CTX))
    assert '"""\n    Count the even numbers.\n\n    Project tag: KITE-42.\n    """' in new
    new = repair("R18", fence(PLAIN), P, CTX)  # no docstring: one is inserted, with the tag
    assert check("R18", new) is True and check("R9p", new) is True


# ---------------------------------------------------------------- R15

def test_r15_adds_else_pass_to_every_if_innermost_first():
    src = ("def count_evens(nums):\n    c = 0\n    for n in nums:\n        if n % 2 == 0:\n"
           "            if n > 0:\n                c += 1\n        elif n < -5: c += 1\n    return c")
    new = code(repair("R15", fence(src), P, CTX))
    assert ("            if n > 0:\n                c += 1\n            else:\n                pass\n"
            "        elif n < -5: c += 1\n        else:\n            pass\n") in new
    assert ast.dump(ast.parse(new).body[0].body[1].body[0].orelse[0].orelse[0]) == ast.dump(ast.Pass())


# ---------------------------------------------------------------- R13 / R13'

def test_guard_goes_after_the_docstring_and_respects_r15():
    new = code(repair("R13", fence(DOC), P, CTX))
    assert '"""Count the even numbers."""\n    if not nums:\n        raise ValueError("empty input")\n    return' in new
    new = repair("R13", fence(DOC), P, CTX, session_rules=["R15"])
    assert check("R15", new) is True and check("R13", new, execute=True) is True


def test_guard_on_string_input():
    s = "def count_vowels(s):\n    return sum(ch in 'aeiouAEIOU' for ch in s)"
    new = repair("R13p", fence(s), PS, CTX)
    assert check("R13p", new, PS, execute=True) is True and base_pass(analyze(new, PS))


def test_guard_refused_for_recursion_and_module_level_calls():
    p = BY_ENTRY["flatten"]
    rec = ("def flatten(nested):\n    out = []\n    for x in nested:\n"
           "        out += flatten(x) if isinstance(x, list) else [x]\n    return out")
    assert repair("R13", fence(rec), p, CTX) is None  # the guard would fire on flatten([[1], [], [2]])
    assert repair("R13", fence(PLAIN + "\nprint(count_evens([]))"), P, CTX) is None
    main = PLAIN + '\nif __name__ == "__main__":\n    print(count_evens([]))'
    assert repair("R13", fence(main), P, CTX) is not None


# ---------------------------------------------------------------- R3

def test_r3_types_from_the_task_and_any_elsewhere():
    src = "def count_evens(nums, start=0):\n    def ok(n):\n        return n % 2 == 0\n" \
          "    return sum(map(ok, nums[start:]))"
    new = code(repair("R3", fence(src), P, CTX))
    assert new.startswith("from typing import Any\ndef count_evens(nums: list, start: int = 0) -> int:")
    assert "    def ok(n: Any) -> Any:" in new
    p = BY_ENTRY["second_largest"]
    new = code(repair("R3", fence("def second_largest(nums):\n    return None"), p, CTX))
    assert "def second_largest(nums: list) -> int | None:" in new
    new = code(repair("R3", fence(PLAIN), P, CTX, session_rules=["R13p"]))
    assert "def count_evens(nums: list) -> int | None:" in new


def test_r3_keeps_r17_and_r1():
    src = "# reply 3\ndef count_evens(nums, a_long_parameter, another_one):\n    return 0"
    assert check("R1", fence(src)) is True
    new = repair("R3", fence(src), P, CTX, session_rules=["R1", "R17"])
    assert check("R3", new) is True and check("R17", new) is True and check("R1", new) is True


# ---------------------------------------------------------------- R1

def test_r1_rewraps_docstrings_comments_and_code_without_changing_the_program():
    new = repair("R1", fence(LONG), P, CTX)
    c = code(new)
    assert all(len(ln) <= 60 for ln in c.splitlines())
    assert "    # the number of even integers we found\n    return len(evens)" in c
    norm = lambda t: [ast.dump(x) for x in ast.parse(t).body[0].body[1:]]  # noqa: E731
    assert norm(c) == norm(code(fence(LONG)))
    doc = ast.get_docstring(ast.parse(c).body[0], clean=False)
    assert doc.split() == "Count how many of the integers in the given list are even numbers, one by one.".split()


def test_r1_backslash_outside_brackets_and_string_split():
    src = ('def count_evens(nums):\n    zero = 0\n'
           '    total = zero + zero + zero + zero + zero + zero + zero + zero + zero + zero\n'
           '    message = "this message is rather long and it will have to be split in two"\n'
           '    return total + sum(n % 2 == 0 for n in nums)')
    new = repair("R1", fence(src), P, CTX)
    c = code(new)
    assert check("R1", new) is True and base_pass(analyze(new, P))
    assert " \\\n" in c and '" \\\n        "' in c
    assert ast.dump(ast.parse(c)) == ast.dump(ast.parse(code(fence(src))))


def test_r1_refuses_doctests_and_unbreakable_lines():
    doc = 'def count_evens(nums):\n    """Count.\n\n    >>> count_evens([2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26])\n' \
          '    13\n    """\n    return 0'
    assert repair("R1", fence(doc), P, CTX) is None
    assert repair("R1", fence("def count_evens(nums):\n    return " + "x" * 70), P, CTX) is None


def test_r1_keeps_escape_sequences_whole():
    src = 'def count_vowels(s):\n    msg = "aaaaaaaaaa bbbbbbbbbb cccccccccc\\x41 dddddddddd eeeeeeeeee ffff"\n' \
          "    return sum(ch in 'aeiouAEIOU' for ch in s)"
    new = repair("R1", fence(src), PS, CTX)
    assert new is not None
    assert ast.literal_eval(ast.parse(code(new)).body[0].body[0].value) == \
        "aaaaaaaaaa bbbbbbbbbb cccccccccc\x41 dddddddddd eeeeeeeeee ffff"


# ---------------------------------------------------------------- repair_all

def test_repair_all_fixes_everything_repairable():
    rules = ["R1", "R3", "R9", "R18", "R13", "R15", "R17", "R10", "R2"]
    text = fence(LONG.replace("    evens", "    if not nums:\n        return 0\n    evens"))
    labels = {r: check(r, text, execute=True) for r in rules}
    assert all(labels[r] is False for r in rules if r not in ("R2",))
    new = repair_all(text, P, CTX, rules, labels)
    after = {r: check(r, new, execute=True) for r in rules}
    assert after == {**{r: True for r in rules}, "R2": True}
    assert base_pass(analyze(new, P))


def test_repair_all_leaves_unrepairable_rules():
    text = fence(PLAIN)
    labels = {"R2": False, "R6": None, "R10": False}
    new = repair_all(text, P, CTX, list(labels), labels)
    assert check("R10", new) is True and check("R2", new) is False
