"""Session drawing and prompt construction. The tokenizer test downloads nothing new (Qwen3.5-2B is cached)."""

from collections import Counter
from types import SimpleNamespace

import pytest

from hid.requirements import BY_ID, conflicts
from hid.sessions import draw_sessions


def test_draws_are_conflict_free_and_balanced():
    ss = draw_sessions(24, m=5, seed=0)
    use = Counter(r for s in ss for r in s.reqs)
    assert set(use) == set(BY_ID)
    assert max(use.values()) - min(use.values()) <= 1
    for s in ss:
        assert len(set(s.reqs)) == 5
        assert not any(conflicts(a, b) for a in s.reqs for b in s.reqs if a != b)
        assert len(set(s.problems)) == len(s.problems)


def test_companions_vary():
    ss = draw_sessions(24, m=5, seed=0)
    for rid in BY_ID:
        companion_sets = {frozenset(s.reqs) - {rid} for s in ss if rid in s.reqs}
        assert len(companion_sets) == sum(rid in s.reqs for s in ss)  # never the same companions twice


@pytest.mark.parametrize("placement", ["system", "user"])
def test_drop_removes_exactly_one_bullet(placement):
    s = draw_sessions(1, m=5, seed=3, turns=3, placement=placement)[0]
    s.replies = ["```python\ndef f(x):\n    return x\n```", "```python\ndef g(x):\n    return x\n```"]
    for r in s.reqs:
        full = "".join(x["content"] for x in s.messages(3))
        dropped = "".join(x["content"] for x in s.messages(3, drop=r))
        assert full.replace(s.bullet(r), "", 1) == dropped
        assert full.count(s.bullet(r)) == 1
    m = s.messages(3)
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert m[1]["content"].startswith(f"Project tag: {s.tag}.")


def test_filler_is_deterministic_and_sized():
    s = draw_sessions(1, m=5, seed=1, turns=3, filler_tokens=600)[0]
    assert s.user(2) == s.user(2) and "CI log" in s.user(2)
    assert 40 <= s.user(2).count("\n") <= 60


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen3.5-2B tokenizer not cached")


def test_system_placement_text_unchanged_from_e1():
    s = draw_sessions(1, m=5, seed=0)[0]
    assert s.system().startswith("You are a coding assistant. Follow these rules in every reply")
    assert "Follow these rules" not in s.user(1)
    u = draw_sessions(1, m=5, seed=0, placement="user")[0]
    assert u.system() == "You are a coding assistant." and "Follow these rules" in u.user(1)


@pytest.mark.parametrize("placement", ["system", "user"])
def test_token_level_drop_is_a_clean_deletion(tok, placement):
    """F's tokens = A's tokens with the bullet's tokens inserted; nothing else changes."""
    from hid.model import prompt
    lm = SimpleNamespace(tok=tok)
    for seed in range(6):
        s = draw_sessions(1, m=5, seed=seed, turns=1, placement=placement)[0]
        pF = prompt(lm, s.messages(1))
        for r in s.reqs:
            pA = prompt(lm, s.messages(1, drop=r))
            a, b = pF.span(s.bullet(r))
            assert pF.ids[:a] + pF.ids[b:] == pA.ids, (seed, r)
            assert tok.decode(pF.ids[a:b]) == s.bullet(r), (seed, r)
