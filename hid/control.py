"""Feedback control of a conversation (scripts/feedback_loop.py): which of K drawn replies a verify-and-retry
controller keeps.

A draw is a dict with "labels" (rule id -> True / False / None, None = the rule does not apply to this reply)
and "base_pass" (the problem's base tests pass). A draw meets the spec when no rule of the session is False.
"""

from __future__ import annotations


def compliant(labels: dict) -> bool:
    return all(v is not False for v in labels.values())


def n_met(labels: dict) -> int:
    return sum(v is not False for v in labels.values())


def first_compliant(draws: list[dict]) -> int | None:
    """Index of the first draw that meets the spec, i.e. the attempts a sequential retry loop needs minus 1."""
    return next((i for i, d in enumerate(draws) if compliant(d["labels"])), None)


def choose(draws: list[dict]) -> int:
    """Verify-and-retry: the first compliant draw; if none, the draw meeting the most rules, then passing the
    base tests, then the earliest."""
    i = first_compliant(draws)
    if i is not None:
        return i
    return max(range(len(draws)), key=lambda j: (n_met(draws[j]["labels"]), bool(draws[j]["base_pass"]), -j))
