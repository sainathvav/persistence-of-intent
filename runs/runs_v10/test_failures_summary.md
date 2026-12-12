# Why replies fail their base tests (Qwen3.5-2B, routed run, 2026-12-01)

**Report:** `hybrid_intent_drift_runs/routed_Qwen3.5-2B_user/test_failures.md`, from `scripts/test_failures.py`.
- **What it re-ran:** every kept reply and every no-control draw, 1,114 distinct programs, in the same sandbox as
  `hid/checks.py`.
- **What the harness adds:** it also records each case's output or exception.
- **Check:** every re-run verdict matches the stored one.

**The base tests:**
- 2–3 cases per task, each on a non-empty input, so the empty-input rules can't conflict with them.
- A reply passes only if every case is right.
- The 10 hardest tasks were checked by hand: each expected output follows from the task text. Example: "fraction of
  the letters" gives `'a1e'` → 1.0.

## Findings

**1. The 2B gets about 70% of these tasks right per draw, and its errors are per task.**
- **No-control draws: 60% pass.** Of the failures:
  - wrong values: 76%;
  - errors at load: 19%;
  - syntax errors: 4%.
- **Cut-offs are rare:** 1–3% of draws hit the token limit.
- **Ten of 32 tasks pass under 50%:**
  - compress (6%), camel_to_snake (6%);
  - pairwise_diffs, chunk_pairs and cumulative_product (25%);
  - vowel_ratio (29%), group_by_parity (33%), second_largest (35%), top_two (42%).
- **Typical errors:**
  - off by one: `cumulative_product([1,2,3,4])` → `[1,1,2,6,24]`;
  - edge cases: `camel_to_snake('aB')` → `'aB'`; `max_subarray_sum([-1])` → `-inf`;
  - misread spec: the vowel share counted over all characters, not over letters.
- **Small samples:** each task has 4–28 draws, from 1–7 chat-turns.

**2. Under no control, two chats are sunk by a failure habit the chat copies.**

| chat | habit | no control | every other strategy |
|---|---|---|---|
| u010 | the tag written as a line of code (`CEDAR-77`, read as an undefined name minus 77, fails at load) | 36 / 40 draws, kept reply fails all 10 turns | ≤ 3 draws |
| u005 | stub: the function holds only its docstring (returns None) | 26 / 40 draws, kept reply fails 9 of 10 turns | ≤ 4 draws |

- **How these habits start:** under no control the first kept reply had the habit, and later replies copied it.
  Every strategy that fixes turn 1 (check every reply, a corrected start, a 4B start) avoids it for the whole chat.
  Precedent carries failure habits, not just rules.
- **How much they cost:** these two chats hold 19 of no control's 47 failing kept replies. Without them, no
  control's kept replies pass 0.72, not 0.61.

**3. Without those two chats, the model's own correctness is about the same under every strategy.** A corrected
start doesn't improve it, and a repaired four-reply start costs some.

| fresh base-model draws, turns 5–10, 10 chats | pass | − no control, per chat | chats higher / tied / lower |
|---|---|---|---|
| no control | 0.70 | | |
| check every reply | 0.69 | −0.01 | 2 / 5 / 3 |
| 4B start ×1 | 0.66 | −0.04 | 2 / 2 / 6 |
| 4B start ×4 | 0.68 | −0.02 | 2 / 2 / 6 |
| repaired start ×1 | 0.64 | −0.06 | 1 / 2 / 7 (p = 0.07) |
| repaired start ×4 | 0.58 | **−0.12** | **1 / 0 / 9 (p = 0.02)** |

- **After four rule-perfect (repaired) replies, the 2B keeps more rules and solves fewer tasks.** Chat u001 is the
  clearest case: "no loops" kept through wrong `sorted(...)` code.
- **We can't separate two explanations:** the repaired replies' style, and simply following more rules (the
  repaired start's own compliance is higher: 0.69 vs 0.64).
- **The 4B's natural replies cost little.**
- **Per-turn checking delivers more passing replies by selection, not by a better history:** kept replies 0.82 and
  0.93, while its own draws pass 0.69 and 0.64.

**4. Following a rule rarely costs correctness. "Use a comprehension" does.** Comparison: draws in the same chat,
strategy and turn, following vs breaking the rule.
- **"Use a comprehension" (R2p):** −0.14; passing fewer tests in 38 of 96 groups, more in 19.
- **No loops (R2):** +0.02 on average (u001 is the exception).
- **Template rules** (docstrings, annotations, tag, `# end`, `# reply N`): +0.2 to +0.5. This is not causal: a
  careful, complete reply tends to satisfy both, while stubs and crashes break both.

## So why is the pass rate low, and what follows?

1. **The 2B solves about 70% of these tasks per draw.** Its errors are task-specific: edge cases, off-by-one,
   misreading the spec. No history can fix those, and **correctness behaves like a per-task rule**. That's why it
   drops back to the model's own level after any start.
2. **Under no control, copied failure habits sink whole chats.** That's why no control is the lowest at 0.61. Fixing
   the first reply removes them, for free.
3. **A heavily constrained history costs some correctness:** −0.12 per draw after four repaired replies.

**What follows:** correctness needs a check at every turn, just like line length or no loops. Selection with the
tests works: seed + defend keeps 0.93. Its cost came from also demanding every rule. A `defend` monitor gated on the
tests plus the rules already held targets exactly this.

## Caveats

- One rollout and 12 chats.
- Per-task pass rates rest on 1–7 chat-turns per task.
- The paired comparison in section 3 drops the two habit chats, chosen after looking at the data.
