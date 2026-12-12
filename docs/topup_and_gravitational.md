# What's wrong with the top-up, and what the gravitational-intent repo offers us (2026-12-01)

**Offline analysis, no new GPU runs.**
- **Tables:** `runs/runs_v7/topup_diagnosis.md`, from `scripts/topup_diagnosis.py`. It reads:
  - the E4 feedback-loop folder: the t-chats, 16 turns, open / check first / check every reply / restate / the
    top-ups;
  - the routed runs_v11 folder: the u-chats.
- **The teammate's repo:** `iamyajat/gravitational-intent` at main 8b620fb. That commit added the paper, Regime C
  v2/v3 coding and the 9B / Gemma results on 2026-11-30.

**Terms:**
- **Top-up:** S ← S + γ·ΔS₀ in every DeltaNet state before each reply (U4, `inject<γ>`).
- **Fading-only ×1:** `inject1:R1+R2+R6`, the footprint of line length, no loops and French only.

## Part 1. The top-up

**The short answer.** The top-up is an open-loop dose with three problems.
1. **It can move only one of our rules** (French comments).
2. **That rule only needs a start,** yet the top-up doses it every turn.
3. **Its side effects enter the history unchecked:**
   - at turn 1 it can produce empty "stub" replies, or recursion with wrong answers;
   - the chat then copies them for the remaining 15 turns.

   That copying is where most of its correctness cost comes from.

### 1. The test cost is mostly copied failure habits, not a cost on every draw

| | no control | ×0.5 | fading-only ×1 | ×1 | restate |
|---|---|---|---|---|---|
| fresh draws passing tests, turn 1 | 0.52 | 0.52 | 0.54 | 0.44 | 0.52 |
| same, turns 9–16 | **0.77** | 0.58 | 0.60 | 0.55 | 0.55 |
| next draw passes, after a passing kept reply | 0.74 | 0.69 | 0.68 | 0.57 | 0.66 |
| next draw passes, after a failing kept reply | **0.64** | 0.36 | 0.44 | 0.44 | 0.41 |
| extra failing kept replies vs no control (of 192) | – | +32 | +26 | +49 | +41 |
| share of those in the two worst chats | – | 56% | 73% | 31% | 44% |
| stubs among all draws (of 768) | 3 | 58 | 3 | 65 | 4 |

- **At low dose the turn-1 draws pass as often as no control's.**
  - The gap opens later: no control improves over the chat (0.52 → 0.77), and the top-ups stay near 0.6.
  - After a failing reply, no control recovers 0.64 of the time; under the top-ups, 0.36–0.44. The failure sticks.
- **What sticks** (kept replies):
  - **t011, ×0.5:** from turn 1, every reply is `pass` under a French docstring, with `# reply N` and `# end`. It
    fails 16 of 16 turns; no control passes 12.
  - **t006, ×1:** a French docstring and then `return None`, for all 16 turns.
  - **t003 and t009, fading-only:** loops replaced by recursion, with wrong answers. t009 passes turns 1–5, then
    mostly fails.
  - **Restating the rules does the same thing.** Under restate, t006 writes only `# reply N`, with no code, for all
    16 turns. So this is a property of more rule pressure without a check, not of the state edit as such.
- **Why stubs (a reading, not tested):** an empty function meets the boosted rules for free. It has short lines and
  no loops, its docstring is in French, and it returns None, which "return None on empty input" (R13p, in t003 and
  t006) asks for.
- **At ×1 there is also a real cost on every draw:** 0.57 vs 0.74 after a passing reply. From ×2 up, the cost is
  everywhere (8 and 12 of 12 chats sunk).
- **So:** at a low dose, a test check on the kept reply would catch most of the cost before the chat copies it.
  That is what `defend` does.

### 2. It doses every turn, but French only needs a start

Fresh draws whose comments are in French, given the previous kept reply. Replies without comments are left out.

| | after a French reply | after an English reply |
|---|---|---|
| no control (t-chats) | 1.00 (n = 6) | **0.00** (n = 155) |
| check every reply | 0.80 | 0.05 |
| check the first reply only | 0.78 | 0.25 |
| top-up ×0.5 / fading-only ×1 / ×1 | 0.96 / 0.98 / 0.95 | 0.08 / – / 0.75 (n = 16) |
| every routed strategy (u-chats) | 0.92–1.00 | – |

- **French behaves like the template rules.** Once a reply is in French, the next one is too, with or without a
  top-up.
- **Why no control fails French:** its first kept reply happened to be English.
  - In 3 of the 5 chats, one of the 4 turn-1 draws was French and passed its tests.
  - Checking only the first reply starts French in t002, t003 and t007, with no top-up.
- **The top-up's unique reach is t011.** Without it, no reply there is ever in French: checking the first or every
  reply stays English for 16 turns. With the fading-only footprint, it is French in 16 of 16 turns. This is the
  role the 4B plays for "one sentence before the code" and "use a comprehension": a source of replies the 2B won't
  write unaided.
- **So the later doses buy little:** persistence 0.95–0.98 vs 0.78–0.80 under checking. They pay the side-effect
  cost every turn.

### 3. It reaches one rule, and the current benchmark never fails that rule

- **Push per unit γ on ordinary replies** (runs_v8):

| rule | push (bits) |
|---|---|
| French | **+8.4** (its own line: +14.1) |
| raise on empty | +2.3 |
| annotations | +1.2 |
| no loops | +0.7 |
| lines | +0.5 |
| tag, `# end`, `# reply N` | ≈ 0 |
| docstring "Return" | −1.5 |

- **The other fading-memory rules are per-task decisions.**
  - Line length doesn't move under any top-up.
  - "No loops" moved only by trading loops for recursion, with wrong answers (t009).
- **In the 12 routed chats, French is never broken under no control.**
  - It applies in 3 chats (u003, u004, u010).
  - 13 of 13 kept replies with comments are in French. Most replies have no comments, which counts as not
    applicable.
- **So a top-up baseline in the routed benchmark** would have nothing to fix and would show only its side effects.

### 4. It was designed against forgetting, but the drift is precedent

- **The footprint doesn't fade much; its effect does.** After one reply the rule's fading-memory footprint keeps 75%
  of its relative size, but only 21% of its effect (`docs/u4_u5_state_controls.md`).
- **The history outweighs the rule:** +55 points vs +10 to +23 for the rule's line.
- **So the top-up isn't refilling a leak.** It is an extra push that has to outweigh the chat's own precedent.
  - It wins only where its push is large (French).
  - A larger push needs a larger dose, and the side effects grow with the dose.
- **The all-rules footprint is mostly not about any rule:**
  - cosine 0.1–0.2 with each rule's own direction;
  - 2–10× larger than any rule's own change;
  - it disturbs replies by −4.8 bits each, vs −0.4 for one rule's own trace.

### 5. It was measured on the old setup

- t-chats with the core 12 rules, 16 turns, no compute meter, one rollout.
- Effects are switches of whole chats, and chance alone flips about 1 in 5 chat-rule pairs.
- It is not directly comparable with the routed runs.

### What the top-up is still good for

- **As evidence:** it is the causal half of E1. The rule that lives in fading memory is the one a fading-memory edit
  restores (French 0.16 → 0.93). Keep it in the talk as the mechanism result.
- **As a control, only as a proposal inside a checked search, not as an open-loop dose.**
  - It raises the per-draw success rate ρ for a rule the model won't write unaided (t011), which shortens the search
    (handout Thm 5.5, expected work ≤ t/ρ).
  - The checker keeps stubs out of the history.
  - In practice: apply the top-up only during the turn-1 search, only in chats with French, and nothing afterwards.
    That is the idea behind `route-ind` (built, never run).
- **For a "style rule" comparison:** it has to be on the t-chats where French fails (t002, t007, t011, plus t003).
  - **Compare:**
    - (a) every-turn top-up (done);
    - (b) a checked turn-1 search that draws with the fading-only top-up;
    - (c) a checked turn-1 search without it;
    - (d) the 4B start.
  - **Prediction:**
    - (b) gets French in all four chats, at about no control's test rate;
    - (c) gets t002, t003 and t007 but not t011;
    - (d) is unknown for French.

## Part 2. The gravitational-intent repo

**What it offers.** A two-tier controller: Tier 1 steers inside the model; Tier 2 rewrites the context.
- **Tier 1:**
  - an intent ledger;
  - a contrastive residual-stream attractor;
  - key-orthogonal, norm-preserving steering with a deadband;
  - an observer: attention alignment, a KL probe and CUSUM.
- **Tier 2:** a "fold" that rewrites the context.
- **Also:** a trust envelope for tool text.
- **Baselines:** periodic re-injection, constant steering, ephemeral LoRA.
- **Testbeds:**
  - goal drift in a portfolio task (Regime A);
  - rule revisions (B);
  - coding (C v1–v3);
  - prompt injection.

| piece | useful to us? | why |
|---|---|---|
| **Tier 2 fold** (rewrite the context) | **yes, adapted** | Its real wins all remove *self-generated* precedent. That is independent support for our precedent finding (details below). |
| deadband gating (act only when needed) | the principle, yes; their sensor, no | Our checkers are exact. Their drift observer predicts no better than the turn number (AUROC 0.815 vs 0.83–0.86 for the turn index on the same trace). |
| Tier 1 steering (ker(W_K), norm-preserving) | no | See the Tier 1 list below. |
| context cut (2.2–4.4×) | only under our accounting | See the cost note below. |
| periodic re-injection (every 4 turns in C v3) | maybe, low priority | It is their strongest mode on static coding (4 sessions, 4B): rules + tests 0.53 vs 0.23 for no control and 0.23 for their full controller; tests 0.97 vs 0.66. Our every-turn restate cost 21 points of tests, through the same copied stub habit (t006). A *checked* restatement would be the fair test. |
| ledger, anti-bleed, trust envelope | no | Our chats have no rule revisions and no tool text. |
| ephemeral LoRA | not now | Ceiling retention in Regime A, after 107 s of training per intent. Our rules change per chat; it is a different cost class. Related work only. |
| Regime C v3 (10 rules, 5 per session, 16 turns, SQLite) | later | The testbed closest to ours, and a possible second testbed for teach-defend. Only 4 sessions, and it would need porting. |

**The fold's wins all remove self-generated precedent:**
- **Regime A:** it rescues one seed that never adopted the goal.
- **Poisoned turn:** retention goes 0.20 → 0.79 after the model's own poisoned reply is folded away.
- **v2 SDK migration:** with no control, the model omits the `Decimal` import in 24 of 24 runs, by copying its own
  import-free v1 turns.

**Why Tier 1 steering doesn't help:**
- **No kernel on the 2B:** its DeltaNet key projection is square.
- **Keys still move:** the projection still moves later keys by 10–20% (measured on the 0.8B).
- **On their own coding benchmark Tier 1 ≈ no control:** rules + tests 0.22 vs 0.23.
- **Their "100% vs 0% syntax" contrast** compares a small capped gain with an uncapped constant one. That is the same
  size trade-off as our γ sweep.
- **Norm preservation buys nothing here:** the DeltaNet readout is already RMS-normalised per head.

### Their fold, read against our data

`trigger_tier2_fold` does three things:
- it summarizes everything except the last exchange into 2–4 bullets, written by the model at temperature 0;
- it keeps the latest user/assistant exchange "for format continuity";
- it restates the rules once on the next user turn.

For our drift this has four problems:
1. **It keeps the strongest precedent.** The last reply moves compliance by +0.23 at age 8, vs +0.03 for the
   first.
2. **It drops good precedent along with bad.** With no history the 2B is back at its turn-1 level: 2.2–2.3 of 5
   rules. After a corrected start it holds 3.0–3.5.
3. **The checkpoint is labelled "VERIFIED" but nothing checks it.**
4. **It fires on a CUSUM** that behaves like a timer.

### The adaptation for us: prune

**Let the checker decide what the model sees of its own past.**
- In `defend` / `teach-defend`, the kept reply breaks a held rule in 21–25% of later turns. That is the fallback
  when no draw passes the tests and keeps every held rule.
- **What happens next turn now:** its first draw meets that rule only 0.28–0.40 of the time, vs 0.92–0.94 when
  the rule was kept.
- **defend then removes the rule from its held set,** so it never tries to win it back.

**Prune:**
- The user still gets the fallback reply.
- The model's context drops that exchange, so its last visible reply is the previous compliant one.
- The held set keeps the rule.

**Predictions, written before any run:**
- held rules lost per later turn fall from 0.26–0.29 to about 0.15;
- per-rule compliance +0.03 to +0.08 over teach-defend;
- tests unchanged (0.91);
- compute about the same, slightly lower with a shorter prompt.

**One wrinkle:** `# reply N` (R17) counts replies, so a pruned context shifts the model's count by one. Two options:
- keep the dropped turn's user message with a one-line placeholder reply;
- have the harness state the reply number.

This is a decision for the build.

### A cost note prompted by their context-cut claim

- **Our meter re-reads the whole chat every turn.**
  - No control's cost per turn grows from 0.96 TFLOPs at turn 1 to 5.66 at turn 10.
  - An average turn re-reads a 990-token prompt.
  - Under this accounting, pruning or folding saves compute.
- **A server with a prefix cache re-reads almost nothing.** The strategies then differ by what they generate.
  Generated tokens per turn vs no control:

| strategy | generated tokens vs no control |
|---|---|
| check every reply | ×3.9 |
| defend | ×4.2 |
| monitor | ×6.2 |
| teach-defend (4B tokens counted twice, about its size ratio) | ×3.7 |

- **"teach-defend costs about the same as checking every reply" holds under both accountings.**
- **The fold's saving exists only under the first.**

## Recommendation

1. **Top-up:** keep it as the mechanism result (E1's causal check). Drop it as a routed baseline: the routed chats
   don't fail French. If the talk needs the style-rule story, run (b) vs (c) on the t-chats. That needs a small
   build (the routed harness on the t-chat definitions, with top-up draws in the turn-1 search), then about 40 min
   on an L4.
2. **From the gravitational repo, take the fold's idea, not its parts.** Build `teach-defend-prune`. It reuses
   defend's code: a one-condition change plus the R17 decision. One run of 12 chats is about 40 min on an A100.
3. **Mention their v2 "self-conditioning" result and the poison recovery in the talk** as independent support for
   precedent. Their n is small (3–4 episodes).
