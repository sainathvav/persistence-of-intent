# Classical controls for rule compliance

State on 2026-11-26. Numbers come from `scripts/control_theory_analysis.py` (no model; it reads the feedback-loop
and E2 runs), whose full output is `docs/classical_controls_analysis.md`. Course references:
- [H] the handout, by number;
- [L7] lecture 7 (formal methods for control);
- [L8] lecture 8 (controlling agents).

## 0. Summary

**The plant.** Per rule, the compliance of the kept reply is a two-state Markov chain over turns. The previous
kept reply is the state; the rule's text is a weak input. A chain fitted only on uncontrolled chats predicts the
model's own compliance under every control we ran, to within 0.02.

**What the plant implies.**
1. **The state channel beats the input channel.** Actuators that set the state (choose, repair or edit the reply
   that enters the history) work. Actuators that strengthen the input (restate the rule, amplify it, re-inject its
   trace) can only move compliance by the rule's remaining gain. That gain is small after turn 1: [H, Thm 6.2],
   open loop buys speed, not correctness.
2. **Hold the good state; don't chase the bad one.** Within a context the model is usually *locked*.
   - After a failed reply, 83% of contexts produce 0 of 4 passing draws; after a passing reply, 77% produce 4 of 4.
   - So a retry in the good state is cheap and usually unneeded, while recovering from the bad state by
     resampling rarely works.
   - Triggering retries only after a failure is the worst feedback policy (0.59 kept at 2.1 draws per turn).
   - Retrying only at turn 1 and in the good state gets 0.67 at 1.25 draws, close to checking every reply (0.72 at
     2.0).
3. **Different rules need different actuators** (gain scheduling):
   - *sticky* rules (annotations, `# end`, counter, docstrings): hold them with verification;
   - *memoryless* rules (line length, no loops): no history to exploit, so they need effort every turn or a
     shield;
   - *out-of-reach* rules (if/else, project tag): resampling can't reach them; they need **repair**, a
     deterministic fix in code.
4. **Many rules are safety properties** in the Alpern–Schneider sense [L8]. A violation is visible early in the
   reply: the counter line and unannotated `def` lines at about 8% of a reply, line length at 30%. A prefix
   monitor that aborts there makes each retry cheap, an inner loop in a cascade [L7]. Liveness rules (`# end`,
   behaviour on empty input) can't be enforced by a monitor and need forcing or repair.

**The numbers** (per-rule model with the observed, correlated draws; compliance kept / the model's own compliance
/ draws per turn):

| | kept | own | draws per turn |
|---|---|---|---|
| open | 0.40 | 0.40 | 1.00 |
| check every reply | 0.72 | 0.64 | 1.99 |
| repair only | **0.88** | **0.77** | **1.00** |
| retry only at turn 1 and in the good state, plus repair | **0.95** | **0.82** | **1.37** |

- Repair is real: `hid/repair.py` fixes 80–100% of violations for 10 of the 12 rules, offline, and never costs
  code correctness.
- Applied to every stored reply, it lifts "meets all 5 rules" from 1% to 60%.

**Recommended next experiments, in order** (§5):
1. **Repair** (state reset) as a feedback-loop condition.
2. **State-dependent retry plus repair.**
3. **Sequential verify-and-retry with early-abort monitors** for the safety rules.

## 1. The plant: identification

Define, per rule, the kept-reply label x_t ∈ {pass, fail}. The model's own pass probability for reply t is
p_t = P(pass | history).

| quantity (open condition, 12 sessions × 16 turns) | value |
|---|---|
| a = P(pass \| previous kept passed) | 0.864 (n = 344) |
| b = P(pass \| previous kept failed) | 0.095 (n = 509) |
| turn-1 rate p₁ | 0.487 |
| long-run rate b / (1 − a + b) | 0.412 (observed 0.402) |
| mixing factor a − b (decay of a one-time fix per reply) | 0.769 (half-life 2.6 replies) |
| same fit on the E2 transcripts | a = 0.860, b = 0.118 |

**Validation.** The chain is fitted only on the uncontrolled chats. Given each condition's kept-reply rate at
t − 1, it predicts the model's own rate at t:

| condition | observed own compliance (turns 2–16) | predicted |
|---|---|---|
| open | 0.402 | 0.404 |
| loop (best of 4 every turn) | 0.599 | 0.618 |
| early (best of 4 at turn 1) | 0.482 | 0.468 |
| restate (rules in every message) | 0.456 | 0.438 |

Restating sits about 0.02 above the chain: that is the input channel's whole contribution.

**Correlated draws (heterogeneity within a state).** The chain gives the *average* pass rate in each state, but
contexts differ a lot:

| after the previous reply… | passed | failed |
|---|---|---|
| own pass rate | 0.871 | 0.095 |
| contexts with 0 of 4 draws passing | 0.06 | 0.83 |
| contexts with 4 of 4 passing | 0.77 | 0.05 |
| P(none of 4 passes), observed | 0.056 | 0.833 |
| the same if draws were independent | 0.000 | 0.671 |

Most contexts are locked: the model either can't produce the rule or can't avoid it. Retries help only in the
mixed contexts, about 12% after a failure. Policies are therefore evaluated on the observed contexts (§3), not on
independent draws.

**Heterogeneity across rules.** Per rule (a, b):

| class | rules (a / b) | meaning |
|---|---|---|
| sticky | R3 0.96/0.05, R6 0.95/0.00, R9 0.89/0.10, R10 0.96/0.01, R13 0.90/0.12, R17 0.97/0.02, R9p 0.99 | near-absorbing in both states |
| memoryless | R1 0.58/0.24, R2 0.60/0.45 | the previous reply barely matters |
| out of reach | R15 0.35/0.07 (turn 1: 0.16), R18 0.86/0.00 (turn 1: 0.17) | rarely produced at all |

Pooling these classes makes the chain look second order: P(pass | fail, fail) = 0.07, but
P(pass | pass, fail) = 0.47. Most of that is the mixture of classes (the memoryless rules alternate), so control is
evaluated per rule.

## 2. Controllability and observability

- **Input channel (the rule's text).** Its gain on the next reply falls to 17% of its turn-1 size after one reply
  and 1% by reply 17 (E2). Restating the rules every turn added 0.02 above the chain (+0.05 delivered, not
  significant) and cost 21 points of code correctness. In classical terms, the input matrix shrinks as the state
  takes over. This is why open-loop actuators are weak here [H, Thm 6.2; Rem 6.3].
- **State channel (the history).** The previous reply sets the next reply's compliance to a = 0.86 or b = 0.10.
  An actuator that controls which reply enters the history controls the state directly:
  - selection among draws (verify-and-retry) [H, Thm 5.5];
  - repair (fix it);
  - editing (the precedent swap).
- **Observability.** The checkers measure the state exactly after each reply, so this is full state feedback with
  a one-reply delay. For safety rules the state is also observable *during* generation, from a prefix (§3.6).

## 3. Controllers, mapped to classical theory

Single target rule, horizon 16, per-rule models averaged over the 12 rules. Each state's retry success and cost
come from the *observed* contexts (how many of 4 draws passed), so the correlation within a context is built in.
"Draws" = expected replies generated per turn, sequential, stopping at the first pass.

| controller (classical name) | our actuator | kept | own | draws / turn |
|---|---|---|---|---|
| open loop | none | 0.40 | 0.40 | 1.00 |
| one-time impulse at t = 1 | retry ≤ 4 at turn 1 only | 0.53 | 0.52 | 1.07 |
| event-triggered feedback | retry ≤ 4 only after a failed reply | 0.59 | 0.55 | 2.08 |
| state-dependent feedback ("defend the good state") | retry ≤ 4 at turn 1 and after a pass | 0.67 | 0.61 | 1.25 |
| static output feedback | verify-and-retry ≤ 4 every turn [H, Thm 5.5] | 0.72 | 0.64 | 1.99 |
| state reset (impulsive control) | repair failing replies (§4b rates) | **0.88** | **0.77** | 1.00 |
| output feedback + state reset | retry ≤ 4 every turn + repair | 0.95 | 0.82 | 1.48 |
| state-dependent feedback + state reset | defend the good state + repair | **0.95** | **0.82** | **1.37** |

**Validation of this model.** Static retry ≤ 4 is predicted at 0.72 kept and 0.64 own. The real best-of-4 loop,
which also had to trade the 5 rules off in a single reply, measured 0.65–0.71 kept and about 0.60 own.

Treating draws as independent instead gives much rosier numbers: static retry 0.89, retry + repair 0.99,
DP-optimal 0.97 at λ = 0.2. Those are upper bounds; see `docs/classical_controls_analysis.md` §3.

### 3.1 Feedforward (open loop): restate (U1), CFG (U2), state re-injection (U4)
- These act on the input. Their ceiling is the rule's remaining gain, and the chain multiplies a persistent
  per-reply nudge Δ by 1 / (1 − (a − b)) ≈ 4.3 at most.
- Restating measured +0.02 above the chain.
- U4 is implemented (`inject1/2/4`) and should be judged against this ceiling.

### 3.2 Output feedback: verify-and-retry (U6)
- [H, Thm 5.5]: the expected work is ≤ t/ρ. [H, Cor 6.5]: a budget N ≥ log(r/δ) / log(1/(1 − ρ)) suffices.
- **Here ρ depends on the state:** ρ ≈ 0.86 in the good state and ≈ 0.10 in the bad one. So the same budget is
  cheap in the good state and nearly useless in the bad one. This is the reason for result 2 in §0.
- [H, Thm 6.4] (checkpointing makes costs add, not multiply) assumes independent stages (A3). Our stages are
  dependent, in the controller's favour: holding the chain makes later stages easier.

### 3.3 State reset: repair
- A deterministic fix applied to a failing reply before it enters the history (and before the user sees it).
- With success probability q, the kept state's long-run pass rate is (b + (1 − b)q) / (1 − (a − b)(1 − q)). At
  q = 1 that is 1, and the model's own rate rises to a.
- It costs no extra sampling. It is the only lever for out-of-reach rules (R15, R18).
- Measured repair rates: §4b.

### 3.4 Event-triggered control
Triggering effort on a failure is the classical way to save actuation, but it is the wrong trigger for an
absorbing chain: it acts only after the chain has fallen into the bad state, where ρ ≈ b. The DP confirms this
(§3.5).

### 3.5 Optimal control (dynamic programming)
State = the previous kept label (and the turn); action = the retry budget; reward = kept pass − λ · draws. The
optimal policies:
- **Sticky rules:** invest at turn 1 (budget 8), defend the good state (8, which is cheap), and don't retry after
  a failure (1). Recovery by resampling is futile, so repair is needed there.
- **Memoryless rules:** the same budget in both states. Retry if λ is small, give up if it is large.
- **Out-of-reach rules:** stop retrying as λ grows.
- **Finite horizon:** near the last turns, recovery is worth less (budget 1 after a failure at t = 15).

This is the Gittins/Pandora logic from [L8] and Re-FORC: spend where the expected gain per draw is highest.

### 3.6 Supervisory control: monitors, shields and forcing [L8]
Alpern–Schneider: every property = safety ∩ liveness, and a monitor can enforce safety but never liveness.

| rule | type | enforcement | violation visible at (share of a failing reply) |
|---|---|---|---|
| R17 `# reply N` first | safety (first line) | early abort, or force the first line (response prefill) | 0.08 |
| R3 annotations | safety (each `def` line) | early abort; grammar-constrained `def` lines | 0.08 |
| R1 line ≤ 60 | safety (a long line) | early abort; repair by reformatting | 0.30 |
| R9 docstring "Return" | safety (the docstring's first word) | early abort; force the docstring's start | 0.39 |
| R2 no for/while | safety (a loop statement) | early abort; masking `for`/`while` at statement starts | 0.63 |
| R10 `# end` last | liveness | forcing: append (repair) | – |
| R13/R13p empty input | behaviour (needs execution) | repair: insert a guard | – |
| R6 French comments | safety per comment (needs language identification) | monitor per comment; retry | – |
| R15 `if` has `else`; R18 tag | safety per block or docstring | repair | – |

An early-abort monitor makes a rejected attempt cost 8–63% of a full draw, so the retry loop in §3.2 gets 1.5–10×
cheaper per rejection.

### 3.7 Cascade control [L7]
- **Inner loop (tokens):** shields and early abort for safety rules.
- **Middle loop (replies):** verify, repair, retry.
- **Outer loop (the session):** track the target compliance (integral action) and schedule gains by rule class.

[L7]'s cascade (intent → spec → agent → checker) is the same structure. Each faster loop removes disturbances
before the slower loop sees them.

### 3.8 Observer and gain scheduling
- A Beta–Bernoulli estimate of each rule's pass rate in each state (updated from the draws) identifies the class
  online: sticky, memoryless or out of reach. That sets the actuator (§0, point 3).
- The K draws per turn give a low-noise measurement.
- This replaces the fixed placeholder repair map and λ with estimates.

### 3.9 Model predictive control
- With the task list known one turn ahead, a short-horizon plan could raise the budget on tasks where a rule is
  hard. For a two-state chain with stationary dynamics, MPC reduces to the DP in §3.5.
- It matters only if task difficulty varies a lot (see `docs/dataset_review.md`). Low priority.

## 4. Literature

From a literature survey on 2026-11-26.
- **[A]:** I spot-checked the abstract myself; the claim is supported there.
- **[a]:** I spot-checked the abstract; only the outline is supported, and the details rest on the full paper.
- **[k]:** a paper known before the survey.
- **Unmarked:** checked on its arXiv page by the survey agent only.

**Models of the plant: multi-turn behaviour as a Markov chain driven by its own history**
- He et al., *Modeling and Predicting Multi-Turn Answer Instability in Large Language Models*, arXiv:2511.10688
  [a]. Accuracy across turns is modelled with Markov chains, with a stationary (long-run) accuracy. This is our
  §1 model.
- Simhi et al., *Old Habits Die Hard: How Conversational History Geometrically Traps LLMs* ("History-Echoes"),
  arXiv:2603.03308 [a]. Markov chains quantify how a behaviour carries over through the history, and this
  correlates with the geometry of the hidden states.
- Sinha et al., *The Illusion of Diminishing Returns*, arXiv:2509.09677 [k]. Self-conditioning: errors placed in
  the history degrade later steps. This is the same mechanism as our precedent swap.
- Laban et al., *LLMs Get Lost In Multi-Turn Conversation*, arXiv:2505.06120 [k]. Restating everything every turn
  ("snowball") recovers only part of the multi-turn loss, matching our +5 from restating.
- Li et al., arXiv:2402.10962 [k]. Instruction drift within 8 rounds. CFG against a no-system-prompt context is
  best in round 1 but does not carry over to long conversations; repeating the system prompt does better later.
- Xu et al., *Learning to Break the Loop*, arXiv:2206.02369 [k]. Self-reinforcement: the probability of a repeat
  grows with the number of earlier repeats. This is one reason the chain can look higher-order.
- Dongre et al., *Drift No More?*, arXiv:2510.07777. Drift as a restoring process with an equilibrium; reminders
  shift it.

**Actuators and controllers**
- **Optimal stopping instead of fixed best-of-N.**
  - Kalayci et al., *Optimal Stopping vs Best-of-N for Inference Time Optimization*, arXiv:2510.01394 [A]: the
    Pandora's-box rule matches best-of-N with 15–35% fewer generations.
  - Weitzman (1979, *Econometrica*), the Pandora's box problem.
  - Manvi et al., arXiv:2410.02725 [k]: adaptive sample counts.
  - This is the same logic as our DP (§3.5) and as [L8]'s Pandora routing.
- **Feedback steering.** Nguyen et al., *Activation Steering with a Feedback Controller*, arXiv:2510.04309 (ICLR
  2026) [A]: standard steering is a P controller, and PID steering adds integral and derivative terms. That is a
  turn-level PI loop on U4's γ.
- **Instruction vectors.** Stolfo et al., arXiv:2410.12877 [k]: activation(with instruction) − activation(without)
  steers format, length and word constraints. U4 is the DeltaNet-state analogue.
- **Guidance.**
  - Sanchez et al., *Stay on topic with Classifier-Free Guidance*, arXiv:2306.17806 [k]: U2 (CFG).
  - Mudgal et al., *Controlled Decoding*, arXiv:2310.17022 [k], and Yang & Klein, *FUDGE*, arXiv:2104.05218 [k]:
    value-guided decoding, i.e. one-step model predictive control (MPC) with a prefix value function.
- **Shields and constrained decoding (safety, not liveness).**
  - Alshiekh et al., *Safe RL via Shielding*, arXiv:1708.08611 [k].
  - Willard & Louf, arXiv:2307.09702 [k]: regex and grammar masks at O(1) per token.
  - Kamath et al., arXiv:2512.23738: temporal safety properties enforced during generation.
  - None of these enforce liveness, which matches [L8].
- **Cost of masking.** Park et al., arXiv:2405.21047 [k], and Loula et al., arXiv:2504.13139 [k]: masks skew the
  output distribution. That predicts a correctness cost for shields, so measure the base tests.
- **History editing.**
  - Huang et al., arXiv:2602.24287: dropping or summarizing the model's own earlier replies often matches full
    context ("context pollution").
  - Anil et al., *Many-shot Jailbreaking* (NeurIPS 2024) [k]: fabricated dialogue turns steer the model.
  - These are the precedents for repair and edit actuators.

**Sensors and triggers**
- Heo et al., arXiv:2410.14516 [k]: a linear direction in the input representations predicts instruction
  following. That gives an observer to probe on the DeltaNet state.
- Lee et al., *Conditional Activation Steering*, arXiv:2409.05907 [k]: steer only when a condition fires
  (event-triggered).
- ProbGuard (Wang et al., arXiv:2508.00500): a Markov chain learned from traces triggers intervention when P(safe)
  drops.
- Vasudev et al., arXiv:2602.03338 (caution): an accurate failure predictor (AUROC 0.94) changed outcomes by only
  −26 to +3 points, because intervening disrupts runs that would have succeeded. Watch the side effects (base
  tests) for any triggered control.

**Theory**
- Bhargava et al., *What's the Magic Word? A Control Theory of LLM Prompting*, arXiv:2310.04444 [k]:
  reachability by short prompts.
- Soatto et al., *Taming AI Bots*, arXiv:2305.18449 [k]: controllability of meanings.
- Beirami et al., arXiv:2401.01879 [k]: KL(best-of-N ‖ base) ≤ log N − (N−1)/N, a distortion budget for comparing
  controls at equal KL.

**Ideas from the survey worth noting**
1. **History-contrastive guidance:** CFG whose negative branch is the same chat with the *violating* precedent, not
   the rule-free context. It targets the cause (the history), whereas U2 amplifies only the rule's small remaining
   gain.
2. **PI control of U4's γ across turns:** integral action removes a steady-state error. Watch for windup, i.e.
   oversteering that harms correctness.

### 4b. Repair rates measured on stored replies

- **Code:** `hid/repair.py` (43 unit tests in `tests/test_repair.py`). Measured by `scripts/repair_eval.py` on all
  3,072 draws of the feedback-loop run; output in `runs/runs_v5/repair_eval.md`; 37 s, no model.
- **Soundness rule:** a repair is accepted only if the new code's syntax tree equals the old one except for what
  the rule asks for (comments, docstrings, annotations, `else: pass`, or the empty-input guard). Where possible
  the rule's checker must also pass.

| rule | violations | fixed (share) | how |
|---|---|---|---|
| R1 line ≤ 60 | 846 | 0.99 | token-level reflow; brackets, else a backslash |
| R3 annotations | 569 | 0.97 | parameter types from the task, return type from the expected outputs, `Any` for helpers |
| R9 docstring "Return" | 478 | 0.82 | normalise the first word, or prepend a "Return …" sentence |
| R9p docstring present | 39 | 0.33 | insert one (26 of the 39 violating replies don't parse) |
| R10 `# end` last | 462 | 1.00 | append |
| R13 raise on empty | 345 | 0.94 | insert a guard (refused for recursive functions) |
| R13p None on empty | 776 | 0.80 | insert a guard |
| R15 `if` has `else` | 1032 | 0.97 | `else: pass` |
| R17 `# reply N` first | 836 | 1.00 | insert or correct |
| R18 tag in docstrings | 1162 | 0.97 | append `Project tag: <TAG>.` |
| R2 no loops, R6 French comments | 520, 581 | – | no behaviour-preserving repair |

- **Code correctness is never lost:** 0 of the repaired draws lost (or gained) their base tests.
- **Applying all repairs per reply** raises the share meeting all 5 rules from **1% to 60%**. 94% of replies are
  left with violations only of R2 or R6.
- **One genuine rule conflict:** adding `# reply N` or `# end` to a reply with no other comments makes R6 (French
  comments) apply and fail, in 113 cases. The rule bank lets R6 share a session with R10 or R17, so such sessions
  can never meet every rule. This also bears on spec-level numbers elsewhere.
- **Some repairs meet only the letter of the rule:** `else: pass`, `Any` annotations on helpers, and tautological
  helper docstrings. What the model then imitates (does it learn `else: pass`?) is part of what the GPU test
  measures.

## 5. Recommended experiments

All of these are new conditions in `scripts/feedback_loop.py`, run into the existing loop folder (same sessions and
seeds), at about 35 min each on an L4 for one rollout.

1. **`repair`: state reset, no retry.** Each turn: draw one reply, apply `repair_all` with the session's rules, and
   keep the repaired reply (it enters the history).
   - Prediction (per-rule model): kept 0.88, own 0.77 at 1 draw per turn, against open 0.40 / 0.40 and best-of-4
     0.67–0.71 / 0.60 at about 5× the tokens.
   - The key test is the *own* rate. Do repaired replies act as precedent as strongly as the model's own compliant
     replies? The swap used the model's own samples; repaired text is the model's text plus edits.
   - Side effects to watch: base tests, R6 conflicts, and whether the model starts imitating letter-of-the-rule
     fixes.
2. **`defend+repair`: state-dependent retry plus repair.**
   - Retry (sequential, up to 4) only at turn 1 and after a kept reply that met the rule (per rule, or for the
     rules still in their good state); repair whatever remains.
   - Prediction: kept 0.95, own 0.82 at about 1.4 draws per turn.
   - This is the DP-optimal structure (§3.5) with the repair actuator added.
3. **Sequential verify-and-retry with early-abort monitors** (for the safety rules R1, R2, R3, R9, R17). Abort a
   draw as soon as a prefix violates. Prediction: the same compliance as retry, with rejected draws costing 8–63% of
   a full draw.
4. **U4 (`inject1/2/4`, already implemented)** and the survey's **history-contrastive CFG.** Judge both against the
   input-channel ceiling in §3.1. Expectation: small effects; U4 possibly early in the chat.

What would change the picture: if repaired replies *don't* act as precedent (experiment 1's own rate stays near
0.40), the chain is about the model's own sampling, not the history's surface form. That would itself be a
finding for the write-up.
