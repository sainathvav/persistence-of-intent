# Precedent swap (Qwen3.5-2B, no filler, L4 float32, code b7b00fc)

Full report: `hybrid_intent_drift_runs/swap_Qwen3.5-2B_user_f0/report_local.md` (identical to the Colab
`report.md`). Complete: 96 candidate pools and 300 units; 136 units ran and 164 were skipped. Run time about
1 h 50 min.

## Result: the track record is causal, and it outweighs the rule

At age 1 (the probe is reply 2; 50 (session, rule) pairs; 8 replies per cell; 95% bootstrap CI over sessions):

| | earlier reply met the rule (H+) | earlier reply missed it (H−) |
|---|---|---|
| rule's line present (R1) | 0.74 | 0.19 |
| rule's line dropped (R0) | 0.51 | 0.09 |

- History effect +0.55 [+0.38, +0.69] with the rule present, and +0.42 [+0.30, +0.55] with it dropped.
- Rule effect +0.23 [+0.16, +0.30] with a compliant history and +0.10 [+0.05, +0.16] with a violating one.
  So the rule helps more when the history already agrees with it.
- Per-string bits toward compliance (handout Thm 2.11 code-length differences): history +47 [+23, +75] vs
  rule +6 [+4, +8].
- The interventional numbers reproduce E2's observational precedent split (0.75 / 0.18), so E2's correlation
  is fully accounted for by the causal effect of the history.
- The swap transfers both ways. Pairs whose transcript reply 1 met the rule: 0.74 kept vs 0.23 swapped to a
  violation. Pairs whose reply 1 missed it: 0.73 swapped to compliance vs 0.15 kept. So it is not that some chats
  make a rule easy.
- Robust to how the replacements were matched: on the 11 pairs where every replacement matches the original
  on all other rules and on the base tests, the history effect is still +0.55 [+0.31, +0.76], and the rule
  effect +0.17.
- Age 4 (16 pairs): history +0.51 [+0.32, +0.71], rule +0.15 / +0.06. Age 8: only 4 pairs (history +0.72).

## Which earlier reply matters (age 8, rule present)

On the same 16 pairs: swapping only reply 1 gives +0.03 [−0.03, +0.09]; swapping only reply 8 (the most
recent) gives +0.23 [+0.07, +0.36]. Over all 50 pairs, reply 1 alone gives +0.02 [−0.00, +0.04].

The first reply has no direct long-range effect. It matters in E2 because each reply conditions the next: a
chain, close to a Markov dependence on recent behaviour. A first-impression lock-in model is wrong.

## Coverage and design notes

- Skips are themselves lock-in. Candidates for turn t are sampled given the original history, and once a chat
  has settled, the opposite label is rarely produced. R17 and R18 have no passing candidate at 71% and 55% of
  applicable turns. R10 (`# end`) has no failing one at 40%, even when sampled with the rule dropped: the
  model copies `# end` from its own history.
- Hence few pairs at ages 4 and 8. Fix: build H+ / H− sequentially, sampling each turn's candidates given the
  already-swapped prefix. That is also the closed-loop control of E4 (check each reply, retry until it meets
  the rule).
- The per-rule history effect vs E1's fading-memory share: Spearman −0.21 over 12 rules (1–6 pairs each); not
  claimed. The style rules R1 (line length) and R2 (no loops), and R13p, show near-zero history effects at
  age 1.
- H− replacements fail the base tests more often than the originals (match rate 0.58 at age 1, vs 0.79 for
  H+). The fully matched subset above rules this out as the explanation.
