# Final report (CS 269, Fall 2026)

`main.pdf` is the current draft. Sections are in `sections/`, references in `refs.bib`.

Build:

    cd report && latexmk -pdf main.tex

Figures (`figures/*.pdf`, `*.png`) are drawn by `make_figures.py` from the repository root:

    uv run --no-project --with matplotlib python report/make_figures.py

The script reads the per-turn logs of runs_v11 (`runs/runs_v11/hybrid_intent_drift_runs/*/turns.jsonl`), which are
kept out of git; every other number is copied from the committed run summaries. The figures are committed, so the
report builds without them.

Status: every section is written, and `\repourl` in `main.tex` points at the public repository
(github.com/sainathvav/persistence-of-intent). The distribution of work still needs the team's agreement.
