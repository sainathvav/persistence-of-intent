# Google Slides deck

`hybrid_intent_drift_talk.pptx`: 14 main slides and 23 appendix slides, with speaker notes on every slide.
It runs through runs_v11. The longer Beamer version is in `slides/`.

**The Google Slides team deck "Persistence of intent" is now the master** (these slides at 10 × 5.625 in, plus the
Gravitational Intent slides). On 2026-12-01/02 it was edited in place, and this .pptx and
`build_deck.js` were not updated to match. The edits:
- short titles, with the old one-sentence titles as a grey subtitle line;
- no section tracker;
- slide numbers as n/total;
- small footers restated at 14 pt or dropped;
- new layouts for slides 2, 6 and 7 (slide 7 now splits closed loop into "at turn 1" and "every turn");
- an Appendix divider slide.

`figures/f05_decay.png` no longer has the filler curves. It replaces the slide 5 image by hand, because Google
Slides only inserts images from a public URL.

**Open it in Google Slides:** upload the file to Google Drive, then right-click it and choose *Open with → Google
Slides*. Text, shapes and tables stay editable; figures come in as images. The fonts are Inter, plus Courier New
for code, and Google Slides has both.

**Rebuild:**
```bash
uv run --no-project --with matplotlib python deck/make_figures.py   # figures -> deck/figures (reads runs/runs_v11)
cd deck && npm install && NODE_PATH=$PWD/node_modules node build_deck.js
```
- Main-slide figures come from `make_figures.py`, drawn at their slide size in one palette:
  - no control grey, checking every turn blue, fixing the start aqua;
  - the recommended start + defend orange, fading memory violet.
- Appendix figures 7, 8, 11 and the top-up trade-off are reused from `figures/`.
- `build_deck.js` lays out every slide. Set `PPTX_SKILL` to apply the theme colours.
