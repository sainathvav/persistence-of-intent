"""Slide-sized versions of figures 1, 4 and 8 (figures/slides/), for slides/hybrid_intent_drift_talk.tex.

Reuses the plotting code of plot_persistence.py and plot_push.py on a smaller canvas, so that fonts keep their
point size on a 16:9 slide. Long figure captions (fig.text) are dropped: the slides explain them.

Usage: uv run --with matplotlib python scripts/plot_slides.py [runs_v7 dir] [push run dir]
"""

import sys
from pathlib import Path

import matplotlib.axes
import matplotlib.figure
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
import plot_persistence as pp
import plot_push as ppu

OUT = Path("figures/slides")
SIZE = {"fig1_natural_persistence": (6.6, 2.5), "fig4_tradeoff": (4.0, 3.0), "fig8_push_activations": (6.6, 2.4)}
_state = {"size": None, "legend": None}
_subplots, _legend, _xlabel = plt.subplots, matplotlib.axes.Axes.legend, matplotlib.axes.Axes.set_xlabel
SHORT_LABEL = {"earlier replies in the chat (age; the probe is reply age + 1)": "age k (earlier replies in the chat)"}


def subplots(*args, **kw):
    if _state["size"]:
        kw["figsize"] = _state["size"]
    return _subplots(*args, **kw)


def legend(self, *args, **kw):
    if _state["legend"]:
        kw.update(_state["legend"])
    return _legend(self, *args, **kw)


def set_xlabel(self, label, *args, **kw):
    return _xlabel(self, SHORT_LABEL.get(label, label), *args, **kw)


def main(runs: Path, push: Path) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.subplots = subplots
    matplotlib.axes.Axes.legend = legend
    matplotlib.axes.Axes.set_xlabel = set_xlabel
    matplotlib.figure.Figure.text = lambda self, *a, **k: None  # drop figure-level captions
    plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "lines.markersize": 4, "lines.linewidth": 1.4})

    _state.update(size=SIZE["fig1_natural_persistence"], legend={"fontsize": 6.5, "loc": "lower left"})
    pp.fig1(runs, OUT)
    _state.update(size=SIZE["fig4_tradeoff"], legend=None)
    pp.fig4(pp.loop_rows(runs), OUT)
    _state.update(size=SIZE["fig8_push_activations"],
                  legend={"fontsize": 6.5, "ncol": 2, "loc": "upper left", "bbox_to_anchor": (0.0, -0.25)})
    ppu.fig8(ppu.pr.rows(push / "push.jsonl"), OUT)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/runs_v7/hybrid_intent_drift_runs"),
         Path(sys.argv[2]) if len(sys.argv) > 2 else Path("runs/runs_v8/hybrid_intent_drift_runs/push_Qwen3.5-2B_user_f0"))
