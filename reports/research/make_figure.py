"""Rebuild the research report's figure from the published primary-split tables."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
INK = "#172f3b"
MUTED = "#415964"
MODELS = {
    "none": ("Difference in means", "#273d49", "D"),
    "ridge_logit": ("Regularized regression", "#9d4c17", "s"),
    "boosting": ("Boosted trees", "#08696c", "o"),
}
SAMPLES = {"NSW": "Experiment", "CPS1": "CPS", "PSID1": "PSID"}
CONTRASTS = {
    "CPS1-NSW": "CPS − experiment",
    "PSID1-NSW": "PSID − experiment",
    "PSID1-CPS1": "PSID − CPS",
}


def read_table(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def panel(fig, title_y, bottom, height, title, subtitle, headers, rows, limits):
    """Draw labeled intervals with an aligned column of rounded point estimates."""
    fig.text(0.035, title_y, title, size=17, weight="bold", color=INK)
    fig.text(0.035, title_y - 0.035, subtitle, size=10, color=MUTED)
    ax = fig.add_axes((0.45, bottom, 0.408, height))
    ax.set_xlim(-3400, 5100)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xticks([-2000, 0, 2000, 4000])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(axis="x", colors=MUTED, labelsize=9, length=0, pad=5)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#e1e7e9", linewidth=0.8)
    ax.axvline(0, color="#516771", linewidth=1.1, linestyle=(0, (3, 2)))
    ax.set_xlabel("1982 US dollars", color=MUTED, size=9, labelpad=5)

    for x, label, align in zip((0.035, 0.262, 0.966), headers, ("left", "left", "right")):
        fig.text(x, bottom + height + 0.008, label, ha=align, color=MUTED, size=9, weight="bold")
    for i, (label, row) in enumerate(rows):
        model, color, marker = MODELS[row["learner"]]
        point = float(row["estimate"])
        low, high = (float(row[key]) for key in limits)
        ax.hlines(i, low, high, color=color, linewidth=1.8)
        ax.vlines([low, high], i - 0.10, i + 0.10, color=color, linewidth=1.4)
        ax.plot(point, i, marker=marker, markersize=6.9, color=color,
                markeredgecolor="white", markeredgewidth=0.7)
        y = bottom + height * (1 - (i + 0.5) / len(rows))
        value = f"{point:+,.0f}" if limits[0].startswith("simul_") else f"{point:,.0f}"
        fig.text(0.035, y, label, va="center", size=11, color=INK)
        fig.text(0.262, y, model, va="center", size=10, color=MUTED)
        fig.text(0.966, y, value.replace("-", "−"), ha="right", va="center",
                 size=11, color=INK, weight="bold")


def make_figure():
    cases = read_table(REPORTS / "psid/comparison.csv")
    effects = [
        (SAMPLES[r["sample"]], r) for r in cases
        if r["method"] in {"Experimental benchmark", "DR ATT"}
    ]
    primary = {
        (r["contrast"], r["learner"]): r for r in read_table(REPORTS / "gaps/contrasts.csv")
        if r["is_primary"] == "True"
    }
    gaps = [(label, primary[key, model]) for key, label in CONTRASTS.items()
            for model in ("ridge_logit", "boosting")]
    fig = plt.figure(figsize=(9.4, 7.4), facecolor="white")
    panel(fig, 0.945, 0.604, 0.233, "Estimated gains in 1978 earnings",
          "Pointwise 95% confidence intervals for the experimental and adjusted survey estimates.",
          ("Comparison group", "Method", "Gain ($)"), effects, ("ci95_low", "ci95_high"))
    panel(fig, 0.452, 0.065, 0.276, "Differences between estimates",
          "Simultaneous 95% confidence intervals for six paired gaps. A positive gap means the first estimate is larger.",
          ("First minus second", "Method", "Gap ($)"), gaps, ("simul_ci95_low", "simul_ci95_high"))
    return fig


if __name__ == "__main__":
    matplotlib.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "nsw-research-synthesis"})
    figure = make_figure()
    figure.savefig(HERE / "earnings-comparisons.svg", metadata={
        "Date": None,
        "Title": "Estimated training gains and paired differences in 1978 earnings",
        "Description": "CPS boosted trees estimate a gain of $1,797 and the experiment estimates $1,794. "
                       "All six simultaneous intervals for paired differences include zero. Units are 1982 US dollars.",
    })
    plt.close(figure)
