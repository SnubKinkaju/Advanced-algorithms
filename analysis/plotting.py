"""Shared helpers for the figures of the report: style, sizes, one look per method, saving.

One rule for every figure: a point is drawn only where a value was measured.
- measured(): values measured at a few settings (the sizes of Q1, the levels of a factor in Q3).
  The line joins the measurements and small points show where they are.
- curve(): curves that are not a list of measurements (performance profiles, cumulative
  curves, trajectories). Line only.
"""

import logging
import re
from pathlib import Path

import matplotlib.pyplot as plt

# fontTools prints harmless timestamp messages when it embeds the TrueType fonts.
logging.getLogger("fontTools").setLevel(logging.ERROR)

STYLE = Path(__file__).with_name("style.mplstyle")
FIGURES = Path(__file__).resolve().parents[1] / "results" / "figures"
QUESTIONS = ("exact-methods", "heuristics", "instance-types", "learning", "cameras")

TEXT_WIDTH = 6.46  # inches, width of the text in the report
FULL = (TEXT_WIDTH, 2.8)
HALF = (TEXT_WIDTH / 2 - 0.1, 2.4)  # two figures side by side

# Same colour and label for a method in every figure, and the same order in every legend.
# Colours come from the petroff10 cycle. Labels use the terms of the report.
METHODS = {
    "brute_force": ("#717581", "Brute force"),
    "dp_bottom_up": ("#832db6", "DP, bottom-up"),
    "dp_memoized": ("#a96b59", "DP, memoized"),
    "branch_and_bound": ("#3f90da", "B&B v1"),
    "branch_and_bound_v2": ("#bd1f01", "B&B v2"),
    "greedy": ("#94a4a2", "Greedy"),
    "greedy_random": ("#b9ac70", "Greedy, random ties"),
    "greedy_clean": ("#e76300", "Greedy, redundant subsets removed"),
    "rwls": ("#ffa90e", "RWLS"),
    "simulated_annealing": ("#92dadd", "Simulated annealing"),
    "highs": ("#000000", "HiGHS"),
}

POINT = {"marker": "o", "markersize": 3.5, "markeredgewidth": 0}


def use_style() -> None:
    plt.style.use(STYLE)


def ordered(methods) -> list[str]:
    """The given methods, in the order of METHODS, so that every legend has the same order."""
    return [m for m in METHODS if m in set(methods)]


HALL_LABELS = {"camera_small": "8-point hall", "camera_large": "96-point hall",
               "camera_fov_small": "small hall", "camera_fov_medium": "medium hall",
               "camera_fov_large": "large hall"}


def instance_label(name: str) -> str:
    """The name of an instance in the report: E1, CLR10, CYC6, STS27 or a hall name.

    The files use other names (scpe1, scpclr10, scpcyc06, sts27, camera_fov_small); the report
    uses one name per instance, the one of the project description.
    """
    match = re.fullmatch(r"scp(e|clr|cyc)0*(\d+)", name)
    if match:
        return f"{match.group(1).upper()}{int(match.group(2))}"
    match = re.fullmatch(r"sts(\d+)", name)
    if match:
        return f"STS{match.group(1)}"
    return HALL_LABELS.get(name, name)


def measured(ax, x, y, method: str, yerr=None):
    """Values measured at a few settings: line, points, and error bars if given."""
    color, label = METHODS[method]
    if yerr is None:
        return ax.plot(x, y, color=color, label=label, **POINT)
    return ax.errorbar(x, y, yerr=yerr, color=color, label=label, **POINT)


def curve(ax, x, y, method: str, **kwargs):
    """A curve that is not a list of measurements: line only. kwargs go to ax.plot (e.g. drawstyle)."""
    color, label = METHODS[method]
    return ax.plot(x, y, color=color, label=label, **kwargs)


def legend_above(fig, ax) -> None:
    """One legend above the panels, so that it never hides data."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=min(len(labels), 4))


def save(fig, question: str, name: str) -> Path:
    """Write results/figures/<question>/<name>.pdf and close the figure."""
    if question not in QUESTIONS:
        raise ValueError(f"unknown question folder {question!r}, expected one of {QUESTIONS}")
    folder = FIGURES / question
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.pdf"
    # No creation date, so that the same data give the same file and Git sees no change.
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)
    return path
