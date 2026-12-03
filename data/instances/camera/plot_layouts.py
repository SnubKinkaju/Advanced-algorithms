"""Draw the two input layouts from their coordinates for the Q5 handoff."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle

HERE = Path(__file__).resolve().parent
# Support the documented direct invocation as well as importing the module.
if __name__ == "__main__" and not __package__:
    import sys

    sys.path.insert(0, str(HERE.parents[2]))

from analysis.plotting import TEXT_WIDTH, legend_above, use_style


def draw(case, width, height, selected=(), output=None):
    with (HERE / f"{case}-layout.csv").open(newline="") as stream:
        sites = {r["id"]: (float(r["x_m"]), float(r["y_m"])) for r in csv.DictReader(stream)}

    use_style()
    # Use the report width and leave room for the legend above a true-scale floor plan.
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, TEXT_WIDTH * height / width + 0.8))
    ax.set(xlim=(0, width), ylim=(0, height), aspect="equal", xlabel="x (m)", ylabel="y (m)")
    ax.set_xticks(range(0, width + 1, 2))
    ax.set_yticks(range(0, height + 1, 2))

    for position in selected:
        ax.add_patch(Circle(sites[position], 3, fill=False, edgecolor="C0",
                            linestyle="--", zorder=1))

    points = [label for label in sites if label.startswith("P")]
    candidates = [label for label in sites if label.startswith("C") and label not in selected]
    for labels, name, marker, color, filled in (
        (points, "Monitored point", "o", "C4", True),
        (candidates, "Candidate site", "s", "C2", False),
        (selected, "Selected camera", "s", "C0", True),
    ):
        if not labels:
            continue
        xs, ys = zip(*(sites[label] for label in labels))
        ax.plot(xs, ys, linestyle="none", marker=marker, color=color,
                markerfacecolor=color if filled else "none", label=name, zorder=3)
        if case == "camera_small":
            for label in labels:
                offset = (0, 5) if label.startswith("P") else (0, -11)
                ax.annotate(label, sites[label], xytext=offset, textcoords="offset points",
                            ha="center", color=color, fontsize=plt.rcParams["xtick.labelsize"])

    legend_above(fig, ax)
    path = Path(output) if output is not None else HERE / f"{case}-plan.png"
    metadata = {"CreationDate": None} if path.suffix == ".pdf" else None
    fig.savefig(path, dpi=150, metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    draw("camera_small", 16, 8, selected=("C1", "C4", "C6"))
    draw("camera_large", 24, 16)
