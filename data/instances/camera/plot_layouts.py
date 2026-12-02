"""Draw the two input layouts from their coordinates for the Q5 handoff."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

HERE = Path(__file__).resolve().parent
INK = "#263646"
CAMERA = "#a74b2c"
SELECTED = "#086d71"


def draw(case, width, height, selected=(), output=None):
    with (HERE / f"{case}-layout.csv").open(newline="") as stream:
        sites = {r["id"]: (float(r["x_m"]), float(r["y_m"])) for r in csv.DictReader(stream)}

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.set(xlim=(0, width), ylim=(0, height), aspect="equal", xlabel="x (m)", ylabel="y (m)")
    ax.set_xticks(range(0, width + 1, 2))
    ax.set_yticks(range(0, height + 1, 2))
    ax.tick_params(length=0, labelcolor=INK, labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(color="#e6eaed", linewidth=0.6)
    for position in selected:
        ax.add_patch(Circle(sites[position], 3, facecolor="#e2f2ef", edgecolor=SELECTED,
                            linestyle="--", linewidth=1.1, zorder=1))

    for label, (x, y) in sites.items():
        is_point = label.startswith("P")
        color = INK if is_point else SELECTED if label in selected else CAMERA
        marker = "o" if is_point else "s"
        ax.plot(x, y, marker=marker, markersize=4 if is_point else 7,
                markeredgecolor=color, markerfacecolor=color if is_point or label in selected else "none",
                zorder=4 if is_point else 3)
        if case == "camera_small":
            offset = (0, 7) if is_point else (0, -14)
            ax.annotate(label, (x, y), xytext=offset, textcoords="offset points",
                        ha="center", color=color, fontsize=9, zorder=5)

    legend = [Line2D([], [], linestyle="", marker="o", color=INK, label="Monitored point"),
              Line2D([], [], linestyle="", marker="s", markeredgecolor=CAMERA,
                     markerfacecolor="none", label="Candidate site")]
    if selected:
        legend.append(Line2D([], [], linestyle="", marker="s", color=SELECTED, label="Selected camera"))
    fig.legend(handles=legend, loc="outside lower center", ncols=len(legend), frameon=False)
    path = Path(output) if output is not None else HERE / f"{case}-plan.png"
    metadata = {"CreationDate": None} if path.suffix == ".pdf" else None
    fig.savefig(path, dpi=150, bbox_inches="tight", metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    draw("camera_small", 16, 8, selected=("C1", "C4", "C6"))
    draw("camera_large", 24, 16)
