"""Draw the layouts of the camera halls from their coordinates for the Q5 handoff."""

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Wedge

HERE = Path(__file__).resolve().parent
# Support the documented direct invocation as well as importing the module.
if __name__ == "__main__" and not __package__:
    import sys

    sys.path.insert(0, str(HERE.parents[2]))
    sys.path.insert(0, str(HERE.parents[2] / "src"))

from analysis.plotting import TEXT_WIDTH, legend_above, use_style


def draw(case, width, height, selected=(), output=None):
    with (HERE / f"{case}-layout.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    sites = {r["id"]: (float(r["x_m"]), float(r["y_m"])) for r in rows}
    # Generated halls (setcover.camera) have oriented cameras and stands; the others do not.
    axes = {r["id"]: float(r["angle_deg"]) for r in rows if r.get("angle_deg")}
    stands, spec_path = [], HERE / f"{case}-spec.json"
    if spec_path.exists():
        spec = json.loads(spec_path.read_text())
        reach, fov = spec["floor_range_m"], spec["fov_deg"]
        with (HERE / f"{case}-stands.csv").open(newline="") as stream:
            stands = [tuple(map(float, r.values())) for r in csv.DictReader(stream)]

    use_style()
    # Use the report width and leave room for the legend above a true-scale floor plan.
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, TEXT_WIDTH * height / width + 0.8))
    ax.set(xlim=(0, width), ylim=(0, height), aspect="equal", xlabel="x (m)", ylabel="y (m)")
    tick = 2 if width <= 24 else 4
    ax.set_xticks(range(0, int(width) + 1, tick))
    ax.set_yticks(range(0, int(height) + 1, tick))

    for i, (x0, y0, x1, y1) in enumerate(stands):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="0.75", edgecolor="none",
                               zorder=2, label="Exhibit stand" if i == 0 else None))
    for position in selected:
        if position in axes:
            # Nominal field of view only: the parts hidden by stands are not drawn.
            axis = axes[position]
            ax.add_patch(Wedge(sites[position], reach, axis - fov / 2, axis + fov / 2, fill=False,
                               edgecolor="C0", linestyle="--", zorder=1))
        else:
            ax.add_patch(Circle(sites[position], 3, fill=False, edgecolor="C0",
                                linestyle="--", zorder=1))

    points = [label for label in sites if label.startswith("P")]
    mounts = Counter(sites[label] for label in selected)
    candidates = [label for label in sites if label.startswith("C") and sites[label] not in mounts]
    size = 2 if len(sites) > 300 else None
    highlight = bool(axes and selected)
    for labels, name, marker, color, options in (
        (points, "Monitored point", "o", "C4", {}),
        (candidates, "Candidate site", "s", "C2", {"markerfacecolor": "none", "alpha": 0.4 if highlight else 1}),
        (selected, "Selected camera", "s", "C0", {"markersize": 5, "markeredgecolor": "white",
                                                  "markeredgewidth": 0.6, "clip_on": False} if highlight else {}),
    ):
        if not labels:
            continue
        # Several oriented cameras can share one mount: draw each position once.
        xs, ys = zip(*dict.fromkeys(sites[label] for label in labels))
        options.setdefault("markersize", size)
        ax.plot(xs, ys, linestyle="none", marker=marker, color=color, label=name, zorder=3, **options)
        if case == "camera_small":
            for label in labels:
                offset = (0, 5) if label.startswith("P") else (0, -11)
                ax.annotate(label, sites[label], xytext=offset, textcoords="offset points",
                            ha="center", color=color, fontsize=plt.rcParams["xtick.labelsize"])

    for (x, y), count in mounts.items():
        if count > 1:
            ax.annotate(rf"$\times {count}$", (x, y), xytext=(7, 1.5), textcoords="offset points",
                        va="center", color="#184a80", fontsize=9, bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
                        zorder=5)

    legend_above(fig, ax)
    path = Path(output) if output is not None else HERE / f"{case}-plan.png"
    metadata = {"CreationDate": None} if path.suffix == ".pdf" else None
    fig.savefig(path, dpi=150, metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    from setcover.camera import SPECS

    draw("camera_small", 16, 8, selected=("C1", "C4", "C6"))
    draw("camera_large", 24, 16)
    for spec in SPECS:
        draw(spec.name, spec.width, spec.height)
