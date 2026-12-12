"""Q5: tables and figures of the camera placement results for the report.

Reads the Q5 runs, checks every placement against its hall, then writes the summary tables,
the best placement of each hall, the time-to-reference curves and the ranks compared with Q3.

Usage: python analysis/cameras.py [--batch DIR] [--references FILE]
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # so that "python analysis/cameras.py" finds the data folder
    sys.path.insert(0, str(ROOT))

from setcover.camera import SPECS, crosses, floor_range  # noqa: E402
from setcover.io import read_instance  # noqa: E402
from setcover.results import (EXACT, HEURISTIC, check_covers, check_solutions,  # noqa: E402
                              counts_in_success_rate, gap, gap_lb, is_success, method_kind,
                              per_instance, reaches_reference,
                              read_manifest, read_references, read_runs, read_solutions,
                              time_to_reference, usable_cover, z_ref)

RAW = ROOT / "results/raw"
MANIFEST = ROOT / "data/instances/manifest.csv"
EXPERIMENT = "Q5"

# Floor size in metres of each hall, in the order of the report: the two hand-made halls, then
# the three halls of setcover.camera.
HALLS = {"camera_small": (16, 8), "camera_large": (24, 16), **{s.name: (s.width, s.height) for s in SPECS}}
FOV_HALLS = tuple(s.name for s in SPECS)   # the halls where the methods can be compared
METHODS = EXACT + HEURISTIC          # order of the rows in every table
ORDERS = ("file", "shuffles")
SIMILAR_RATIO = 2                    # settings of Q3-C similar to the generated halls: m = 2n ...
SIMILAR_MIN_P = 0.05                 # ... and p >= 0.05
DISK_RADIUS = 3.0                    # metres, range of a camera in the two hand-made halls (README)
TOLERANCE = 1e-9                     # a point exactly on the limit is seen, as in the generator
TABLE_LABELS = {   # short labels, explained in the captions
    "brute_force": "Brute force", "dp_bottom_up": "DP bottom-up", "dp_memoized": "DP memoized",
    "branch_and_bound": "B\\&B v1", "branch_and_bound_v2": "B\\&B v2", "greedy": "Greedy",
    "greedy_random": "Greedy (random)", "greedy_clean": "Greedy (clean)", "rwls": "RWLS",
    "simulated_annealing": "SA",
}


# Reading

def visible_points(hall: str, layout: Path) -> list[set[int]]:
    """Recompute from the coordinates of the hall the points that each candidate camera sees.

    Hand-made halls: a camera sees the points within DISK_RADIUS metres. Generated halls: the
    three tests of setcover.camera (range on the floor, field of view, no stand on the segment).
    Points are numbered from 0 in the order of the layout file (P1 is element 0), cameras too.
    """
    rows = list(csv.DictReader(layout.open(encoding="utf-8")))
    points = [(float(r["x_m"]), float(r["y_m"])) for r in rows if r["id"].startswith("P")]
    cameras = [r for r in rows if r["id"].startswith("C")]
    spec = next((s for s in SPECS if s.name == hall), None)
    if spec is None:
        return [{i for i, p in enumerate(points) if math.dist(p, (float(c["x_m"]), float(c["y_m"])))
                 <= DISK_RADIUS + TOLERANCE} for c in cameras]
    stands_file = layout.with_name(f"{hall}-stands.csv")
    stands = [tuple(map(float, r.values())) for r in csv.DictReader(stands_file.open(encoding="utf-8"))]
    reach, half = floor_range(spec), math.radians(spec.fov_deg) / 2
    seen = []
    for c in cameras:
        mount, axis = (float(c["x_m"]), float(c["y_m"])), math.radians(float(c["angle_deg"]))
        seen.append({i for i, p in enumerate(points)
                     if math.dist(p, mount) <= reach
                     and abs((math.atan2(p[1] - mount[1], p[0] - mount[0]) - axis + math.pi)
                             % (2 * math.pi) - math.pi) <= half + TOLERANCE
                     and not any(crosses(mount, p, b) for b in stands)})
    return seen


def check_halls_against_coordinates(files: dict[str, Path]) -> None:
    """Check that the file of each hall is the hall: camera C(j+1) of the layout sees exactly the
    points of subset j of the file. A cover of the file is then a placement that watches every
    point of the hall (protocol, Q5: every placement is checked against the coordinates)."""
    for hall, path in files.items():
        layout = path.with_name(f"{hall}-layout.csv")
        instance = read_instance(path)
        seen = visible_points(hall, layout)
        if len(seen) != instance.m:
            raise ValueError(f"{hall}: {len(seen)} cameras in the layout, {instance.m} subsets in the file")
        for j, (points, subset) in enumerate(zip(seen, instance.sets)):
            if points != set(subset):
                raise ValueError(f"{hall}: camera C{j + 1} sees {len(points)} points by its coordinates, "
                                 f"but subset {j} of the file has {len(subset)}")

def read_batch(batch: Path, references: Path):
    """The runs of Q5, their solution lines and the reference values, all checked.

    Every cover is checked against the file of its hall, read from the manifest, after a check
    that this file matches the coordinates of the hall. The selected
    indices are in the order of the file for every run (contract, section 2), so they are used
    as they are, for the check and for the figures.
    """
    runs = read_runs([batch / "q5.csv"])
    if not runs:
        raise ValueError("q5.csv contains no run")
    for run in runs:
        if run["experiment"] != EXPERIMENT or run["instance"] not in HALLS:
            raise ValueError(f"{run['run_id']}: not a run of Q5 ({run['experiment']}, {run['instance']})")
        if run["method"] not in METHODS:
            raise ValueError(f"{run['run_id']}: {run['method']} is not a method of Q5")
    solutions = read_solutions([batch / "q5-solutions.jsonl"])
    check_solutions(runs, solutions)
    manifest = read_manifest(MANIFEST)
    missing = [name for name in HALLS if name not in manifest]
    if missing:
        raise ValueError(f"halls missing from the manifest: {missing}")
    files = {name: ROOT / manifest[name]["file"] for name in HALLS}
    check_halls_against_coordinates(files)
    check_covers(runs, solutions, files)
    refs = read_references(references)
    check_against_references(runs, refs)
    return runs, solutions, refs


def check_against_references(runs: list[dict], refs: dict) -> None:
    """Stop when a run and the reference file cannot both be right: a cover below the LP bound or
    below a proved optimum, a proof of another value than a proved optimum, or a proof above a
    best known value, which is the size of a cover that exists. A cover or a proof below a best
    known value is a result (protocol, "Better than the reference"): its gap is negative."""
    for run in runs:
        if run["run_status"] != "ok" or run["size"] is None:
            continue
        name, size, rid = run["instance"], run["size"], run["run_id"]
        reference, ref = z_ref(refs, name), refs[name]
        if size < ref.lb:
            raise ValueError(f"{rid}: cover of {size} below the LP bound {ref.lb}")
        if ref.kind == "optimal" and size < reference:
            raise ValueError(f"{rid}: cover of {size} below the optimum {reference}")
        if run["status"] == "optimal":
            if ref.kind == "optimal" and size != reference:
                raise ValueError(f"{rid}: proves {size}, but the optimum is {reference}")
            if ref.kind == "best_known" and size > reference:
                raise ValueError(f"{rid}: proves {size}, but a cover of {reference} is known")


# One row per hall, method and order

def _percent(value):
    return None if value is None else 100 * value


def _mean(values):
    """Mean of the values that are given; None if the method records none."""
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def order_of(run: dict) -> str:
    return "file" if run["shuffle"] == 0 else "shuffles"


def shuffle_label(shuffles) -> str:
    """0, 1, or 1-10: the shuffles a row is made of."""
    low, high = min(shuffles), max(shuffles)
    return str(low) if low == high else f"{low}-{high}"


def summarize(runs: list[dict], solutions: dict, refs: dict) -> list[dict]:
    """Aggregate the runs per hall, method and order (file order or shuffles)."""
    rows = []
    for order in ORDERS:
        part = [r for r in runs if order_of(r) == order]
        groups = defaultdict(list)
        for run in part:
            groups[run["method"], run["instance"]].append(run)
        # per_instance applies the rules of the contract: only usable covers, one budget per group,
        # and never the file order with the shuffles.
        sizes = per_instance(part, lambda r: r["size"])
        times = per_instance(part, lambda r: r["time"])
        for (_, method, hall), value in sizes.items():
            group = groups[method, hall]
            reference, bound = z_ref(refs, hall), refs[hall].lb
            covers = sorted(r["size"] for r in group if usable_cover(r))
            hits = [r for r in group if reaches_reference(r, reference)]
            hit_times = [time_to_reference(r, solutions.get(r["run_id"]), reference) for r in hits]
            exact = method_kind(method) == "exact"
            rows.append({
                "instance": hall, "n": group[0]["n"], "m": group[0]["m"],
                "method": method, "kind": method_kind(method), "order": order,
                "shuffles": shuffle_label({r["shuffle"] for r in group}),
                "budget_s": group[0]["time_limit"],
                # attempted: the runs that were made (a not_run row is neither a success nor a
                # failure); covers: the runs with a usable cover, the ones the sizes and times use.
                "runs": value.n_runs, "attempted": sum(counts_in_success_rate(r) for r in group),
                "covers": value.n_used,
                "not_run": sum(r["run_status"] == "not_run" for r in group),
                "crashed": sum(r["run_status"] == "crash" for r in group),
                "killed": sum(r["run_status"] == "killed" for r in group),
                "overruns": value.n_overruns,
                "proved": sum(is_success(r) for r in group) if exact else None,
                "best_size": covers[0] if covers else None,
                "median_size": float(median(covers)) if covers else None,
                "worst_size": covers[-1] if covers else None,
                "mean_size": value.mean,
                "mean_time_s": times[EXPERIMENT, method, hall].mean,
                # When the returned cover was found, and the search effort of the exact methods.
                "mean_best_time_s": _mean([r["best_time"] for r in group if usable_cover(r)]),
                "mean_nodes": _mean([r["nodes"] for r in group if usable_cover(r)]),
                "hits": len(hits), "mean_hit_time_s": mean(hit_times) if hit_times else None,
                "reference": reference, "reference_type": refs[hall].kind, "lp_bound": bound,
                "gap_pct": _percent(gap(value.mean, reference)),
                "lp_gap_pct": _percent(gap_lb(value.mean, bound)),
            })
    halls = list(HALLS)
    rows.sort(key=lambda r: (halls.index(r["instance"]), METHODS.index(r["method"]), ORDERS.index(r["order"])))
    return rows


def best_placements(runs: list[dict], solutions: dict) -> dict[str, dict]:
    """The smallest usable cover of each hall, over all methods and orders; ties: smallest run_id."""
    best = {}
    for run in sorted(runs, key=lambda r: r["run_id"]):
        if not usable_cover(run):
            continue
        hall = run["instance"]
        if hall not in best or run["size"] < best[hall]["size"]:
            best[hall] = {"instance": hall, "run_id": run["run_id"], "method": run["method"],
                          "shuffle": run["shuffle"], "size": run["size"],
                          "selected": sorted(solutions[run["run_id"]]["selected"])}
    return best


def reach_curves(runs: list[dict], solutions: dict, refs: dict) -> dict[str, dict[str, dict]]:
    """{hall: {heuristic: {"times", "runs", "budget"}}} on the shuffles of the generated halls.

    times: the sorted times at which the runs reached z_ref. runs: every run that was made, so
    that a run that never reaches z_ref stays in the denominator (statistical plan of the
    protocol, time to reach the reference value)."""
    curves = defaultdict(dict)
    for run in runs:
        if (run["instance"] not in FOV_HALLS or run["method"] not in HEURISTIC or run["shuffle"] == 0
                or not counts_in_success_rate(run)):
            continue
        entry = curves[run["instance"]].setdefault(run["method"], {"times": [], "runs": 0,
                                                                   "budget": run["time_limit"]})
        entry["runs"] += 1
        t = time_to_reference(run, solutions.get(run["run_id"]), z_ref(refs, run["instance"]))
        if t is not None:
            entry["times"].append(t)
    for hall in curves.values():
        for entry in hall.values():
            entry["times"].sort()
    return dict(curves)


# Ranking of the heuristics, compared with Q3-C

def average_ranks(values: dict[str, float]) -> dict[str, float]:
    """Rank 1 for the smallest value; tied values share the mean of their ranks."""
    ordered = sorted(values, key=values.get)
    ranks, i = {}, 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and values[ordered[j + 1]] == values[ordered[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[ordered[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def rank_row(group: str, sizes: dict[str, dict[str, float]]) -> dict:
    """Mean rank of each heuristic over the instances of sizes ({instance: {method: mean size}}).

    An instance where a heuristic has no usable cover is left out (rule "No cover" of the
    protocol), and counted in left_out."""
    complete = [v for v in sizes.values() if all(m in v for m in HEURISTIC)]
    ranks = [average_ranks({m: v[m] for m in HEURISTIC}) for v in complete]
    row = {"group": group, "instances": len(complete), "left_out": len(sizes) - len(complete)}
    for method in HEURISTIC:
        row[method] = mean(r[method] for r in ranks) if ranks else None
    return row


def q3c_sizes(batch: Path) -> dict[str, dict[str, float]] | None:
    """{instance: {heuristic: mean size}} on the instances of Q3-C, None without q3c.csv."""
    path = batch / "q3c.csv"
    if not path.exists():
        return None
    runs = read_runs([path])
    for run in runs:
        if run["experiment"] != "Q3-C" or run["method"] not in HEURISTIC:
            raise ValueError(f"{run['run_id']}: not a run of a heuristic in Q3-C")
    sizes = defaultdict(dict)
    for (_, method, instance), value in per_instance(runs, lambda r: r["size"]).items():
        entry = sizes[instance]  # created even without a usable cover, so that it counts as left out
        if value.mean is not None:
            entry[method] = value.mean
    return sizes


def similar_to_halls(entry: dict) -> bool:
    """Settings of Q3-C close to the generated halls: m/n = 2 and p >= 0.05."""
    return entry["m"] == SIMILAR_RATIO * entry["n"] and entry["p"] >= SIMILAR_MIN_P


def compare_ranks(rows: list[dict], batch: Path) -> list[dict] | None:
    q3c = q3c_sizes(batch)
    if q3c is None:
        return None
    manifest = read_manifest(MANIFEST)
    unknown = [name for name in q3c if name not in manifest]
    if unknown:
        raise ValueError(f"instances of Q3-C missing from the manifest: {unknown[:3]}")
    halls = defaultdict(dict)
    for row in rows:
        if row["instance"] in FOV_HALLS and row["kind"] == "heuristic" and row["order"] == "shuffles" \
                and row["mean_size"] is not None:
            halls[row["instance"]][row["method"]] = row["mean_size"]
    similar = {name: v for name, v in q3c.items() if similar_to_halls(manifest[name])}
    out = [rank_row("Q3-C, all settings", q3c),
           rank_row(f"Q3-C, m/n = {SIMILAR_RATIO} and p >= {SIMILAR_MIN_P:g}", similar)]
    out += [rank_row(name, {name: halls.get(name, {})}) for name in FOV_HALLS]
    out.append(rank_row("Generated halls", {name: halls.get(name, {}) for name in FOV_HALLS}))
    return out


def analyze(batch: Path, references: Path) -> dict:
    runs, solutions, refs = read_batch(batch, references)
    rows = summarize(runs, solutions, refs)
    return {"rows": rows, "placements": best_placements(runs, solutions),
            "curves": reach_curves(runs, solutions, refs), "ranks": compare_ranks(rows, batch)}


# Output

def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _cell(value, precision: str) -> str:
    return "--" if value is None else format(value, precision)


def _two_decimals(value) -> str:
    """Rounded half up on the decimal value: a mean rank of 1.095 is printed 1.10, not 1.09."""
    if value is None:
        return "--"
    return str(Decimal(repr(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _seconds(value) -> str:
    """Seconds with two decimals; the hand-made halls are solved in microseconds."""
    if value is None:
        return "--"
    return "$<0.01$" if value < 0.005 else f"{value:.2f}"


def _number(value) -> str:
    """A median can end in .5 with an even number of runs; other values are integers."""
    return "--" if value is None else f"{value:g}"


def table_cells(row: dict) -> list[str]:
    """Method, order, covers, cameras, g, g_LB, time, hits, time to z_ref, proofs."""
    made = row["attempted"]   # the denominators leave the not_run rows out
    order = "file" if row["order"] == "file" else row["shuffles"].replace("-", "--")
    if row["covers"]:
        cameras = f'{_number(row["median_size"])} ({row["best_size"]}--{row["worst_size"]})'
    else:
        cameras = "--"
    proved = f'{row["proved"]}/{made}' if row["proved"] is not None else "--"
    return [TABLE_LABELS[row["method"]], order, f'{row["covers"]}/{made}', cameras,
            _cell(row["gap_pct"], ".1f"), _cell(row["lp_gap_pct"], ".1f"), _seconds(row["mean_time_s"]),
            f'{row["hits"]}/{made}', _seconds(row["mean_hit_time_s"]), proved]


def stopped_runs(group: list[dict]) -> str:
    """The sentence of the caption that reports the runs without a usable result (contract, section 7)."""
    counts = [(sum(r[key] for r in group), label) for key, label in (
        ("killed", "killed"), ("crashed", "crashed"), ("not_run", "not run"), ("overruns", "overruns"))]
    if not any(count for count, _ in counts):
        return "No run was killed, crashed, skipped or over its budget."
    return "Runs " + ", ".join(f"{label}: {count}" for count, label in counts) + "."


def write_tables(path: Path, rows: list[dict]) -> None:
    """One table per hall, in the order of HALLS."""
    out = []
    for hall in HALLS:
        group = [r for r in rows if r["instance"] == hall]
        if not group:
            continue
        info = group[0]
        kind = info["reference_type"].replace("_", " ")
        budgets = [f"{b:g}" for b in sorted({r["budget_s"] for r in group})]
        budgets = budgets[0] if len(budgets) == 1 else ", ".join(budgets[:-1]) + " and " + budgets[-1]
        name = hall.replace("_", r"\_")
        out += [
            f"% {hall}: written by analysis/cameras.py, do not edit by hand.",
            r"\begin{table}[H]",
            r"\centering",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{3.5pt}",
            r"\begin{tabular}{|l|c|c|c|r|r|r|c|r|c|}",
            r"\hline",
            r"\textbf{Method} & \textbf{Order} & \textbf{Covers} & \textbf{Cameras} & "
            r"$\boldsymbol{g}$ \textbf{(\%)} & $\boldsymbol{g_{\LB}}$ \textbf{(\%)} & \textbf{Time (s)} & "
            r"\textbf{Hits} & \textbf{To $\boldsymbol{\zref}$ (s)} & \textbf{Proved} \\",
            r"\hline",
            *(" & ".join(table_cells(row)) + r" \\" for row in group),
            r"\hline",
            r"\end{tabular}",
            rf"\caption{{Hall \texttt{{{name}}} ($n = {info['n']}$, $m = {info['m']}$), with reference value "
            rf"$\zref = {info['reference']}$ ({kind}), LP bound $\LB = {info['lp_bound']}$ and budgets {budgets}\,s. "
            r"Order is the file order, or the shuffles the runs used. Covers counts the runs with a usable cover, "
            r"out of the runs made. Cameras gives the median (minimum--maximum) over the usable covers. The gaps "
            r"$g$ and $g_{\LB}$ are those of the mean size. Time is the mean running time of the usable covers. "
            r"Hits counts the runs that reach $\zref$, and the next column gives their mean time to reach it. "
            r"Proved counts the runs of an exact method that prove the optimum. Greedy (random) breaks ties at "
            r"random, Greedy (clean) removes redundant subsets, and SA is simulated annealing. "
            rf"{stopped_runs(group)}}}",
            rf"\label{{tab:q5-{hall.removeprefix('camera_').replace('_', '-')}}}",
            r"\end{table}",
            "",
        ]
    path.write_text("\n".join(out), encoding="utf-8")


FIRST_TIME = 1e-3   # seconds, left end of the time axis; an earlier time is drawn at this value


def draw_reach_curves(curves: dict, path: Path) -> None:
    """One panel per generated hall: share of the runs of each heuristic that reached z_ref by time t."""
    halls = [h for h in FOV_HALLS if h in curves]
    if not halls:
        path.unlink(missing_ok=True)
        return
    import matplotlib.pyplot as plt
    from analysis import plotting

    plotting.use_style()
    fig, axes = plt.subplots(1, len(halls), figsize=plotting.FULL, sharey=True, squeeze=False)
    greedy = ("greedy", "greedy_random", "greedy_clean")
    combine = all(m in curves[h] and not curves[h][m]["times"] for h in halls for m in greedy)
    for ax, hall in zip(axes[0], halls):
        budget = max(entry["budget"] for entry in curves[hall].values())
        if combine:
            ax.axhline(0, color="0.35", lw=1.2, zorder=3, label="All three greedy variants")
        for method in plotting.ordered(curves[hall]):
            if combine and method in greedy:
                continue
            entry = curves[hall][method]
            times, total = entry["times"], entry["runs"]
            xs = [FIRST_TIME] + [max(t, FIRST_TIME) for t in times] + [budget]
            ys = [0] + [(k + 1) / total for k in range(len(times))] + [len(times) / total]
            plotting.curve(ax, xs, ys, method, drawstyle="steps-post", lw=1.6,
                           ls="--" if method == "simulated_annealing" else "-")
        ax.set_xscale("log")
        ax.set_xlim(FIRST_TIME, budget)
        ax.set_ylim(-0.06, 1.04)
        ax.set_title(hall.removeprefix("camera_fov_").capitalize())
        ax.set_xlabel("Time (s)")
    axes[0][0].set_ylabel(r"Share of runs at $z_{\mathrm{ref}}$")
    legend = {}
    for ax in axes[0]:
        handles, labels = ax.get_legend_handles_labels()
        legend.update(zip(labels, handles))
    fig.legend(legend.values(), legend.keys(), loc="outside upper center", ncols=3)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def write_rank_table(path: Path, ranks: list[dict]) -> None:
    def label(group):
        if group in HALLS:
            return r"\texttt{" + group.replace("_", r"\_") + "}"
        if group.startswith("Q3-C, m/n"):
            return rf"Q3-C, $m/n = {SIMILAR_RATIO}$ and $p \ge {SIMILAR_MIN_P:g}$"
        return group

    header = " & ".join(rf"\textbf{{{TABLE_LABELS[m]}}}" for m in HEURISTIC)
    lines = [
        "% Written by analysis/cameras.py, do not edit by hand.",
        r"\begin{table}[H]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{|l|r|" + "r|" * len(HEURISTIC) + "}",
        r"\hline",
        rf"\textbf{{Instances}} & \textbf{{Number}} & {header} \\",
        r"\hline",
    ]
    for row in ranks:
        cells = [label(row["group"]), str(row["instances"])] + [_two_decimals(row[m]) for m in HEURISTIC]
        lines.append(" & ".join(cells) + r" \\")
    lines += [
        r"\hline",
        r"\end{tabular}",
        r"\caption{Mean rank of the five heuristics (1 = smallest mean cover, average ranks for ties), "
        r"on the instances of Q3-C and on the three generated halls (shuffles 1 to 10). "
        r"Number counts the instances where every heuristic has a usable cover. Greedy (random) breaks "
        r"ties at random, Greedy (clean) removes redundant subsets, and SA is simulated annealing.}",
        r"\label{tab:q5-ranks}",
        r"\end{table}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def export(batch: Path, references: Path) -> Path:
    from data.instances.camera.plot_layouts import draw

    result = analyze(batch, references)
    rows, placements, ranks = result["rows"], result["placements"], result["ranks"]
    output = ROOT / "results/figures/cameras" if batch.resolve() == RAW.resolve() else batch / "figures/cameras"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "summary.csv", rows)
    write_tables(output / "q5-tables.tex", rows)
    draw_reach_curves(result["curves"], output / "time-to-reference.pdf")
    if ranks is None:
        for name in ("ranks.csv", "q5-ranks.tex"):
            (output / name).unlink(missing_ok=True)
    else:
        write_csv(output / "ranks.csv", ranks)
        write_rank_table(output / "q5-ranks.tex", ranks)
    for hall, (width, height) in HALLS.items():
        path = output / f"{hall}-best.pdf"
        if hall in placements:
            # Layout labels start at C1 for subset 0 of the file.
            cameras = [f"C{j + 1}" for j in placements[hall]["selected"]]
            draw(hall, width, height, selected=cameras, output=path)
            placements[hall]["cameras"] = cameras
        else:
            path.unlink(missing_ok=True)
    (output / "placements.json").write_text(
        json.dumps([placements[h] for h in HALLS if h in placements], indent=2) + "\n", encoding="utf-8")
    return output


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Q5: tables and figures of the camera placement runs.")
    parser.add_argument("--batch", type=Path, default=RAW, help="folder with q5.csv and q5-solutions.jsonl")
    parser.add_argument("--references", type=Path, default=ROOT / "data/reference.csv")
    args = parser.parse_args(argv)
    try:
        print(export(args.batch, args.references))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Q5 analysis: {exc}\n")


if __name__ == "__main__":
    main()
