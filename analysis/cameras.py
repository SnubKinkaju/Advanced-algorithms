"""Q5: camera placement (protocol, Section "Q5").

Reads the runs of experiment Q5 and the reference values, and writes the tables and the
figures used by the section "A real-world case: camera placement" of the report.

Input (data contract, doc/data-contract.md), read and checked by setcover.results
- <batch>/q5.csv: one row per run;
- <batch>/q5-solutions.jsonl: the cover of each run, always in the order of the file, and the
  trajectory of RWLS, simulated annealing and branch and bound v2;
- <references>: instance, type (optimal, best_known or lp_bound), value, source;
- data/instances/manifest.csv: the file of each hall, used to check every cover.

Definitions (contract, section 7; every one comes from setcover.results)
- Two orders, never averaged together: the file order (shuffle 0) and the shuffles (k >= 1).
  The plan runs the exact methods on the file order and on shuffle 1, greedy on the file order
  and on shuffles 1 to 10, and the other heuristics on shuffles 1 to 10. Each order gives its
  own row.
- Usable cover: run_status ok, a cover, valid, and for a heuristic no overrun
  (time > time_limit + 1). Sizes, gaps and mean times only use the usable covers.
- Reference z_ref: the optimal value if there is one, otherwise the best known value.
  Gap g = (z - z_ref) / z_ref, and gap to the LP bound g_LB = (z - LB) / LB.
- Hit: a run with a usable cover of at most z_ref subsets. Its time is the first point of its
  trajectory with at most z_ref subsets, or its running time for the methods without trajectory.
- Proof: a run of an exact method with run_status ok, status optimal and no overrun.

Measures of the protocol: number of cameras (median, minimum and maximum over the runs), time,
gaps g and g_LB, and for each hall a figure of the best placement. The best placement is the
smallest usable cover over all runs (ties: the smallest run_id), so that a heuristic with an
overrun never gives it.

Output, in results/figures/cameras/ for the main batch, in <batch>/figures/cameras/ otherwise
(trial and pilot batches):
- summary.csv: one row per hall, method and order;
- q5-tables.tex: one table per hall;
- <hall>-best.pdf and placements.json: the best placement of each hall and its run.

Usage: python analysis/cameras.py [--batch DIR] [--references FILE]
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # so that "python analysis/cameras.py" finds the data folder
    sys.path.insert(0, str(ROOT))

from setcover.camera import SPECS  # noqa: E402
from setcover.results import (EXACT, HEURISTIC, check_covers, check_solutions, gap, gap_lb,  # noqa: E402
                              is_success, method_kind, per_instance, reaches_reference,
                              read_manifest, read_references, read_runs, read_solutions,
                              time_to_reference, usable_cover, z_ref)

RAW = ROOT / "results/raw"
MANIFEST = ROOT / "data/instances/manifest.csv"
EXPERIMENT = "Q5"

# Floor size in metres of each hall, in the order of the report: the two hand-made halls, then
# the three halls of setcover.camera.
HALLS = {"camera_small": (16, 8), "camera_large": (24, 16), **{s.name: (s.width, s.height) for s in SPECS}}
METHODS = EXACT + HEURISTIC          # order of the rows in every table
ORDERS = ("file", "shuffles")
TABLE_LABELS = {
    "brute_force": "Brute force", "dp_bottom_up": "DP, bottom-up", "dp_memoized": "DP, memoized",
    "branch_and_bound": "B\\&B v1", "branch_and_bound_v2": "B\\&B v2", "greedy": "Greedy",
    "greedy_random": "Greedy, random ties", "greedy_clean": "Greedy (clean)", "rwls": "RWLS",
    "simulated_annealing": "Simulated annealing",
}


# Reading

def read_batch(batch: Path, references: Path):
    """The runs of Q5, their solution lines and the reference values, all checked.

    Every cover is checked against the file of its hall, read from the manifest. The selected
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
    check_covers(runs, solutions, {name: ROOT / manifest[name]["file"] for name in HALLS})
    refs = read_references(references)
    check_against_references(runs, refs)
    return runs, solutions, refs


def check_against_references(runs: list[dict], refs: dict) -> None:
    """A cover below the LP bound or below a proved optimum, or a proof that disagrees with the
    reference value, means that the reference file or the run is wrong: stop."""
    for run in runs:
        if run["run_status"] != "ok" or run["size"] is None:
            continue
        name, size = run["instance"], run["size"]
        reference, ref = z_ref(refs, name), refs[name]
        if size < ref.lb:
            raise ValueError(f"{run['run_id']}: cover of {size} below the LP bound {ref.lb}")
        if ref.kind == "optimal" and size < reference:
            raise ValueError(f"{run['run_id']}: cover of {size} below the optimum {reference}")
        if run["status"] == "optimal" and size != reference:
            raise ValueError(f"{run['run_id']}: proves {size}, but the reference value is {reference}")


# One row per hall, method and order

def _percent(value):
    return None if value is None else 100 * value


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
                # covers: the runs with a usable cover, the ones the sizes and times use.
                "runs": value.n_runs, "covers": value.n_used,
                "not_run": sum(r["run_status"] == "not_run" for r in group),
                "crashed": sum(r["run_status"] == "crash" for r in group),
                "killed": sum(r["run_status"] == "killed" for r in group),
                "overruns": value.n_overruns,
                "proved": sum(is_success(r) for r in group) if exact else None,
                "best_size": covers[0] if covers else None,
                "median_size": median(covers) if covers else None,
                "worst_size": covers[-1] if covers else None,
                "mean_size": value.mean,
                "mean_time_s": times[EXPERIMENT, method, hall].mean,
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


def analyze(batch: Path, references: Path) -> dict:
    runs, solutions, refs = read_batch(batch, references)
    return {"rows": summarize(runs, solutions, refs), "placements": best_placements(runs, solutions)}


# Output

def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _cell(value, precision: str) -> str:
    return "--" if value is None else format(value, precision)


def _seconds(value) -> str:
    """Seconds with two decimals; the hand-made halls are solved in microseconds."""
    if value is None:
        return "--"
    return "$<0.01$" if value < 0.005 else f"{value:.2f}"


def _number(value) -> str:
    """A median can end in .5 with an even number of runs; other values are integers."""
    return "--" if value is None else f"{value:g}"


def table_rows(group: list[dict]) -> list[str]:
    lines = []
    for row in group:
        order = "file" if row["order"] == "file" else row["shuffles"].replace("-", "--")
        if row["covers"]:
            cameras = f'{_number(row["median_size"])} ({row["best_size"]}--{row["worst_size"]})'
        else:
            cameras = "--"
        proved = f'{row["proved"]}/{row["runs"]}' if row["proved"] is not None else "--"
        cells = [TABLE_LABELS[row["method"]], order, f'{row["covers"]}/{row["runs"]}', cameras,
                 _cell(row["gap_pct"], ".1f"), _cell(row["lp_gap_pct"], ".1f"),
                 f'{row["hits"]}/{row["runs"]}', _seconds(row["mean_hit_time_s"]), proved]
        lines.append(" & ".join(cells) + r" \\")
    return lines


def write_tables(path: Path, rows: list[dict]) -> None:
    """One table per hall, in the order of HALLS."""
    out = []
    for hall in HALLS:
        group = [r for r in rows if r["instance"] == hall]
        if not group:
            continue
        info = group[0]
        kind = info["reference_type"].replace("_", " ")
        budgets = " and ".join(f"{b:g}" for b in sorted({r["budget_s"] for r in group}))
        name = hall.replace("_", r"\_")
        out += [
            f"% {hall}: written by analysis/cameras.py, do not edit by hand.",
            r"\begin{table}[H]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{|l|c|c|c|r|r|c|r|c|}",
            r"\hline",
            r"\textbf{Method} & \textbf{Order} & \textbf{Covers} & \textbf{Cameras} & $g$ (\%) & "
            r"$g_{LB}$ (\%) & \textbf{Hits} & \textbf{Time to $\zref$ (s)} & \textbf{Proved} \\",
            r"\hline",
            *table_rows(group),
            r"\hline",
            r"\end{tabular}",
            rf"\caption{{Hall \texttt{{{name}}} ($n = {info['n']}$, $m = {info['m']}$): reference value "
            rf"{info['reference']} ({kind}), LP bound $\LB = {info['lp_bound']}$, budgets {budgets}\,s. "
            r"Order: file order, or the shuffles the runs used. Covers: runs with a usable cover. "
            r"Cameras: median (minimum--maximum) over the usable covers. $g$ and $g_{LB}$: gaps of "
            r"the mean size. Hits: runs that reach $\zref$, with their mean time to reach it. "
            r"Proved: runs of an exact method that prove the optimum.}",
            rf"\label{{tab:q5-{hall.removeprefix('camera_').replace('_', '-')}}}",
            r"\end{table}",
            "",
        ]
    path.write_text("\n".join(out), encoding="utf-8")


def export(batch: Path, references: Path) -> Path:
    from data.instances.camera.plot_layouts import draw

    result = analyze(batch, references)
    rows, placements = result["rows"], result["placements"]
    output = ROOT / "results/figures/cameras" if batch.resolve() == RAW.resolve() else batch / "figures/cameras"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "summary.csv", rows)
    write_tables(output / "q5-tables.tex", rows)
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
