"""Q3: which instance properties make each method perform well."""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import plotting

from setcover.results import (
    read_runs,
    read_references,
    method_kind,
    is_success,
    counts_in_success_rate,
    gap,
    gap_lb,
    usable_cover,
    read_solutions,
    time_to_reference,
    ContractError
)

RAW = ROOT / "results/raw"
QUESTION = "instance_types"

def success_rates(runs, factor):
    """Compute the success rate of each exact method by factor."""

    groups = defaultdict(list)

    for run in runs:
        if method_kind(run["method"]) != "exact":
            continue

        if not counts_in_success_rate(run):
            continue

        value = factor(run)

        if value is None:
            continue

        groups[(run["method"], value)].append(run)

    results = []

    for (method, value), group in sorted(groups.items()):
        total = len(group)
        successes = sum(is_success(run) for run in group)

        results.append({
            "method": method,
            "value": value,
            "total": total,
            "successes": successes,
            "success_rate": successes / total,
        })

    return results

def optimal_size(run, refs):
    """Return the proved optimum when available."""

    ref = refs.get(run["instance"])

    if ref is None or ref.kind != "optimal":
        return None

    return ref.value


def analyse_q3a(runs, refs):
    """Analyse exact methods by instance properties."""

    runs = [
        run for run in runs
        if run["family"] == "generated"
        and run["shuffle"] == 0
    ]

    factors = {
        "n": lambda r: r["n"],
        "ratio": lambda r: r["m"] / r["n"],
        "p": lambda r: r["p"],
        "optimum": lambda r: optimal_size(r, refs),
    }

    results = []

    for name, factor in factors.items():
        for row in success_rates(runs, factor):
            row["factor"] = name
            results.append(row)

    return results

def write_summary(results, output):
    """Write Q3-A results to a CSV file."""

    output.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "factor",
        "method",
        "value",
        "total",
        "successes",
        "success_rate",
    ]

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)


def plot_success_rates(results, output):
    """Plot exact method success rates for each factor."""

    labels = {
        "n": "Number of elements",
        "ratio": "Ratio m/n",
        "p": "Density p",
        "optimum": "Optimal solution size",
    }

    output.mkdir(parents=True, exist_ok=True)

    for factor, label in labels.items():
        rows = [
            row for row in results
            if row["factor"] == factor
        ]

        if not rows:
            print(f"No data for factor: {factor}")
            continue

        fig, ax = plt.subplots(figsize=plotting.FULL)

        methods = plotting.ordered({
            row["method"] for row in rows
        })

        for method in methods:
            points = sorted(
                [r for r in rows if r["method"] == method],
                key=lambda r: r["value"],
            )

            x = [r["value"] for r in points]
            y = [100 * r["success_rate"] for r in points]

            plotting.measured(ax, x, y, method)

        ax.set_xlabel(label)
        ax.set_ylabel("Success rate (%)")
        ax.set_title(f"Success rate by {label}")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3)
        plotting.legend_above(fig, ax)


        fig.savefig(output / f"q3a-{factor}.pdf")
        plt.close(fig)

def q3c_factors(run):
    """Return the factors studied in Q3-C."""

    n = run["n"]
    ratio = run["m"] / n
    p = run["p"]

    factors = []

    # Vary density
    if n == 500 and ratio == 2:
        factors.append(("p", p))

    # Vary ratio
    if n == 500 and p == 0.02:
        factors.append(("ratio", ratio))

    # Vary instance size
    if ratio == 2 and np.isclose(p, 10 / n):
        factors.append(("n", n))

    return factors

def analyse_q3c(runs, refs, allow_missing=False):
    """Compute median gaps and quartiles for Q3-C."""

    groups = defaultdict(list)

    for run in runs:
        if method_kind(run["method"]) != "heuristic":
            continue

        if run["shuffle"] != 0:
            continue

        if not usable_cover(run):
            continue

        ref = refs.get(run["instance"])

        if ref is None or ref.value is None:
            if allow_missing:
                continue

            raise ContractError(
                f"Missing Q3-C reference: {run['instance']}"
            )

        measures = {
            "gap": gap(run["size"], ref.value),
            "gap_lb": gap_lb(run["size"], ref.lb),
        }

        for factor, value in q3c_factors(run):
            for measure, score in measures.items():
                if score is not None:
                    key = (
                        factor,
                        run["method"],
                        value,
                        measure,
                    )
                    groups[key].append(score)

    results = []

    for key, scores in sorted(groups.items()):
        factor, method, value, measure = key

        results.append({
            "factor": factor,
            "method": method,
            "value": value,
            "measure": measure,
            "total": len(scores),
            "median": float(np.median(scores)),
            "q1": float(np.percentile(scores, 25)),
            "q3": float(np.percentile(scores, 75)),
        })

    return results

def write_q3c_summary(results, output):
    """Write Q3-C statistics to a CSV file."""

    output.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "factor",
        "method",
        "value",
        "measure",
        "total",
        "median",
        "q1",
        "q3",
    ]

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)


def plot_q3c(results, output):
    """Plot median gaps and interquartile ranges."""

    labels = {
        "n": "Number of elements",
        "ratio": "Ratio m/n",
        "p": "Density p",
    }

    measures = {
        "gap": "Gap to best known (%)",
        "gap_lb": "Gap to LP bound (%)",
    }

    output.mkdir(parents=True, exist_ok=True)

    for factor, label in labels.items():
        for measure, ylabel in measures.items():

            rows = [
                r for r in results
                if r["factor"] == factor
                and r["measure"] == measure
            ]

            if not rows:
                continue

            fig, ax = plt.subplots(figsize=plotting.FULL)

            methods = sorted({
                r["method"] for r in rows
            })

            for method in methods:
                points = sorted(
                    [r for r in rows if r["method"] == method],
                    key=lambda r: r["value"],
                )

                x = [r["value"] for r in points]
                y = [100 * r["median"] for r in points]
                q1 = [100 * r["q1"] for r in points]
                q3 = [100 * r["q3"] for r in points]

                # Interquartile range around the median
                errors = [
                    np.array(y) - np.array(q1),
                    np.array(q3) - np.array(y),
                ]

                plotting.measured(
                    ax, x, y, method, yerr=errors
                )

            ax.set_xlabel(label)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{ylabel} by {label}")
            ax.grid(alpha=0.3)
            plotting.legend_above(fig, ax)



            fig.savefig(
                output / f"q3c-{factor}-{measure}.pdf"
            )

            plt.close(fig)


def analyse_q3b(runs, refs, solutions):
    """Analyse heuristics on instances with a proved optimum."""

    results = []
    seen = set()

    for run in runs:
        if method_kind(run["method"]) != "heuristic":
            continue

        if run["shuffle"] != 0:
            continue

        optimum = optimal_size(run, refs)

        if optimum is None:
            continue

        # Check that each method runs once per instance
        key = (run["instance"], run["method"])

        if key in seen:
            raise ContractError(f"Duplicate Q3-B run: {key}")

        seen.add(key)

        score = None
        reaching_time = None

        # Compute the gap only for usable covers
        if usable_cover(run):
            score = gap(run["size"], optimum)

        # Read the first time reaching the optimum
        if run["method"] in ("rwls", "simulated_annealing"):
            solution = solutions.get(run["run_id"])

            reaching_time = time_to_reference(
                run, solution, optimum
            )

        results.append({
            "instance": run["instance"],
            "method": run["method"],
            "n": run["n"],
            "m": run["m"],
            "p": run["p"],
            "optimum": optimum,
            "size": run["size"],
            "gap": score,
            "time_to_optimum": reaching_time,
            "time_limit": run["time_limit"],
            "run_status": run["run_status"],
        })

    return results

def write_q3b_summary(results, output):
    """Write Q3-B results to a CSV file."""

    output.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "instance",
        "method",
        "n",
        "m",
        "p",
        "optimum",
        "size",
        "gap",
        "time_to_optimum",
        "time_limit",
        "run_status",
    ]

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)

def plot_q3b_profile(results, output):
    """Plot the proportion of runs reaching the optimum."""

    methods = ["rwls", "simulated_annealing"]

    fig, ax = plt.subplots(figsize=plotting.FULL)

    times = np.linspace(0, 5, 501)

    for method in methods:
        rows = [
            r for r in results
            if r["method"] == method
        ]

        if not rows:
            continue

        percentages = []

        for t in times:
            reached = sum(
                r["time_to_optimum"] is not None
                and r["time_to_optimum"] <= t
                for r in rows
            )

            percentages.append(
                100 * reached / len(rows)
            )

        plotting.curve(
            ax,
            times,
            percentages,
            method,
            drawstyle="steps-post",
        )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Runs reaching the optimum (%)")
    ax.set_title("Time to optimum")
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3)
    plotting.legend_above(fig, ax)

    output.mkdir(parents=True, exist_ok=True)


    fig.savefig(output / "q3b-profile.pdf")
    plt.close(fig)

def plot_q3b_comparison(results, output):
    """Compare RWLS and SA times on the same instances."""

    pairs = defaultdict(dict)

    for row in results:
        method = row["method"]

        if method not in ("rwls", "simulated_annealing"):
            continue

        instance = row["instance"]

        if method in pairs[instance]:
            raise ContractError(
                f"Duplicate Q3-B run: {instance}, {method}"
            )

        pairs[instance][method] = row

    fig, ax = plt.subplots(figsize=(7, 7))

    labels_used = set()

    for instance, methods in pairs.items():
        if len(methods) != 2:
            raise ContractError(
                f"Incomplete Q3-B pair: {instance}"
            )

        rwls = methods["rwls"]
        sa = methods["simulated_annealing"]

        x = rwls["time_to_optimum"]
        y = sa["time_to_optimum"]

        if x is None or y is None:
            marker = "x"
            label = "Optimum not reached"
        else:
            marker = "o"
            label = "Both reached optimum"

        # Display unsuccessful runs at their time limit
        if x is None:
            x = rwls["time_limit"]

        if y is None:
            y = sa["time_limit"]

        # Avoid zero values on logarithmic axes
        x = max(x, 0.000001)
        y = max(y, 0.000001)

        ax.scatter(
            x,
            y,
            marker=marker,
            label=label if label not in labels_used else None,
        )

        labels_used.add(label)

    if not pairs:
        plt.close(fig)
        return

    ax.set_xscale("log")
    ax.set_yscale("log")

    limits = [
        min(ax.get_xlim()[0], ax.get_ylim()[0]),
        max(ax.get_xlim()[1], ax.get_ylim()[1]),
    ]

    x = np.geomspace(limits[0], limits[1], 100)

    ax.plot(x, x, "--", color="black", label="Equal time")
    ax.plot(x, 10 * x, ":", color="gray", label="Factor 10")
    ax.plot(x, x / 10, ":", color="gray")

    ax.set_xlim(limits)
    ax.set_ylim(limits)

    ax.set_xlabel("RWLS time (s)")
    ax.set_ylabel("Simulated annealing time (s)")
    ax.set_title("RWLS vs simulated annealing")
    ax.grid(alpha=0.3)
    plotting.legend_above(fig, ax)

    output.mkdir(parents=True, exist_ok=True)


    fig.savefig(output / "q3b-comparison.pdf")
    plt.close(fig)


def plot_q3b_gaps(results, output):
    """Plot greedy gaps to the proved optimum."""

    methods = [
        "greedy",
        "greedy_random",
        "greedy_clean",
    ]

    factors = {
        "n": lambda r: r["n"],
        "ratio": lambda r: r["m"] / r["n"],
        "p": lambda r: r["p"],
        "optimum": lambda r: r["optimum"],
    }

    labels = {
        "n": "Number of elements",
        "ratio": "Ratio m/n",
        "p": "Density p",
        "optimum": "Optimal solution size",
    }

    output.mkdir(parents=True, exist_ok=True)

    for factor, get_value in factors.items():

        fig, ax = plt.subplots(figsize=plotting.FULL)

        has_data = False

        for method in methods:
            groups = defaultdict(list)

            for row in results:
                if row["method"] != method:
                    continue

                if row["gap"] is None:
                    continue

                value = get_value(row)

                if value is not None:
                    groups[value].append(100 * row["gap"])

            if not groups:
                continue

            has_data = True

            x = sorted(groups)

            y = [
                np.median(groups[v]) for v in x
            ]

            q1 = [
                np.percentile(groups[v], 25) for v in x
            ]

            q3 = [
                np.percentile(groups[v], 75) for v in x
            ]

            # Interquartile range around the median
            errors = [
                np.array(y) - np.array(q1),
                np.array(q3) - np.array(y),
            ]

            plotting.measured(
                ax, x, y, method, yerr=errors
            )

        if not has_data:
            plt.close(fig)
            continue

        ax.set_xlabel(labels[factor])
        ax.set_ylabel("Gap to optimum (%)")
        ax.set_title(f"Greedy gap by {labels[factor]}")
        ax.grid(alpha=0.3)
        plotting.legend_above(fig, ax)


        fig.savefig(output / f"q3b-gap-{factor}.pdf")
        plt.close(fig)


def main():
    plotting.use_style()
    parser = argparse.ArgumentParser()

    parser.add_argument("--batch", type=Path, default=RAW)

    parser.add_argument(
        "--references",
        type=Path,
        default=ROOT / "data/reference.csv",
    )

    args = parser.parse_args()

    runs = read_runs([
        args.batch / "q1a.csv",
        args.batch / "q1b.csv",
    ])

    refs = read_references(args.references)
    results = analyse_q3a(runs, refs)

    if args.batch.resolve() == RAW.resolve():
        output = ROOT / "results/figures" / QUESTION
    else:
        output = args.batch / "figures" / QUESTION

    # Remove previous Q3 outputs before generating new ones
    output.mkdir(parents=True, exist_ok=True)

    for prefix in ("q3a", "q3b", "q3c"):
        for extension in ("pdf", "csv"):
            for path in output.glob(f"{prefix}-*.{extension}"):
                path.unlink()

    write_summary(results, output / "q3a-summary.csv")
    plot_success_rates(results, output)

    print(f"Q3-A: {len(results)} rows written")
    print(f"Output: {output}")

    q3c_runs = read_runs([args.batch / "q3c.csv"])

    q3c_results = analyse_q3c(q3c_runs, refs, allow_missing=args.batch.resolve() != RAW.resolve(),)

    write_q3c_summary(
        q3c_results,
        output / "q3c-summary.csv",
    )

    print(f"Q3-C: {len(q3c_results)} rows written")
    plot_q3c(q3c_results, output)
        # Q3-B: small instances with a proved optimum
    q3b_path = args.batch / "q3b.csv"

    if q3b_path.exists():
        greedy_runs = [
            run for run in runs
            if run["method"] == "greedy"
        ]

        q3b_runs = greedy_runs + read_runs([q3b_path])

        solutions = read_solutions([
            args.batch / "q3b-solutions.jsonl"
        ])

        q3b_results = analyse_q3b(
            q3b_runs, refs, solutions
        )

        write_q3b_summary(
            q3b_results,
            output / "q3b-summary.csv",
        )

        plot_q3b_gaps(q3b_results, output)
        plot_q3b_profile(q3b_results, output)
        plot_q3b_comparison(q3b_results, output)

        print(f"Q3-B: {len(q3b_results)} rows written")

    else:
        print("Q3-B: campaign data not available yet")


if __name__ == "__main__":
    main()