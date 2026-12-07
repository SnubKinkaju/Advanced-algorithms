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

from setcover.results import (
    read_runs,
    read_references,
    method_kind,
    is_success,
    counts_in_success_rate,
    gap,
    gap_lb,
    usable_cover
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

        fig, ax = plt.subplots(figsize=(8, 5))

        methods = sorted({
            row["method"] for row in rows
        })

        for method in methods:
            points = sorted(
                [r for r in rows if r["method"] == method],
                key=lambda r: r["value"],
            )

            x = [r["value"] for r in points]
            y = [100 * r["success_rate"] for r in points]

            ax.plot(x, y, marker="o", label=method)

        ax.set_xlabel(label)
        ax.set_ylabel("Success rate (%)")
        ax.set_title(f"Success rate by {label}")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3)
        ax.legend()

        fig.tight_layout()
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

def analyse_q3c(runs, refs):
    """Compute median gaps and quartiles for Q3-C."""

    groups = defaultdict(list)

    for run in runs:
        if not usable_cover(run):
            continue

        ref = refs.get(run["instance"])

        if ref is None:
            continue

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

            fig, ax = plt.subplots(figsize=(8, 5))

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

                line, = ax.plot(
                    x, y, marker="o", label=method
                )

                ax.fill_between(
                    x, q1, q3,
                    color=line.get_color(),
                    alpha=0.15,
                )

            ax.set_xlabel(label)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{ylabel} by {label}")
            ax.grid(alpha=0.3)
            ax.legend()

            fig.tight_layout()

            fig.savefig(
                output / f"q3c-{factor}-{measure}.pdf"
            )

            plt.close(fig)


def main():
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

    write_summary(results, output / "q3a-summary.csv")
    plot_success_rates(results, output)

    print(f"Q3-A: {len(results)} rows written")
    print(f"Output: {output}")

    q3c_runs = read_runs([args.batch / "q3c.csv"])

    q3c_results = analyse_q3c(q3c_runs, refs)

    write_q3c_summary(
        q3c_results,
        output / "q3c-summary.csv",
    )

    print(f"Q3-C: {len(q3c_results)} rows written")
    plot_q3c(q3c_results, output)


if __name__ == "__main__":
    main()