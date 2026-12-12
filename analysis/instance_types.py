"""Q3: which properties of an instance make each method perform well (protocol, Section "Q3").

Input (data contract, read and checked by setcover.results)
- <batch>/q1a.csv, q1b.csv: the exact methods and the single greedy run of Q1 (Q3-A, and greedy for Q3-B);
- <batch>/q3b.csv, q3b-solutions.jsonl: the heuristics on the small instances (Q3-B, phase 2);
- <batch>/q3c.csv: the heuristics on the large instances (Q3-C);
- <references>: reference values; data/instances/manifest.csv: the experiment of each instance.

Each factor is read in the experiment where it varies alone, never in a pool of experiments.
- Q1-A crosses n (10 to 100) with p (0.1, 0.2, 0.3), with m = 2n. Q1-B crosses n (10 to 20) with
  m/n (2, 4, 8), with p = 0.2. A pool of both would mix the factors: in a pool, m/n = 2 holds the
  sizes up to 100, and m/n = 4 or 8 only the sizes up to 20, so a difference between them would come
  from n. The rule for skipping larger sizes makes it worse: at a large n, only the values of p
  that were not skipped remain, and a pooled point shows these easier instances alone. Aggregates
  over groups of different composition can mislead in this way (Bickel et al. 1975), and a
  controlled experiment reads the effect of a factor with the other factors held fixed (Hooker 1995).
- So: n and p from Q1-A, one value per method, p and n; m/n from Q1-B, pooled over the sizes run at
  every ratio, so that each ratio holds the same instances sizes; the size of the optimum within
  one experiment and one value of p (Q1-A) or of m/n (Q1-B). The size of the optimum grows with n at
  a fixed p, so its curve describes the instances and is not a separate effect.
- Q3-C changes one factor at a time around n = 500, m = 1000, p = 0.02: each factor has its own
  10 settings and is never pooled. This design cannot show interactions between the factors.

Rules (contract, section 7, and protocol)
- Success: run_status ok, status optimal, no overrun. A not_run row counts neither way.
- Success rates have 95% Wilson intervals. A median time is given only when more than half of the
  runs succeed; a failure counts as an infinite time in the quartiles.
- A proved optimum comes from data/reference.csv (type optimal) or from a run of Q1 that proves it.
  Two values that disagree stop the analysis. An instance without a proved optimum is counted
  and listed, never dropped without a trace.
- Q3-C: gaps g to z_best and g_LB. z_best mostly comes from a run of RWLS, so g favours RWLS:
  RWLS and simulated annealing are compared with g_LB.

Output in results/figures/instance-types/ for the main batch, in <batch>/figures/instance-types/
otherwise: CSV files and summary.txt; q3a-ratio.pdf, q3a-optimum.pdf, q3c-<factor>-<measure>.pdf,
and the Q3-B figures when q3b.csv exists. The success rate as a function of n and p is the figure
of Q1 (results/figures/exact-methods/success-rate.pdf); q3a-success.csv gives the same numbers.

Usage: python analysis/instance_types.py [--batch DIR] [--references FILE] [--allow-missing-references]
"""

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # so that "python analysis/instance_types.py" finds the analysis folder
    sys.path.insert(0, str(ROOT))

from setcover import stats  # noqa: E402
from setcover.results import (ContractError, check_solutions, counts_in_success_rate, gap,  # noqa: E402
                              gap_lb, is_success, method_kind, read_manifest, read_references,
                              read_runs, read_solutions, time_to_reference, usable_cover)

RAW = ROOT / "results/raw"
MANIFEST = ROOT / "data/instances/manifest.csv"
QUESTION = "instance-types"
Q1_EXPERIMENTS = ("Q1-A", "Q1-B")
ORIGIN = {"q1a": "Q1-A", "q1b": "Q1-B"}
GREEDY = ("greedy", "greedy_random", "greedy_clean")
LOCAL_SEARCH = ("rwls", "simulated_annealing")


def ratio_of(run: dict) -> int:
    """m / n, an integer by construction in Q1."""
    return round(run["m"] / run["n"])


def _wilson(successes: int, total: int) -> tuple:
    return stats.wilson_interval(successes, total) if total else (None, None)


def _quartiles(values: list[float]) -> tuple:
    """Median and quartiles, with failures at infinity. The median is the usual one, as in the Q1
    analysis; the quartiles take the nearest rank, so that an infinite value stays infinite. The
    median is None when half of the values or more are failures."""
    finite = sum(math.isfinite(v) for v in values)
    if not values or finite * 2 <= len(values):
        return None, None, None
    q1, q3 = np.percentile(np.asarray(values, dtype=float), [25, 75], method="inverted_cdf")
    return float(np.median(values)), float(q1), float(q3)


# Q3-A: exact methods

def q1_exact_runs(runs: list[dict]) -> list[dict]:
    """The exact runs of Q1-A and Q1-B. They are all on the file order (protocol, Q1)."""
    out = []
    for run in runs:
        if run["experiment"] not in Q1_EXPERIMENTS or method_kind(run["method"]) != "exact":
            continue
        if run["shuffle"] != 0:
            raise ContractError(f"{run['run_id']}: a run of {run['experiment']} on shuffle {run['shuffle']}")
        out.append(run)
    return out


def success_rates(runs: list[dict]) -> list[dict]:
    """One row per experiment, method and setting (p and n in Q1-A, m/n and n in Q1-B), never pooled."""
    groups = defaultdict(list)
    for run in q1_exact_runs(runs):
        groups[run["experiment"], run["method"], run["p"], ratio_of(run), run["n"]].append(run)
    rows = []
    for (experiment, method, p, ratio, n), group in sorted(groups.items()):
        made = [r for r in group if counts_in_success_rate(r)]
        wins = sum(is_success(r) for r in made)
        low, high = _wilson(wins, len(made))
        rows.append({"experiment": experiment, "method": method, "p": p, "ratio": ratio, "n": n,
                     "runs": len(made), "not_run": len(group) - len(made), "successes": wins,
                     "success_rate": wins / len(made) if made else None, "low": low, "high": high})
    return rows


def ratio_effect(runs: list[dict]) -> list[dict]:
    """Q1-B: success rate and running time per method and m/n.

    The success rate pools the sizes, but only the sizes run at every ratio of the method, so that
    the instances behind each ratio have the same sizes. Without not_run rows, these are all the
    sizes of Q1-B. The running time grows by orders of magnitude from n = 10 to n = 20, so a time
    pooled over the sizes would mostly show the spread of n: the time is given at the largest of
    these sizes, where m/n is the only factor that changes."""
    by_method = defaultdict(lambda: defaultdict(list))
    for run in q1_exact_runs(runs):
        if run["experiment"] == "Q1-B" and counts_in_success_rate(run):
            by_method[run["method"]][ratio_of(run), run["n"]].append(run)
    rows = []
    for method in sorted(by_method):
        cells = by_method[method]
        ratios = sorted({k for k, _ in cells})
        common = sorted(set.intersection(*({n for k, n in cells if k == ratio} for ratio in ratios)))
        for ratio in ratios:
            made = [r for n in common for r in cells[ratio, n]]
            wins = sum(is_success(r) for r in made)
            low, high = _wilson(wins, len(made))
            largest = cells[ratio, common[-1]] if common else []
            median, q1, q3 = _quartiles([r["time"] if is_success(r) else math.inf for r in largest])
            rows.append({"method": method, "ratio": ratio, "sizes": " ".join(map(str, common)),
                         "runs": len(made), "successes": wins, "success_rate": wins / len(made) if made else None,
                         "low": low, "high": high, "time_n": common[-1] if common else None,
                         "time_runs": len(largest), "median_time_s": median, "q1_time_s": q1, "q3_time_s": q3})
    return rows


def proved_optima(runs: list[dict], refs: dict) -> dict[str, int]:
    """The proved optimum of each instance of Q1: from the reference file (type optimal) or from a run
    of Q1 that proves it. Disagreeing values stop the analysis: one of them is wrong."""
    proved = defaultdict(set)
    for run in runs:
        if run["experiment"] in Q1_EXPERIMENTS and method_kind(run["method"]) == "exact" and is_success(run):
            proved[run["instance"]].add(run["size"])
    out = {}
    for instance, sizes in proved.items():
        if len(sizes) > 1:
            raise ContractError(f"{instance}: runs prove different optima {sorted(sizes)}")
        out[instance] = next(iter(sizes))
    for instance, ref in refs.items():
        if ref.value is None:
            continue
        if ref.kind == "optimal":
            if instance in out and out[instance] != ref.value:
                raise ContractError(f"{instance}: a run proves {out[instance]}, the reference file {ref.value}")
            out[instance] = ref.value
        elif ref.kind == "best_known" and instance in out and out[instance] > ref.value:
            raise ContractError(f"{instance}: a run proves {out[instance]}, but a cover of {ref.value} exists")
    return out


def optimum_effect(runs: list[dict], optima: dict) -> tuple[list[dict], list[dict]]:
    """Success rate per experiment, method, setting (p in Q1-A, m/n in Q1-B) and size of the optimum.

    Returns the rows and, per experiment, method and setting, the runs whose instance has no proved
    optimum: they cannot be placed, and they are mostly the hard instances."""
    groups, unknown = defaultdict(list), defaultdict(list)
    for run in q1_exact_runs(runs):
        if not counts_in_success_rate(run):
            continue
        setting = run["p"] if run["experiment"] == "Q1-A" else ratio_of(run)
        key = (run["experiment"], run["method"], setting)
        if run["instance"] in optima:
            groups[key + (optima[run["instance"]],)].append(run)
        else:
            unknown[key].append(run["instance"])
    rows = []
    for (experiment, method, setting, optimum), group in sorted(groups.items()):
        wins = sum(is_success(r) for r in group)
        low, high = _wilson(wins, len(group))
        rows.append({"experiment": experiment, "method": method, "setting": setting, "optimum": optimum,
                     "runs": len(group), "successes": wins, "success_rate": wins / len(group),
                     "low": low, "high": high})
    missing = [{"experiment": e, "method": m, "setting": s, "runs_without_optimum": len(v),
                "instances": " ".join(sorted(set(v)))} for (e, m, s), v in sorted(unknown.items())]
    return rows, missing


def analyse_q3a(runs: list[dict], refs: dict) -> dict:
    optima = proved_optima(runs, refs)
    by_optimum, missing = optimum_effect(runs, optima)
    return {"success": success_rates(runs), "ratio": ratio_effect(runs),
            "optimum": by_optimum, "without_optimum": missing}


# Q3-C: heuristics on large instances, one factor at a time

def q3c_factors(run: dict) -> list[tuple[str, float]]:
    """The rows of the design of Q3-C that contain the setting of the run (the central setting is in
    the three rows)."""
    n, ratio, p = run["n"], run["m"] / run["n"], run["p"]
    factors = []
    if n == 500 and ratio == 2:
        factors.append(("p", p))
    if n == 500 and math.isclose(p, 0.02):
        factors.append(("ratio", ratio))
    if ratio == 2 and math.isclose(p, 10 / n):
        factors.append(("n", n))
    return factors


def analyse_q3c(runs: list[dict], refs: dict, allow_missing: bool = False) -> list[dict]:
    """Median gaps and quartiles per factor, value, method and measure (g and g_LB)."""
    groups, missing = defaultdict(list), set()
    for run in runs:
        if method_kind(run["method"]) != "heuristic":
            continue
        if run["shuffle"] != 0:
            raise ContractError(f"{run['run_id']}: a run of Q3-C on shuffle {run['shuffle']}")
        if not usable_cover(run):
            continue
        ref = refs.get(run["instance"])
        if ref is None or ref.value is None:
            missing.add(run["instance"])
            continue
        measures = {"gap": gap(run["size"], ref.value), "gap_lb": gap_lb(run["size"], ref.lb)}
        for factor, value in q3c_factors(run):
            for measure, score in measures.items():
                if score is not None:
                    groups[factor, run["method"], value, measure].append(score)
    if missing and not allow_missing:
        raise ContractError(f"{len(missing)} instance(s) of Q3-C without a reference value, "
                            f"for example {sorted(missing)[:3]}")
    if missing:
        print(f"Q3-C: {len(missing)} instance(s) without a reference value left out")
    rows = []
    for (factor, method, value, measure), scores in sorted(groups.items()):
        rows.append({"factor": factor, "method": method, "value": value, "measure": measure,
                     "total": len(scores), "median": float(np.median(scores)),
                     "q1": float(np.percentile(scores, 25)), "q3": float(np.percentile(scores, 75))})
    return rows


# Q3-B: heuristics on the small instances with a proved optimum

def analyse_q3b(runs: list[dict], optima: dict, solutions: dict, origin: dict) -> list[dict]:
    """One row per run of a heuristic on an instance of Q1 with a proved optimum.

    origin gives the experiment of each instance (Q1-A or Q1-B), so that the factors are read in the
    experiment where they vary alone."""
    rows, seen = [], set()
    for run in runs:
        if method_kind(run["method"]) != "heuristic":
            continue
        if run["shuffle"] != 0:
            raise ContractError(f"{run['run_id']}: a run of {run['experiment']} on shuffle {run['shuffle']}")
        optimum = optima.get(run["instance"])
        if optimum is None:
            continue
        key = (run["instance"], run["method"])
        if key in seen:
            raise ContractError(f"Duplicate Q3-B run: {key}")
        seen.add(key)
        reaching = None
        if run["method"] in LOCAL_SEARCH:
            reaching = time_to_reference(run, solutions.get(run["run_id"]), optimum)
        rows.append({"instance": run["instance"], "experiment": origin.get(run["instance"]),
                     "method": run["method"], "n": run["n"], "m": run["m"], "ratio": ratio_of(run),
                     "p": run["p"], "optimum": optimum, "size": run["size"],
                     "gap": gap(run["size"], optimum) if usable_cover(run) else None,
                     "time_to_optimum": reaching, "time_limit": run["time_limit"],
                     "run_status": run["run_status"]})
    return rows


# Output

def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_q3b_summary(rows: list[dict], path: Path) -> None:
    write_rows(path, rows)


def _errors(values, low, high):
    """Error bars from intervals; None where an end is unknown."""
    return [np.array([v - lo for v, lo in zip(values, low)]), np.array([hi - v for v, hi in zip(values, high)])]


def _legend(fig, ax, ncols: int = 3) -> None:
    """One legend above the panels, on as many rows as needed so that no entry is cut."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=min(ncols, len(labels)))


def _plain_log_ticks(ax, values) -> None:
    """A log axis labelled with the values that were measured, written as plain numbers."""
    ax.set_xticks(values, [f"{v:g}" for v in values])
    ax.minorticks_off()


def _ratio_axis(ax) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8], ["2", "4", "8"])
    ax.minorticks_off()
    ax.set_xlabel("$m/n$")


def plot_ratio(rows: list[dict], output: Path) -> None:
    """Q1-B: success rate and median running time as a function of m/n, one curve per method."""
    import matplotlib.pyplot as plt
    from analysis import plotting
    path = output / "q3a-ratio.pdf"
    if not rows:
        path.unlink(missing_ok=True)
        return
    # When every method solves every instance, the success panel would hold identical flat curves: it is
    # left out and the caption says it. The timing panel alone keeps a near-square shape, so that its
    # slopes stay readable.
    count = rows[0]["runs"]
    perfect = count > 0 and all(r["runs"] == count and r["successes"] == count for r in rows)
    size = plotting.HALF if perfect else plotting.FULL
    fig, axes = plt.subplots(1, 1 if perfect else 2, figsize=size, squeeze=False)
    left, right = axes[0, 0], axes[0, -1]
    for method in plotting.ordered({r["method"] for r in rows}):
        part = sorted((r for r in rows if r["method"] == method), key=lambda r: r["ratio"])
        if not perfect:
            rate = [100 * r["success_rate"] for r in part]
            plotting.measured(left, [r["ratio"] for r in part], rate, method,
                              yerr=_errors(rate, [100 * r["low"] for r in part], [100 * r["high"] for r in part]))
        timed = [r for r in part if r["median_time_s"] is not None and math.isfinite(r["q3_time_s"])]
        if timed:
            med = [r["median_time_s"] for r in timed]
            plotting.measured(right, [r["ratio"] for r in timed], med, method,
                              yerr=_errors(med, [r["q1_time_s"] for r in timed], [r["q3_time_s"] for r in timed]))
    if not perfect:
        left.set_ylabel("Success rate (%)")
        left.set_ylim(0, 105)
    right.set_yscale("log")
    sizes = sorted({r["time_n"] for r in rows if r["time_n"] is not None})
    right.set_ylabel("Median running time (s)" + (f", $n = {sizes[0]}$" if len(sizes) == 1 else ""))
    for ax in axes[0]:
        _ratio_axis(ax)
    _legend(fig, left, ncols=2 if perfect else 5)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def plot_optimum(rows: list[dict], output: Path) -> None:
    """Q1-A: success rate as a function of the size of the optimum, one panel per p."""
    import matplotlib.pyplot as plt
    from analysis import plotting
    path = output / "q3a-optimum.pdf"
    rows = [r for r in rows if r["experiment"] == "Q1-A"]
    settings = sorted({r["setting"] for r in rows})
    if not settings:
        path.unlink(missing_ok=True)
        return
    fig, axes = plt.subplots(1, len(settings), figsize=plotting.FULL, sharey=True, squeeze=False)
    for ax, p in zip(axes[0], settings):
        part = [r for r in rows if r["setting"] == p]
        for method in plotting.ordered({r["method"] for r in part}):
            line = sorted((r for r in part if r["method"] == method), key=lambda r: r["optimum"])
            rate = [100 * r["success_rate"] for r in line]
            # Few instances share a size of the optimum, so the Wilson intervals are wide and hide the
            # curves: they are given in q3a-optimum.csv, not drawn.
            plotting.measured(ax, [r["optimum"] for r in line], rate, method)
        ax.set_xlabel(f"Size of the optimum, $p = {p:g}$")
        ax.set_ylim(0, 105)
    axes[0][0].set_ylabel("Success rate (%)")
    _legend(fig, axes[0][0], ncols=5)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def plot_q3c(results: list[dict], output: Path) -> None:
    """Median gap and interquartile range for each factor of Q3-C, one curve per method."""
    import matplotlib.pyplot as plt
    from analysis import plotting
    labels = {"n": "Number of elements $n$ ($p = 10/n$)", "ratio": "$m/n$", "p": "Density $p$"}
    measures = {"gap": r"Gap to $z_{\mathrm{best}}$ (%)", "gap_lb": "Gap to the LP bound (%)"}
    for factor, label in labels.items():
        for measure, ylabel in measures.items():
            rows = [r for r in results if r["factor"] == factor and r["measure"] == measure]
            path = output / f"q3c-{factor}-{measure}.pdf"
            if not rows:
                path.unlink(missing_ok=True)
                continue
            fig, ax = plt.subplots(figsize=plotting.FULL)
            for method in plotting.ordered({r["method"] for r in rows}):
                points = sorted((r for r in rows if r["method"] == method), key=lambda r: r["value"])
                y = [100 * r["median"] for r in points]
                plotting.measured(ax, [r["value"] for r in points], y, method,
                                  yerr=_errors(y, [100 * r["q1"] for r in points], [100 * r["q3"] for r in points]))
            ax.set_xscale("log")
            _plain_log_ticks(ax, sorted({r["value"] for r in rows}))
            ax.set_xlabel(label)
            ax.set_ylabel(ylabel)
            _legend(fig, ax, ncols=3)
            fig.savefig(path, metadata={"CreationDate": None})
            plt.close(fig)


def plot_q3b_profile(results: list[dict], output: Path) -> None:
    """Share of all the runs of RWLS and simulated annealing that reached the optimum, by time, on a log
    axis since most runs reach it within a millisecond. A run that never reaches it stays in the
    denominator (protocol, statistical plan)."""
    import matplotlib.pyplot as plt
    from analysis import plotting
    path = output / "q3b-profile.pdf"
    methods = [m for m in plotting.ordered({r["method"] for r in results}) if m in LOCAL_SEARCH]
    if not methods:
        path.unlink(missing_ok=True)
        return
    budget = max(r["time_limit"] for r in results if r["method"] in LOCAL_SEARCH)
    reached = [r["time_to_optimum"] for r in results
               if r["method"] in LOCAL_SEARCH and r["time_to_optimum"] is not None]
    start = max(min(reached, default=budget) / 2, 1e-6)
    fig, ax = plt.subplots(figsize=plotting.HALF)
    for method in methods:
        rows = [r for r in results if r["method"] == method]
        times = sorted(max(r["time_to_optimum"], start) for r in rows if r["time_to_optimum"] is not None)
        xs = [start] + times + [budget]
        ys = [0.0] + [100 * (k + 1) / len(rows) for k in range(len(times))] + [100 * len(times) / len(rows)]
        plotting.curve(ax, xs, ys, method, drawstyle="steps-post")
    ax.set_xscale("log")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Runs at the optimum (%)")
    ax.set_xlim(start, budget)
    ax.set_ylim(0, 105)
    _legend(fig, ax, ncols=2)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def plot_q3b_comparison(results: list[dict], output: Path) -> None:
    """Time to reach the optimum, RWLS against simulated annealing, one point per instance.
    A run that does not reach it is placed at its budget, never left out."""
    import matplotlib.pyplot as plt
    from analysis import plotting
    path = output / "q3b-comparison.pdf"
    pairs = defaultdict(dict)
    for row in results:
        if row["method"] in LOCAL_SEARCH:
            pairs[row["instance"]][row["method"]] = row
    if not pairs:
        path.unlink(missing_ok=True)
        return
    xs, ys, failed = [], [], []
    for instance, methods in pairs.items():
        if len(methods) != 2:
            raise ContractError(f"Incomplete Q3-B pair: {instance}")
        a, b = methods["rwls"], methods["simulated_annealing"]
        x = a["time_to_optimum"] if a["time_to_optimum"] is not None else a["time_limit"]
        y = b["time_to_optimum"] if b["time_to_optimum"] is not None else b["time_limit"]
        xs.append(max(x, 1e-6))
        ys.append(max(y, 1e-6))
        failed.append(a["time_to_optimum"] is None or b["time_to_optimum"] is None)
    fig, ax = plt.subplots(figsize=(plotting.HALF[0], plotting.HALF[0]))
    for flag, marker, label in ((False, "o", "Both reach the optimum"), (True, "x", "One run at its budget")):
        sel = [k for k, f in enumerate(failed) if f == flag]
        if sel:
            ax.scatter([xs[k] for k in sel], [ys[k] for k in sel], marker=marker, s=10, color="black", label=label)
    low, high = min(xs + ys) / 2, max(xs + ys) * 2
    line = np.geomspace(low, high, 50)
    ax.plot(line, line, color="black", linewidth=0.8)
    ax.plot(line, 10 * line, color="grey", linestyle="--", linewidth=0.8)
    ax.plot(line, line / 10, color="grey", linestyle="--", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xlabel("RWLS, time to the optimum (s)")
    ax.set_ylabel("Simulated annealing (s)")
    _legend(fig, ax, ncols=2)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def plot_q3b_gaps(results: list[dict], output: Path) -> None:
    """Greedy gaps to the optimum, read where each factor varies alone: n with one panel per p (Q1-A),
    m/n over the same sizes (Q1-B), and the size of the optimum with one panel per experiment."""
    import matplotlib.pyplot as plt
    from analysis import plotting
    greedy = [r for r in results if r["method"] in GREEDY and r["gap"] is not None]

    def draw(ax, rows, key):
        # The mean gap over the instances of each setting. With 10 instances and gaps that move in steps
        # of 1/OPT, a median and its quartiles jump from one setting to the next and hide the trend.
        for method in plotting.ordered({r["method"] for r in rows}):
            values = defaultdict(list)
            for r in rows:
                if r["method"] == method:
                    values[key(r)].append(100 * r["gap"])
            x = sorted(values)
            plotting.measured(ax, x, [float(np.mean(values[v])) for v in x], method)

    def figure(name, panels, key, xlabel):
        path = output / f"q3b-gap-{name}.pdf"
        panels = [(title, rows) for title, rows in panels if rows]
        if not panels:
            path.unlink(missing_ok=True)
            return
        fig, axes = plt.subplots(1, len(panels), figsize=plotting.FULL, sharey=True, squeeze=False)
        for ax, (title, rows) in zip(axes[0], panels):
            draw(ax, rows, key)
            if name == "ratio":
                _ratio_axis(ax)
            ax.set_xlabel(f"{xlabel}{title}")
        axes[0][0].set_ylabel("Mean gap to the optimum (%)")
        _legend(fig, axes[0][0], ncols=3)
        fig.savefig(path, metadata={"CreationDate": None})
        plt.close(fig)

    q1a = [r for r in greedy if r["experiment"] == "Q1-A"]
    q1b = [r for r in greedy if r["experiment"] == "Q1-B"]
    figure("n", [(f", $p = {p:g}$", [r for r in q1a if r["p"] == p]) for p in sorted({r["p"] for r in q1a})],
           lambda r: r["n"], "$n$")
    common = set.intersection(*({r["n"] for r in q1b if r["ratio"] == k} for k in {r["ratio"] for r in q1b})) if q1b else set()
    figure("ratio", [("", [r for r in q1b if r["n"] in common])], lambda r: r["ratio"], "$m/n$")
    figure("optimum", [(", Q1-A", q1a), (", Q1-B", q1b)], lambda r: r["optimum"], "Size of the optimum")


def write_summary(path: Path, q3a: dict, q3c: list[dict] | None, q3b: list[dict] | None) -> None:
    lines = ["Q3-A, success rate per m/n (Q1-B, pooled over the sizes run at every ratio):"]
    for r in q3a["ratio"]:
        median = "--" if r["median_time_s"] is None else f"{r['median_time_s']:.3g} s"
        lines.append(f"  {r['method']:20} m/n={r['ratio']}: {r['successes']}/{r['runs']} "
                     f"[{r['low']:.2f}, {r['high']:.2f}] over the sizes {r['sizes']}; "
                     f"median time {median} at n = {r['time_n']} ({r['time_runs']} runs)")
    count = sum(r["runs_without_optimum"] for r in q3a["without_optimum"])
    instances = {i for r in q3a["without_optimum"] for i in r["instances"].split()}
    lines.append(f"Q3-A, runs on an instance without a proved optimum: {count}, on {len(instances)} instance(s)"
                 + (f": {', '.join(sorted(instances))}" if instances else ""))
    lines.append("Q3-C: " + ("no reference values yet" if not q3c else f"{len(q3c)} rows"))
    lines.append("Q3-B: " + ("campaign data not available yet" if q3b is None else f"{len(q3b)} runs"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Q3: which instances suit which method.")
    parser.add_argument("--batch", type=Path, default=RAW)
    parser.add_argument("--references", type=Path, default=ROOT / "data/reference.csv")
    parser.add_argument("--allow-missing-references", action="store_true",
                        help="leave out the instances of Q3-C without a reference value instead of stopping")
    args = parser.parse_args(argv)
    from analysis import plotting

    output = ROOT / "results/figures" / QUESTION if args.batch.resolve() == RAW.resolve() \
        else args.batch / "figures" / QUESTION
    output.mkdir(parents=True, exist_ok=True)
    plotting.use_style()
    try:
        refs = read_references(args.references)
        q1 = read_runs([args.batch / "q1a.csv", args.batch / "q1b.csv"])
        q3a = analyse_q3a(q1, refs)
        write_rows(output / "q3a-success.csv", q3a["success"])
        write_rows(output / "q3a-ratio.csv", q3a["ratio"])
        write_rows(output / "q3a-optimum.csv", q3a["optimum"])
        write_rows(output / "q3a-without-optimum.csv", q3a["without_optimum"])
        plot_ratio(q3a["ratio"], output)
        plot_optimum(q3a["optimum"], output)

        q3c = None
        if (args.batch / "q3c.csv").exists():
            q3c_runs = read_runs([args.batch / "q3c.csv"])
            for run in q3c_runs:
                if run["experiment"] != "Q3-C":
                    raise ContractError(f"{run['run_id']}: not a run of Q3-C")
            q3c = analyse_q3c(q3c_runs, refs, allow_missing=args.allow_missing_references)
            write_rows(output / "q3c-summary.csv", q3c)
            plot_q3c(q3c, output)

        q3b = None
        if (args.batch / "q3b.csv").exists():
            manifest = read_manifest(MANIFEST)
            origin = {name: ORIGIN.get(entry["group"]) for name, entry in manifest.items()}
            q3b_runs = read_runs([args.batch / "q3b.csv"])
            solutions = read_solutions([args.batch / "q3b-solutions.jsonl"])
            check_solutions(q3b_runs, solutions)
            greedy = [r for r in q1 if r["method"] == "greedy"]
            q3b = analyse_q3b(greedy + q3b_runs, proved_optima(q1, refs), solutions, origin)
            write_q3b_summary(q3b, output / "q3b-summary.csv")
            plot_q3b_gaps(q3b, output)
            plot_q3b_profile(q3b, output)
            plot_q3b_comparison(q3b, output)
        write_summary(output / "summary.txt", q3a, q3c, q3b)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Q3 analysis: {exc}\n")
    print(output)


if __name__ == "__main__":
    main()
