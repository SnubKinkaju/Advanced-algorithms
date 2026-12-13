"""Q1: limits of the exact methods (protocol, Section "Q1").

Reads the runs of experiments Q1-A, Q1-B and Q1-C and writes the tables, the figures and the
test results used by the section "Limits of the exact methods" of the report.

Input (data contract, read and checked by setcover.results)
- <batch>/q1a.csv, q1b.csv, q1c.csv: one row per run.
- <references>: reference values (data/reference.csv); every optimum proved by an exact method
  is checked against them.

Definitions (contract, section 7)
- Success: run_status ok, status optimal and no overrun (time > time_limit + 1).
- A run that is not_run (rule for skipping larger sizes) is not counted in a success rate.
- Time of a run for the medians and the tests: its running time if it succeeds, otherwise
  infinity (medians) or the budget (H1a, paired figures).

Rules of the protocol (Q1, statistical plan and rules decided in advance)
- Success rate per method, p and n, with 95% Wilson intervals.
- Scaling of the median running time [Hoos 2009; Pushak et al. 2020]: exponential model
  a * b^n and polynomial model a * n^b, fitted on the 7 smallest sizes of Q1-A and challenged
  on the 4 largest. A median is used only when more than half of the instances of the size
  succeed. A method that keeps fewer than 5 sizes for fitting gets no model. The models are
  fitted to the medians by least squares (Levenberg-Marquardt) on the untransformed times; their
  95% intervals come from a bootstrap in which the instances are resampled within each size, and
  each challenge size is judged with the categories of ESA (strongly or weakly consistent,
  under- or overestimates).
- Branch and bound v2: time to find the optimal cover (best_time) against the time to prove it
  (time), on its successful runs [Mu et al. 2018].
- Effect of m/n (Q1-B) and memory used by dynamic programming (peak minus base memory).
- H1a: on the 120 instances of Q1-B with m/n in {4, 8}, a run that fails or is not run counts
  with the budget. Confirmed if bottom-up dynamic programming is faster than each of the three
  other exact methods on more than half of the instances, and if the one-sided Wilcoxon test
  against branch and bound v2 is significant at 5%.
- H1b: confirmed if brute force proves STS27 within 600 s on the file order and on shuffle 1.

Output, in results/figures/exact-methods/ for the main batch, in <batch>/figures/exact-methods/
otherwise (trial and pilot batches):
- statistics.json and summary.txt: every number quoted in the report;
- q1-success.tex, q1-models.tex, q1-benchmarks.tex: tables of the report;
- success-rate.pdf, scaling.pdf, find-vs-prove.pdf, ratio-m-n.pdf, dp-memory.pdf,
  h1a-paired.pdf, v1-v2-paired.pdf, solved-over-time.pdf.

Usage: python analysis/exact_methods.py [--batch DIR] [--references FILE]
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # so that "python analysis/exact_methods.py" finds the analysis folder
    sys.path.insert(0, str(ROOT))

from setcover import stats  # noqa: E402
from setcover.results import (counts_in_success_rate, is_failure, is_overrun, is_success,  # noqa: E402
                               memory_used, read_references, read_runs, usable_cover, z_ref)

RAW = ROOT / "results/raw"
QUESTION = "exact-methods"

EXACT = ("brute_force", "dp_bottom_up", "dp_memoized", "branch_and_bound", "branch_and_bound_v2")
SIZES = (10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 100)   # Q1-A
FIT_SIZES = SIZES[:7]
CHALLENGE_SIZES = SIZES[7:]
MIN_FIT_SIZES = 5
PROBABILITIES = (0.1, 0.2, 0.3)
RATIOS = (2, 4, 8)                                     # m / n in Q1-B
H1A_RATIOS = (4, 8)
ALPHA = 0.05
N_RESAMPLES = 1000
LABELS = {"brute_force": "Brute force", "dp_bottom_up": "DP, bottom-up", "dp_memoized": "DP, memoized",
          "branch_and_bound": "B\\&B v1", "branch_and_bound_v2": "B\\&B v2"}



def load(batch: Path) -> list[dict]:
    """Runs of Q1-A, Q1-B and Q1-C, checked against the data contract."""
    return read_runs([batch / "q1a.csv", batch / "q1b.csv", batch / "q1c.csv"])


def ratio(run: dict) -> int:
    """m / n of a generated instance of Q1-B (an integer by construction)."""
    return round(run["m"] / run["n"])


def budget_of(runs: list[dict], experiment: str) -> float | None:
    """The largest budget of the exact runs of an experiment, read from the runs themselves
    (budgets are set in campaign/budgets.json, never in the code). It only places the budget line
    and the limits of the figures; every run keeps its own budget in the analysis. In the
    campaign, all exact runs of Q1-A and Q1-B have the same budget."""
    budgets = {r["time_limit"] for r in runs if r["experiment"] == experiment and r["method"] in EXACT}
    return max(budgets) if budgets else None


def time_or_inf(run: dict) -> float:
    """Running time of a success, infinity otherwise. Callers keep only the runs that count in a
    success rate (counts_in_success_rate), so the runs left are a success or a failure (is_failure)."""
    if not is_success(run) and not is_failure(run):
        raise ValueError(f"run {run['run_id']} was not made: it has no running time")
    return run["time"] if is_success(run) else math.inf


def time_or_budget(run: dict) -> float:
    """Running time of a success; a failure, or a run that was not made, counts with its budget
    (protocol, H1a and paired figures)."""
    return run["time"] if is_success(run) else run["time_limit"]



def success_rates(runs: list[dict]) -> list[dict]:
    """One row per method, p and n that has at least one run of Q1-A (run or not run)."""
    groups = defaultdict(list)
    for r in runs:
        if r["experiment"] == "Q1-A" and r["method"] in EXACT:
            groups[r["method"], r["p"], r["n"]].append(r)
    rows = []
    for (method, p, n), group in sorted(groups.items(), key=lambda kv: (EXACT.index(kv[0][0]), kv[0][1], kv[0][2])):
        made = [r for r in group if counts_in_success_rate(r)]
        wins = sum(is_success(r) for r in made)
        low, high = stats.wilson_interval(wins, len(made)) if made else (None, None)
        rows.append({"method": method, "p": p, "n": n, "runs": len(made), "not_run": len(group) - len(made),
                     "successes": wins, "rate": wins / len(made) if made else None, "low": low, "high": high,
                     "overruns": sum(is_overrun(r) for r in made)})
    return rows


def largest_solved_size(rates: list[dict]) -> dict:
    """For each method and p, the largest n where more than half of the instances succeed."""
    out = defaultdict(dict)
    for row in rates:
        if row["runs"] and row["successes"] * 2 > row["runs"]:
            key = str(row["p"])
            out[row["method"]][key] = max(out[row["method"]].get(key, 0), row["n"])
    return {m: dict(v) for m, v in out.items()}



def median_or_none(values) -> float | None:
    """Median with failures at infinity; None when half of the values or more are failures."""
    values = list(values)
    finite = sum(math.isfinite(v) for v in values)
    if not values or finite * 2 <= len(values):
        return None
    return float(np.median(values))


def fit(sizes, medians) -> dict | None:
    """Exponential a * b^n and polynomial a * n^b, fitted to the medians by least squares on the
    untransformed running times with the Levenberg-Marquardt algorithm, as in [Hoos 2009] and
    ESA [Pushak et al. 2020]. The starting point is the straight-line fit of log(median)."""
    from scipy.optimize import curve_fit
    n = np.asarray(sizes, dtype=float)
    t = np.asarray(medians, dtype=float)
    if len(n) < 2 or not np.all(np.isfinite(t)) or np.any(t <= 0):
        return None
    out = {}
    for name, x in (("exponential", n), ("polynomial", np.log(n))):
        slope, intercept = np.polyfit(x, np.log(t), 1)
        start = (math.exp(intercept), math.exp(slope) if name == "exponential" else slope)
        try:
            (a, b), _ = curve_fit(lambda v, a, b, name=name: _model(name, a, b, v), n, t, p0=start,
                                  method="lm", maxfev=10000)
        except (RuntimeError, ValueError):
            return None
        residual = t - _model(name, a, b, n)
        out[name] = {"a": float(a), "b": float(b), "rmse": float(np.sqrt(np.mean(residual ** 2)))}
    return out


def _model(name: str, a: float, b: float, n):
    n = np.asarray(n, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        return a * np.power(b, n) if name == "exponential" else a * np.power(n, b)


def predict(model: dict, name: str, n) -> np.ndarray:
    return _model(name, model[name]["a"], model[name]["b"], n)


def scaling(runs: list[dict], method: str, p: float, seed: int = 0) -> dict:
    """Medians per size, both models, their bootstrap intervals at the challenge sizes, and the
    verdict of each model on each challenge size."""
    by_size = defaultdict(list)
    budget = {}          # smallest budget of the runs of each size: a failed median is above it
    for r in runs:
        if r["experiment"] == "Q1-A" and r["method"] == method and r["p"] == p and counts_in_success_rate(r):
            by_size[r["n"]].append(time_or_inf(r))
            budget[r["n"]] = min(budget.get(r["n"], math.inf), r["time_limit"])
    medians = {n: median_or_none(v) for n, v in sorted(by_size.items())}
    fit_sizes = [n for n in FIT_SIZES if medians.get(n) is not None]
    result = {"method": method, "p": p, "medians": {str(n): m for n, m in medians.items()},
              "fit_sizes": fit_sizes, "models": None, "challenge": []}
    if len(fit_sizes) < MIN_FIT_SIZES:
        result["reason"] = f"{len(fit_sizes)} sizes with a median among the fitting sizes"
        return result
    models = fit(fit_sizes, [medians[n] for n in fit_sizes])
    result["models"] = models
    if models is None:
        result["reason"] = "the fit did not converge"
        return result
    challenge = [n for n in CHALLENGE_SIZES if n in by_size]

    sizes = np.array([n for n in fit_sizes for _ in by_size[n]], dtype=float)
    values = np.array([v for n in fit_sizes for v in by_size[n]], dtype=float)

    k_out = 2 * len(challenge) + 2      # predictions at the challenge sizes, then b of both models

    def refit(s, v):
        meds = []
        for size in fit_sizes:
            meds.append(median_or_none(v[s == size]))
        if any(m is None for m in meds):
            return np.full(k_out, np.nan)
        model = fit(fit_sizes, meds)
        if model is None:
            return np.full(k_out, np.nan)
        return np.concatenate([predict(model, "exponential", challenge), predict(model, "polynomial", challenge),
                               [model["exponential"]["b"], model["polynomial"]["b"]]])

    low, high, dropped = _bootstrap_predictions(sizes, values, refit, seed)
    result["bootstrap_dropped"] = dropped
    for j, name in enumerate(("exponential", "polynomial")):
        models[name]["b_low"] = float(low[2 * len(challenge) + j])
        models[name]["b_high"] = float(high[2 * len(challenge) + j])
    for k, n in enumerate(challenge):
        observed = medians.get(n)
        obs_low, obs_high = _median_interval(by_size[n], seed)
        entry = {"n": n, "observed": observed, "observed_low": obs_low, "observed_high": obs_high}
        for j, name in enumerate(("exponential", "polynomial")):
            pred = float(predict(models, name, [n])[0])
            pl, ph = float(low[j * len(challenge) + k]), float(high[j * len(challenge) + k])
            entry[name] = {"predicted": pred, "low": pl, "high": ph,
                           "verdict": _verdict(obs_low, obs_high, pl, ph, budget[n])}
        result["challenge"].append(entry)
    return result


def _bootstrap_predictions(sizes, values, refit, seed: int):
    """Same resampling as stats.bootstrap_by_size (instances drawn again within each size)
    [Hoos 2009], but a sample in which the median of a fitting size is undefined (half of
    its instances or more fail) cannot be refitted: it is dropped and counted, instead of
    turning the whole interval into nan."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(sizes == size) for size in np.unique(sizes)]
    results = []
    for _ in range(N_RESAMPLES):
        index = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        results.append(refit(sizes[index], values[index]))
    results = np.vstack(results)
    kept = results[~np.isnan(results).any(axis=1)]
    if len(kept) == 0:
        nan = np.full(results.shape[1], np.nan)
        return nan, nan, N_RESAMPLES
    low, high = np.percentile(kept, [2.5, 97.5], axis=0)
    return low, high, N_RESAMPLES - len(kept)


def _median_interval(values, seed: int) -> tuple[float, float]:
    """95% bootstrap interval of the median of one size, failures at infinity.
    Nearest-rank percentiles, so that an infinite median stays infinite instead of nan."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    meds = np.sort(np.median(rng.choice(v, size=(N_RESAMPLES, len(v)), replace=True), axis=1))
    return float(meds[int(0.025 * (N_RESAMPLES - 1))]), float(meds[int(np.ceil(0.975 * (N_RESAMPLES - 1)))])


def _verdict(obs_low, obs_high, pred_low, pred_high, budget: float) -> str:
    """Compare the 95% interval of the observed median with the 95% interval of the prediction,
    with the categories of ESA [Pushak et al. 2020]: strongly consistent when the prediction
    interval contains the observed one, weakly consistent when they overlap, otherwise the model
    under- or overestimates. A median that is a failure is only known to be above the budget,
    so an infinite lower end counts as the budget."""
    if not (math.isfinite(pred_low) and math.isfinite(pred_high)):
        return "no prediction"
    low = budget if math.isinf(obs_low) else obs_low
    if low > pred_high:
        return "underestimates"     # the observed median is above what the model predicts
    if obs_high < pred_low:
        return "overestimates"
    if pred_low <= obs_low and obs_high <= pred_high:
        return "strongly consistent"
    return "weakly consistent"



def find_vs_prove(runs: list[dict], method: str = "branch_and_bound_v2") -> dict:
    """best_time / time over the successful runs of the method, and how often the greedy cover
    was already optimal (generated instances, where greedy ran on the same instance)."""
    greedy = {(r["experiment"], r["instance"]): r["size"] for r in runs
              if r["method"] == "greedy" and usable_cover(r)}
    done = [r for r in runs if r["method"] == method and is_success(r) and r["best_time"] is not None]
    ratios = sorted(r["best_time"] / r["time"] for r in done if r["time"] > 0)
    generated = [r for r in done if (r["experiment"], r["instance"]) in greedy]
    greedy_optimal = sum(greedy[r["experiment"], r["instance"]] == r["size"] for r in generated)
    at_root = sum(r["nodes"] == 0 for r in done)
    searched = sorted(r["best_time"] / r["time"] for r in done if r["nodes"] and r["time"] > 0)
    by_size = defaultdict(lambda: ([], []))
    for r in done:
        if r["experiment"] == "Q1-A":
            by_size[r["n"]][0].append(r["best_time"])
            by_size[r["n"]][1].append(r["time"])
    return {
        "method": method, "runs": len(done),
        "median_ratio": median(ratios) if ratios else None,
        "quartiles": [float(np.percentile(ratios, q)) for q in (25, 75)] if ratios else None,
        "share_below_0.1": sum(x < 0.1 for x in ratios) / len(ratios) if ratios else None,
        "share_above_0.9": sum(x > 0.9 for x in ratios) / len(ratios) if ratios else None,
        "searched_runs": len(searched),
        "searched_median_ratio": median(searched) if searched else None,
        "searched_share_below_0.1": sum(x < 0.1 for x in searched) / len(searched) if searched else None,
        "generated_runs": len(generated), "greedy_optimal": greedy_optimal, "proved_at_root": at_root,
        "ratios": ratios,
        "medians_by_size": {str(n): {"best_time": median(b), "time": median(t), "runs": len(t)}
                            for n, (b, t) in sorted(by_size.items())},
    }



def ratio_effect(runs: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in runs:
        if r["experiment"] == "Q1-B" and r["method"] in EXACT:
            groups[r["method"], ratio(r), r["n"]].append(r)
    rows = []
    for (method, k, n), group in sorted(groups.items(), key=lambda kv: (EXACT.index(kv[0][0]), kv[0][1], kv[0][2])):
        made = [r for r in group if counts_in_success_rate(r)]
        wins = sum(is_success(r) for r in made)
        rows.append({"method": method, "ratio": k, "n": n, "runs": len(made), "successes": wins,
                     "median_time": median_or_none([time_or_inf(r) for r in made])})
    return rows


def dp_memory(runs: list[dict]) -> list[dict]:
    """Median memory used (MB) by both dynamic programmings on Q1-A, per n, over all p."""
    groups = defaultdict(list)
    stopped = defaultdict(int)
    for r in runs:
        if r["experiment"] == "Q1-A" and r["method"] in ("dp_bottom_up", "dp_memoized") and r["run_status"] == "ok":
            used = memory_used(r)
            if used is not None:
                groups[r["method"], r["n"]].append(used)
            if r["stop_reason"] == "memory_limit":
                stopped[r["method"], r["n"]] += 1
    return [{"method": m, "n": n, "runs": len(v), "median_mb": median(v), "max_mb": max(v),
             "memory_limit": stopped[m, n]} for (m, n), v in sorted(groups.items())]



def paired_times(runs: list[dict], experiment: str, keep=lambda r: True) -> dict[str, dict[str, float]]:
    """time_or_budget per method and instance; a run that was not made counts with the budget."""
    table = defaultdict(dict)
    for r in runs:
        if r["experiment"] == experiment and r["method"] in EXACT and keep(r):
            table[r["method"]][r["instance"]] = time_or_budget(r)
    return table


def hypothesis_h1a(runs: list[dict]) -> dict:
    table = paired_times(runs, "Q1-B", lambda r: ratio(r) in H1A_RATIOS)
    dp = table.get("dp_bottom_up", {})
    instances = sorted(dp)
    out = {"instances": len(instances), "against": {}}
    confirmed = bool(instances)
    for other in ("brute_force", "branch_and_bound", "branch_and_bound_v2", "dp_memoized"):
        if other not in table:
            continue
        common = [i for i in instances if i in table[other]]
        a = [dp[i] for i in common]
        b = [table[other][i] for i in common]
        wtl = stats.win_tie_loss(a, b)
        entry = {"instances": len(common), "wins": wtl.wins, "ties": wtl.ties, "losses": wtl.losses,
                 "majority": wtl.wins * 2 > len(common),
                 "median_ratio": float(np.median(np.array(a) / np.array(b))) if common else None}
        if other == "branch_and_bound_v2":
            test = stats.wilcoxon(a, b, alternative="less")
            entry.update(p_value=test.p_value, p_value_pratt=test.p_value_pratt, n_used=test.n_used,
                         significant=test.p_value < ALPHA)
        out["against"][other] = entry
        if other != "dp_memoized":       # reported without a test (protocol)
            confirmed &= entry["majority"] and entry.get("significant", True)
    out["confirmed"] = confirmed
    memo = table.get("dp_memoized", {})
    out["memoized_against"] = {}
    for other in ("brute_force", "branch_and_bound", "branch_and_bound_v2"):
        common = [i for i in sorted(memo) if i in table.get(other, {})]
        if common:
            wtl = stats.win_tie_loss([memo[i] for i in common], [table[other][i] for i in common])
            out["memoized_against"][other] = {"instances": len(common), "wins": wtl.wins, "ties": wtl.ties,
                                              "losses": wtl.losses}
    return out


def hypothesis_h1b(runs: list[dict]) -> dict:
    out = {}
    for name in ("sts27", "sts45"):
        out[name] = [{"shuffle": r["shuffle"], "status": r["status"], "success": is_success(r), "time": r["time"],
                      "nodes": r["nodes"], "size": r["size"], "lower_bound": r["lower_bound"]}
                     for r in sorted(runs, key=lambda r: r["shuffle"])
                     if r["experiment"] == "Q1-C" and r["method"] == "brute_force" and r["instance"] == name]
    out["dp_bottom_up_sts27"] = [{"shuffle": r["shuffle"], "status": r["status"], "stop_reason": r["stop_reason"]}
                                 for r in runs if r["experiment"] == "Q1-C" and r["method"] == "dp_bottom_up"
                                 and r["instance"] == "sts27"]
    sts27 = out["sts27"]
    out["confirmed"] = len(sts27) == 2 and all(r["success"] for r in sts27)
    return out


def benchmarks(runs: list[dict]) -> list[dict]:
    rows = []
    for r in runs:
        if r["experiment"] == "Q1-C" and r["method"] in ("branch_and_bound", "branch_and_bound_v2"):
            rows.append({"instance": r["instance"], "family": r["family"], "method": r["method"],
                         "shuffle": r["shuffle"], "status": r["status"], "success": is_success(r),
                         "size": r["size"], "lower_bound": r["lower_bound"], "time": r["time"],
                         "best_time": r["best_time"], "lp_time": r["lp_time"], "nodes": r["nodes"]})
    return sorted(rows, key=lambda x: (_bench_order(x["instance"], x["family"]), x["method"], x["shuffle"]))


def _bench_order(instance: str, family: str) -> tuple:
    digits = "".join(c for c in instance if c.isdigit())
    return (("e", "clr", "cyc", "sts").index(family), int(digits or 0))



def reference_check(runs: list[dict], refs: dict) -> dict:
    """Every optimum proved by an exact method must equal the optimal reference value, and can
    never be above a best known value. A disagreement means a bug, so it stops the analysis.
    Instances without a reference value (the generated ones, until it is written) are counted."""
    agree, missing = 0, set()
    for r in runs:
        if r["method"] not in EXACT or not is_success(r):
            continue
        z = z_ref(refs, r["instance"], allow_missing=True)
        if z is None:
            missing.add(r["instance"])
            continue
        kind = refs[r["instance"]].kind
        if (kind == "optimal" and r["size"] != z) or (kind == "best_known" and r["size"] > z):
            raise ValueError(f"run {r['run_id']}: proved optimum {r['size']} against the {kind} "
                             f"reference value {z} of {r['instance']}")
        agree += 1
    return {"agree": agree, "instances_without_reference": len(missing)}


def analyze(batch: Path, references: Path | None = None) -> dict:
    runs = load(batch)
    rates = success_rates(runs)
    return {
        "runs": {"total": len(runs),
                 "by_experiment": {e: sum(r["experiment"] == e for r in runs) for e in ("Q1-A", "Q1-B", "Q1-C")},
                 "not_run": sum(r["run_status"] == "not_run" for r in runs),
                 "not_ok": sum(r["run_status"] in ("killed", "crash") for r in runs),
                 "overruns": sum(is_overrun(r) for r in runs)},
        "success_rates": rates,
        "largest_solved_size": largest_solved_size(rates),
        "budgets": {e: budget_of(runs, e) for e in ("Q1-A", "Q1-B")},   # for the figures only
        "scaling": [scaling(runs, m, p) for m in EXACT for p in PROBABILITIES
                    if any(r["method"] == m and r["p"] == p and r["experiment"] == "Q1-A" for r in runs)],
        "find_vs_prove": {m: find_vs_prove(runs, m) for m in ("branch_and_bound", "branch_and_bound_v2")},
        "ratio_effect": ratio_effect(runs),
        "dp_memory": dp_memory(runs),
        "h1a": hypothesis_h1a(runs),
        "h1b": hypothesis_h1b(runs),
        "benchmarks": benchmarks(runs),
        "paired_v1_v2": _paired_v1_v2(runs),
        "reference_check": reference_check(runs, read_references(references)) if references else None,
        "solved_over_time": solved_over_time(runs),
    }


def _paired_v1_v2(runs: list[dict]) -> dict:
    out = {}
    for experiment in ("Q1-A", "Q1-B"):
        table = paired_times(runs, experiment)
        v1, v2 = table.get("branch_and_bound", {}), table.get("branch_and_bound_v2", {})
        common = sorted(set(v1) & set(v2))
        if common:
            a, b = [v2[i] for i in common], [v1[i] for i in common]
            wtl = stats.win_tie_loss(a, b)
            out[experiment] = {"instances": len(common), "v2_faster": wtl.wins, "ties": wtl.ties,
                               "v1_faster": wtl.losses, "median_speedup": float(np.median(np.array(b) / np.array(a))),
                               "v1": b, "v2": a}
    return out



def _num(x, spec=".3g"):
    if x is None:
        return "--"
    if isinstance(x, float) and math.isinf(x):
        return "> budget"
    return format(x, spec)


def write_summary(path: Path, result: dict) -> None:
    lines = [f"Runs: {result['runs']}",
             f"Proved optima checked against the reference values: {result['reference_check']}", "", "Largest n with more than half of the instances solved (Q1-A):"]
    for m, by_p in result["largest_solved_size"].items():
        lines.append(f"  {m:20} " + "  ".join(f"p={p}: {n}" for p, n in sorted(by_p.items())))
    lines += ["", "Scaling models (fit on n <= 50, challenge on n >= 60):"]
    for s in result["scaling"]:
        if not s["models"]:
            lines.append(f"  {s['method']:20} p={s['p']}: no model ({s['reason']})")
            continue
        e, p = s["models"]["exponential"], s["models"]["polynomial"]
        lines.append(f"  {s['method']:20} p={s['p']}: exp a={e['a']:.3g} b={e['b']:.4f} [{e['b_low']:.4f}, {e['b_high']:.4f}] (rmse {e['rmse']:.3g} s); "
                     f"poly a={p['a']:.3g} b={p['b']:.2f} [{p['b_low']:.2f}, {p['b_high']:.2f}] (rmse {p['rmse']:.3g} s)")
        for c in s["challenge"]:
            lines.append(f"      n={c['n']}: observed {_num(c['observed'])} [{_num(c['observed_low'])}, {_num(c['observed_high'])}]"
                         f"  exp {_num(c['exponential']['predicted'])} [{_num(c['exponential']['low'])}, {_num(c['exponential']['high'])}] {c['exponential']['verdict']}"
                         f"  poly {_num(c['polynomial']['predicted'])} [{_num(c['polynomial']['low'])}, {_num(c['polynomial']['high'])}] {c['polynomial']['verdict']}")
    lines += ["", "Time to find / time to prove:"]
    for m, f in result["find_vs_prove"].items():
        lines.append(f"  {m}: {f['runs']} successful runs, median best_time/time {_num(f['median_ratio'])}, "
                     f"quartiles {f['quartiles']}, share < 0.1: {_num(f['share_below_0.1'])}, "
                     f"greedy optimal on {f['greedy_optimal']}/{f['generated_runs']} generated runs, "
                     f"proved at the root on {f['proved_at_root']}; with nodes > 0: {f['searched_runs']} runs, "
                     f"median ratio {_num(f['searched_median_ratio'])}, share < 0.1: {_num(f['searched_share_below_0.1'])}")
    h = result["h1a"]
    lines += ["", f"H1a ({h['instances']} instances): confirmed = {h['confirmed']}"]
    for other, e in h["against"].items():
        extra = f", one-sided Wilcoxon p = {e['p_value']:.3g} (Pratt {e['p_value_pratt']:.3g})" if "p_value" in e else ""
        lines.append(f"  DP bottom-up vs {other}: {e['wins']} wins, {e['ties']} ties, {e['losses']} losses, "
                     f"median time ratio {_num(e['median_ratio'])}{extra}")
    for other, e in h.get("memoized_against", {}).items():
        lines.append(f"  DP memoized vs {other}: {e['wins']} wins, {e['ties']} ties, {e['losses']} losses (no test)")
    b = result["h1b"]
    lines += ["", f"H1b: confirmed = {b['confirmed']}", f"  STS27: {b['sts27']}", f"  STS45: {b['sts45']}",
              f"  DP bottom-up on STS27: {b['dp_bottom_up_sts27']}", "", "B&B v1 against v2 (paired, budget for failures):"]
    for e, v in result["paired_v1_v2"].items():
        lines.append(f"  {e}: {v['instances']} instances, v2 faster on {v['v2_faster']}, v1 faster on {v['v1_faster']}, "
                     f"median speed-up of v2 {v['median_speedup']:.2f}")
    lines += ["", "Q1-B, median time per method, m/n and n:"]
    for row in result["ratio_effect"]:
        lines.append(f"  {row['method']:20} m/n={row['ratio']} n={row['n']}: {row['successes']}/{row['runs']} solved, "
                     f"median {_num(row['median_time'])} s")
    lines += ["", "Memory of dynamic programming (Q1-A, MB):"]
    for row in result["dp_memory"]:
        lines.append(f"  {row['method']:14} n={row['n']}: median {row['median_mb']:.1f}, max {row['max_mb']:.1f}, "
                     f"memory limit on {row['memory_limit']} of {row['runs']} runs")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tables(path: Path, result: dict) -> None:
    from analysis.plotting import instance_label
    rates = {(r["method"], r["p"], r["n"]): r for r in result["success_rates"]}
    out = ["% Generated by analysis/exact_methods.py: do not edit by hand.", "",
           "% Success rate (solved / run) per method, p and n on Q1-A; -- = not run.",
           "\\begin{tabular}{|l|l|" + "r|" * len(SIZES) + "}", "\\hline",
           "Method & $p$ & " + " & ".join(f"${n}$" for n in SIZES) + " \\\\", "\\hline"]
    for m in EXACT:
        for p in PROBABILITIES:
            cells = []
            for n in SIZES:
                r = rates.get((m, p, n))
                cells.append("" if r is None else "--" if r["runs"] == 0 else f"{r['successes']}/{r['runs']}")
            if any(cells):
                out.append(f"{LABELS[m]} & {p} & " + " & ".join(cells) + " \\\\")
    out += ["\\hline", "\\end{tabular}"]
    (path / "q1-success.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
    out = ["% Generated by analysis/exact_methods.py: do not edit by hand.",
            "% Scaling models of the median running time (s), fitted on n <= 50.",
            "\\begin{tabular}{|l|l|l|l|l|l|}", "\\hline",
            "Method & $p$ & Exponential $a \\cdot b^n$ & 95\\% interval of $b$ & Polynomial $a \\cdot n^b$ & 95\\% interval of $b$ \\\\",
            "\\hline"]
    for s in result["scaling"]:
        if s["models"]:
            e, q = s["models"]["exponential"], s["models"]["polynomial"]
            out.append(f"{LABELS[s['method']]} & {s['p']} & ${_tex(e['a'])} \\cdot {e['b']:.3f}^n$ & "
                       f"[{e['b_low']:.3f}, {e['b_high']:.3f}] & ${_tex(q['a'])} \\cdot n^{{{q['b']:.2f}}}$ & "
                       f"[{q['b_low']:.2f}, {q['b_high']:.2f}] \\\\")
    out += ["\\hline", "\\end{tabular}"]
    (path / "q1-models.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
    out = ["% Generated by analysis/exact_methods.py: do not edit by hand.",
           "% Benchmarks (Q1-C), branch and bound, 60 s, file order / shuffle 1.",
            "\\begin{tabular}{|l|l|l|}", "\\hline", "Instance & B\\&B v1 & B\\&B v2 \\\\", "\\hline"]
    cells = defaultdict(dict)
    for b in result["benchmarks"]:
        text = (f"{b['size']} in {b['time']:.2f}\\,s" if b["success"] else f"{b['size']} (LB {b['lower_bound']})")
        cells[b["instance"]].setdefault(b["method"], []).append(text)
    for inst in dict.fromkeys(b["instance"] for b in result["benchmarks"]):
        out.append(f"{instance_label(inst)} & " + " & ".join(" / ".join(cells[inst].get(m, ["--"]))
                                             for m in ("branch_and_bound", "branch_and_bound_v2")) + " \\\\")
    out += ["\\hline", "\\end{tabular}"]
    (path / "q1-benchmarks.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def _tex(x: float) -> str:
    mantissa, exponent = f"{x:.2e}".split("e")
    return f"{mantissa} \\cdot 10^{{{int(exponent)}}}"



def _save(fig, output: Path, name: str) -> None:
    import matplotlib.pyplot as plt
    fig.savefig(output / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def _legend(fig, methods) -> None:
    from matplotlib.lines import Line2D
    from analysis import plotting
    handles = [Line2D([], [], color=plotting.METHODS[m][0], label=plotting.METHODS[m][1], **plotting.POINT)
               for m in methods]
    fig.legend(handles=handles, loc="outside upper center", ncols=min(len(handles), 5))


def draw_success_rate(result: dict, output: Path) -> None:
    import matplotlib.pyplot as plt
    from analysis import plotting
    fig, axes = plt.subplots(len(PROBABILITIES), 1, figsize=(plotting.TEXT_WIDTH, 3.7), sharex=True, sharey=True)
    methods = plotting.ordered({r["method"] for r in result["success_rates"]})
    # Leave space for all five Wilson intervals, even when the success rates are identical.
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2) * 0.9
    for ax, p in zip(axes, PROBABILITIES):
        for m, offset in zip(methods, offsets):
            rows = [r for r in result["success_rates"] if r["method"] == m and r["p"] == p and r["runs"]]
            if rows:
                x = [r["n"] + offset for r in rows]
                y = [r["rate"] for r in rows]
                err = [[r["rate"] - r["low"] for r in rows], [r["high"] - r["rate"] for r in rows]]
                ax.errorbar(x, y, yerr=err, color=plotting.METHODS[m][0], marker="o",
                            markersize=3, markeredgewidth=0.8, elinewidth=0.8, capsize=1.2)
        ax.set_ylabel(f"$p = {p}$")
        ax.set_yticks([0, 0.5, 1])
        ax.set_ylim(-0.08, 1.08)
    axes[-1].set_xticks(SIZES)
    axes[-1].set_xlabel("$n$")
    fig.supylabel("Success rate", fontsize=10)
    _legend(fig, methods)
    _save(fig, output, "success-rate")


def draw_scaling(result: dict, output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from analysis import plotting
    fig, axes = plt.subplots(1, 3, figsize=(plotting.TEXT_WIDTH, 3.1), sharey=True)
    shown = set()
    for ax, p in zip(axes, PROBABILITIES):
        for s in result["scaling"]:
            if s["p"] != p:
                continue
            pts = [(int(n), v) for n, v in s["medians"].items() if v is not None]
            if not pts:
                continue
            shown.add(s["method"])
            plotting.measured(ax, [n for n, _ in pts], [v for _, v in pts], s["method"])
            if s["models"]:
                grid = np.linspace(SIZES[0], SIZES[-1], 100)
                color = plotting.METHODS[s["method"]][0]
                ax.plot(grid, predict(s["models"], "exponential", grid), color=color, lw=0.7, ls="--")
                ax.plot(grid, predict(s["models"], "polynomial", grid), color=color, lw=0.7, ls=":")
        ax.axhline(result["budgets"]["Q1-A"], color="black", lw=0.5)
        ax.axvline(55, color="#999999", lw=0.5)
        ax.set_yscale("log")
        ax.set_ylim(1e-5, 1e3)
        ax.set_title(f"$p = {p}$")
        ax.set_xlabel("$n$")
    axes[0].set_ylabel("Median running time (s)")
    _legend(fig, plotting.ordered(shown))
    styles = [Line2D([], [], color="0.2", label="Measured median", **plotting.POINT),
              Line2D([], [], color="0.2", ls="--", label="Exponential fit"),
              Line2D([], [], color="0.2", ls=":", label="Polynomial fit")]
    fig.legend(handles=styles, loc="outside lower center", ncols=3)
    _save(fig, output, "scaling")


# The two curves of find-vs-prove overlap: v1 wide and light under v2 narrow, so that both stay visible
# without a dashed line, which means "time to find" in the left panel.
WIDE_UNDER = {"branch_and_bound": {"lw": 2.8, "alpha": 0.45}, "branch_and_bound_v2": {"lw": 1.0}}


def draw_find_vs_prove(result: dict, output: Path) -> None:
    import matplotlib.pyplot as plt
    from analysis import plotting
    f = result["find_vs_prove"]["branch_and_bound_v2"]
    if not f["runs"]:
        return
    fig, (left, right) = plt.subplots(1, 2, figsize=plotting.FULL)
    sizes = [int(n) for n in f["medians_by_size"]]
    color = plotting.METHODS["branch_and_bound_v2"][0]
    left.plot(sizes, [f["medians_by_size"][str(n)]["time"] for n in sizes], color=color, label="Time to prove",
              **plotting.POINT)
    left.plot(sizes, [f["medians_by_size"][str(n)]["best_time"] for n in sizes], color=color, ls="--",
              label="Time to find", **plotting.POINT)
    left.set_yscale("log")
    left.set_xlabel("$n$")
    left.set_ylabel("Median over solved runs (s)")
    left.legend(loc="upper left")
    left.set_title("B&B v2")
    right.set_title("B&B v1 and v2")
    for m in ("branch_and_bound", "branch_and_bound_v2"):
        r = result["find_vs_prove"][m]["ratios"]
        if r:
            plotting.curve(right, [0.0] + r + [1.0], [0] + [(k + 1) / len(r) for k in range(len(r))] + [1], m,
                           drawstyle="steps-post", **WIDE_UNDER[m])
    right.set_xlabel("Time to find / time to prove")
    right.set_ylabel("Share of solved runs")
    right.set_xlim(0, 1)
    right.set_ylim(0, 1.02)
    right.legend(loc="lower right")
    _save(fig, output, "find-vs-prove")


def solved_over_time(runs: list[dict]) -> dict:
    """For each experiment and method: the sorted times of the successful runs and the number of
    instances, so that the number solved within a time t can be drawn (protocol, error bars:
    running times with failures). A run that was not made counts as not solved."""
    out = defaultdict(dict)
    for experiment in ("Q1-A", "Q1-B"):
        for method in EXACT:
            group = [r for r in runs if r["experiment"] == experiment and r["method"] == method]
            if group:
                out[experiment][method] = {"instances": len(group),
                                           "times": sorted(r["time"] for r in group if is_success(r))}
    return dict(out)


def draw_solved_over_time(result: dict, output: Path) -> None:
    import matplotlib.pyplot as plt
    from analysis import plotting
    data = result["solved_over_time"]
    if not data:
        return
    fig, axes = plt.subplots(1, len(data), figsize=plotting.FULL, sharey=False)
    shown = set()
    for ax, (experiment, by_method) in zip(np.atleast_1d(axes), data.items()):
        for m in plotting.ordered(by_method):
            times = by_method[m]["times"]
            if times:
                shown.add(m)
                plotting.curve(ax, [times[0]] + times + [result["budgets"][experiment]], [0] + list(range(1, len(times) + 1)) + [len(times)],
                               m, drawstyle="steps-post")
        ax.set_xscale("log")
        ax.set_xlabel("Time (s)")
        ax.set_title(experiment)
    np.atleast_1d(axes)[0].set_ylabel("Instances solved")
    _legend(fig, plotting.ordered(shown))
    _save(fig, output, "solved-over-time")


def draw_ratio_effect(result: dict, output: Path) -> None:
    import matplotlib.pyplot as plt
    from analysis import plotting
    fig, axes = plt.subplots(1, 3, figsize=(plotting.TEXT_WIDTH, 2.6), sharey=True)
    methods = plotting.ordered({r["method"] for r in result["ratio_effect"]})
    for ax, k in zip(axes, RATIOS):
        for m in methods:
            rows = [r for r in result["ratio_effect"] if r["method"] == m and r["ratio"] == k and r["median_time"]]
            if rows:
                plotting.measured(ax, [r["n"] for r in rows], [r["median_time"] for r in rows], m)
        ax.set_yscale("log")
        ax.set_title(f"$m/n = {k}$")
        ax.set_xlabel("$n$")
    axes[0].set_ylabel("Median running time (s)")
    _legend(fig, methods)
    _save(fig, output, "ratio-m-n")


def draw_dp_memory(result: dict, output: Path) -> None:
    import matplotlib.pyplot as plt
    from analysis import plotting
    if not result["dp_memory"]:
        return
    fig, ax = plt.subplots(figsize=plotting.HALF)
    for m in ("dp_bottom_up", "dp_memoized"):
        rows = [r for r in result["dp_memory"] if r["method"] == m]
        if rows:
            plotting.measured(ax, [r["n"] for r in rows], [max(r["median_mb"], 1e-2) for r in rows], m)
    ax.set_yscale("log")
    ax.set_xlabel("$n$")
    ax.set_ylabel("Median memory used (MB)")
    plotting.legend_above(fig, ax)
    _save(fig, output, "dp-memory")


def _paired_axes(ax, a, b, budget, xlabel, ylabel, *, fit=False):
    """Paired running times in seconds, with the same scale on both axes, so that the distance to the
    diagonal reads as the same ratio everywhere. fit: limits fitted to the measured times (the same on
    both axes) instead of reaching twice the budget, for experiments where every run is far below it."""
    ax.scatter(a, b, s=7, color="#333333", alpha=0.6, linewidths=0, zorder=3)
    if fit:
        lim = (min(min(a), min(b)) * 0.8, max(max(a), max(b)) * 1.25)
    else:
        lim = (min(min(a), min(b)) / 2, budget * 2)
    grid = np.array(lim)
    ax.plot(grid, grid, color="black", lw=0.6)
    ax.plot(grid, grid * 10, color="black", lw=0.6, ls="--")
    ax.plot(grid, grid / 10, color="black", lw=0.6, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel(f"{xlabel} time (s)")
    ax.set_ylabel(f"{ylabel} time (s)")
    if lim[1] / lim[0] < 100:
        from matplotlib.ticker import LogLocator, NullFormatter, StrMethodFormatter
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            axis.set_major_formatter(StrMethodFormatter("{x:g}"))
            axis.set_minor_formatter(NullFormatter())


def draw_paired(result: dict, runs_h1a: dict, output: Path) -> None:
    import matplotlib.pyplot as plt
    from analysis import plotting
    if runs_h1a["dp"]:
        fig, ax = plt.subplots(figsize=(plotting.HALF[0], plotting.HALF[0]))
        _paired_axes(ax, runs_h1a["v2"], runs_h1a["dp"], result["budgets"]["Q1-B"], "B&B v2",
                     "DP, bottom-up", fit=True)
        _save(fig, output, "h1a-paired")
    pair = result["paired_v1_v2"]
    if pair:
        fig, axes = plt.subplots(1, len(pair), figsize=plotting.FULL)
        for ax, (e, v) in zip(np.atleast_1d(axes), pair.items()):
            _paired_axes(ax, v["v1"], v["v2"], result["budgets"][e], "B&B v1", "B&B v2",
                         fit=e == "Q1-B")
            ax.set_title(e)
        _save(fig, output, "v1-v2-paired")


def export(batch: Path, references: Path | None = None) -> Path:
    from analysis import plotting
    runs = load(batch)
    result = analyze(batch, references)
    output = ROOT / "results/figures" / QUESTION if batch.resolve() == RAW.resolve() else batch / "figures" / QUESTION
    output.mkdir(parents=True, exist_ok=True)
    write_summary(output / "summary.txt", result)
    write_tables(output, result)
    (output / "statistics.json").write_text(json.dumps(_finite(result), indent=1, default=_json, allow_nan=False) + "\n",
                                           encoding="utf-8")
    table = paired_times(runs, "Q1-B", lambda r: ratio(r) in H1A_RATIOS)
    common = sorted(set(table.get("dp_bottom_up", {})) & set(table.get("branch_and_bound_v2", {})))
    plotting.use_style()
    draw_success_rate(result, output)
    draw_scaling(result, output)
    draw_find_vs_prove(result, output)
    draw_ratio_effect(result, output)
    draw_dp_memory(result, output)
    draw_solved_over_time(result, output)
    draw_paired(result, {"dp": [table["dp_bottom_up"][i] for i in common],
                         "v2": [table["branch_and_bound_v2"][i] for i in common]}, output)
    return output


def _finite(x):
    """JSON has no infinity: a failure (infinite time) or a missing value is written as null."""
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    if isinstance(x, (float, np.floating)) and not math.isfinite(float(x)):
        return None
    return x


def _json(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=Path, default=RAW, help="directory containing q1a.csv, q1b.csv and q1c.csv")
    parser.add_argument("--references", type=Path, default=ROOT / "data/reference.csv",
                        help="reference values, used to check the proved optima")
    args = parser.parse_args()
    try:
        print(export(args.batch, args.references))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Q1 analysis: {exc}\n")
