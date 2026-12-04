"""Q2: quality of the heuristics on the benchmarks (protocol, Section "Q2").

Reads the runs of experiment Q2 and the reference values, and writes the tables, the figures
and the test results used by the section "Heuristics on the benchmarks" of the report.

Input (data contract)
- <batch>/q2.csv: one row per run;
- <references>: instance, type (optimal, best_known or lp_bound), value, source.

Definitions
- Compared runs: the runs on the shuffles k >= 1. The runs on the file order (shuffle 0) are
  only used to measure the effect of the order of the subsets.
- Value of a run: the size of its cover. A run without a cover (run_status other than ok, or
  status none) has no value. It is counted in "runs", not in "covers".
- Unit: the instance. For each instance and method, the sizes of the runs are averaged first;
  every test receives one value per instance and per method.
- Reference z_ref: the optimal value if there is one, otherwise the best known value.
  Gap g = (z - z_ref) / z_ref, and gap to the LP bound g_LB = (z - LB) / LB.
- Overrun: time > time_limit + 1.
- Hit: a run whose cover has at most z_ref subsets and that is not an overrun.
- Time of a run: best_time when the method records it, otherwise time. RWLS and simulated
  annealing always run until the budget, so only best_time says when they found their cover.

Rules of the protocol (Q2, statistical plan and rules decided in advance)
- One-sided tests for the hypotheses: H2a tests that the greedy gap is larger on CLR than on
  CYC, H2b that RWLS has smaller gaps than greedy. The comparisons with RWLS stay two-sided.
- H2b, "most instances": the instances counted are those where the mean greedy cover is above
  the reference value. RWLS must win on more than half of them; a tie counts against RWLS.
- No cover: an instance where a method has no cover is left out of the tests that involve this
  method and listed in the output. It stays in the performance profiles. If there is such an
  instance, the tests are also given with the worst rank for the failures.

Output, in results/figures/heuristics/ for the main batch, in <batch>/figures/heuristics/
otherwise (trial and pilot batches):
- summary.csv: one row per instance and method;
- q2-tables.tex: one table per family, and the mean gaps by family;
- statistics.json and summary.txt: Friedman test, comparisons with RWLS, decisions on H2a and
  H2b, effect of the order, position of best_time in the budget;
- gap-boxplots.pdf, performance-profile.pdf, order-effect.pdf, best-time.pdf.

Usage: python analysis/heuristics.py [--batch DIR] [--references FILE]
"""

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # so that "python analysis/heuristics.py" finds the analysis folder
    sys.path.insert(0, str(ROOT))

from setcover import stats  # noqa: E402

RAW = ROOT / "results/raw"
QUESTION = "heuristics"

METHODS = ("greedy", "greedy_random", "greedy_clean", "rwls", "simulated_annealing")
CONTROL = "rwls"                      # reference method of the comparisons, chosen in the protocol
FAMILIES = ("e", "clr", "cyc", "sts")
RUN_STATES = ("ok", "killed", "crash", "not_run")
STATUSES = ("optimal", "feasible", "none")
ALPHA = 0.05
LATE = 0.9                            # a cover found after 90% of the budget is "late"
TABLE_LABELS = {"greedy": "Greedy", "greedy_random": "Greedy, random ties",
                "greedy_clean": "Greedy (clean)", "rwls": "RWLS", "simulated_annealing": "SA"}


# ----------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------

def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_references(path: Path) -> dict[str, dict]:
    """{instance: {"value": z_ref, "type": optimal or best_known, "lp_bound": LB or None}}."""
    found = defaultdict(dict)
    for row in read_csv(path):
        instance, kind, value = row["instance"], row["type"], int(row["value"])
        if kind not in ("optimal", "best_known", "lp_bound") or kind in found[instance] or value <= 0:
            raise ValueError(f"{instance}: invalid or duplicate reference {kind}={value}")
        found[instance][kind] = value
    refs = {}
    for instance, values in found.items():
        if "optimal" in values and "best_known" in values:
            raise ValueError(f"{instance}: both an optimal and a best known value")
        kind = "optimal" if "optimal" in values else "best_known"
        if kind in values:
            refs[instance] = {"value": values[kind], "type": kind, "lp_bound": values.get("lp_bound")}
    return refs


def read_runs(path: Path) -> list[dict]:
    """The runs of Q2, checked. size is None when the run returned no cover."""
    runs, seen = [], set()
    for row in read_csv(path):
        key = row["run_id"]
        if key in seen:
            raise ValueError(f"{key}: duplicate run")
        seen.add(key)
        if row["experiment"] != "Q2" or row["method"] not in METHODS:
            raise ValueError(f"{key}: not a run of Q2 ({row['experiment']}, {row['method']})")
        state = row["run_status"]
        if state not in RUN_STATES:
            raise ValueError(f"{key}: unknown run status {state!r}")
        budget = float(row["time_limit"])
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError(f"{key}: invalid budget")
        size = elapsed = best_time = None
        if state != "not_run":
            elapsed = float(row["time"])
        if state == "ok":
            # The protocol stops the campaign on an invalid result: it must never reach the analysis.
            if row["valid"] != "1" or row["status"] not in STATUSES:
                raise ValueError(f"{key}: invalid result")
            if row["status"] != "none":
                size = int(row["size"])
                best_time = float(row["best_time"]) if row.get("best_time") else None
            elif row["size"]:
                raise ValueError(f"{key}: a size with status 'none'")
        runs.append({"run_id": key, "method": row["method"], "instance": row["instance"],
                     "family": row["family"], "shuffle": int(row["shuffle"]), "budget": budget,
                     "state": state, "size": size, "time": elapsed, "best_time": best_time})
    if not runs:
        raise ValueError("q2.csv contains no run")
    return runs


def instance_order(instance: str, family: str) -> tuple:
    """Families in the order of the report, then the number in the name (sts9 before sts27)."""
    rank = FAMILIES.index(family) if family in FAMILIES else len(FAMILIES)
    digits = re.findall(r"\d+", instance)
    return rank, int(digits[-1]) if digits else 0, instance


# ----------------------------------------------------------------------------
# One row per instance and method
# ----------------------------------------------------------------------------

def run_time(run: dict) -> float:
    return run["best_time"] if run["best_time"] is not None else run["time"]


def summarize(runs: list[dict], refs: dict[str, dict]) -> list[dict]:
    """Aggregate the runs on the shuffles k >= 1, per instance and method."""
    groups = defaultdict(list)
    for run in runs:
        if run["shuffle"] >= 1:
            groups[run["instance"], run["method"]].append(run)
    rows = []
    for (instance, method), group in groups.items():
        if instance not in refs:
            raise ValueError(f"{instance}: no reference value")
        ref = refs[instance]
        budgets = {r["budget"] for r in group}
        if len(budgets) != 1:
            raise ValueError(f"{instance}, {method}: runs with different budgets {sorted(budgets)}")
        budget = budgets.pop()
        covers = [r for r in group if r["size"] is not None]
        sizes = [r["size"] for r in covers]
        # An overrun does not count as reaching the reference, and its time is not used.
        hits = [r for r in covers if r["size"] <= ref["value"] and r["time"] <= budget + 1]
        avg = mean(sizes) if sizes else None
        bound = ref["lp_bound"]
        rows.append({
            "instance": instance, "family": group[0]["family"], "method": method, "budget_s": budget,
            "runs": len(group), "covers": len(covers),
            "not_run": sum(r["state"] == "not_run" for r in group),
            "crashed": sum(r["state"] == "crash" for r in group),
            "killed": sum(r["state"] == "killed" for r in group),
            "overruns": sum(r["time"] is not None and r["time"] > budget + 1 for r in group),
            "best_size": min(sizes) if sizes else None, "mean_size": avg,
            "median_size": median(sizes) if sizes else None, "worst_size": max(sizes) if sizes else None,
            "hits": len(hits), "mean_hit_time_s": mean(run_time(r) for r in hits) if hits else None,
            "below_reference": sum(r["size"] < ref["value"] for r in covers),
            "reference": ref["value"], "reference_type": ref["type"], "lp_bound": bound,
            "gap_pct": 100 * (avg - ref["value"]) / ref["value"] if sizes else None,
            "lp_gap_pct": 100 * (avg - bound) / bound if sizes and bound else None,
        })
    rows.sort(key=lambda r: (instance_order(r["instance"], r["family"]), METHODS.index(r["method"])))
    return rows


def by_instance(rows: list[dict], field: str) -> dict[str, dict[str, float]]:
    """{instance: {method: value}}, without the missing values."""
    table = defaultdict(dict)
    for row in rows:
        if row[field] is not None:
            table[row["instance"]][row["method"]] = row[field]
    return table


def complete(table: dict, methods) -> list[str]:
    """Instances where every given method has a value, in the order of the table."""
    return [i for i, values in table.items() if all(m in values for m in methods)]


# ----------------------------------------------------------------------------
# Tests of the protocol
# ----------------------------------------------------------------------------

def _wtl(result) -> dict:
    return {"wins": result.wins, "ties": result.ties, "losses": result.losses}


def _with_worst_rank(table: dict, instances, methods) -> list[list[float]]:
    """One row per instance; a method without a value gets one worse than every measured value.

    The value is far enough from the measured ones for its difference with any of them to be
    the largest of all: the failure has the worst rank in the Friedman test and the largest
    rank in the Wilcoxon test. Two failures on the same instance are a tie.
    """
    values = [v for row in table.values() for v in row.values()]
    penalty = max(values) + (max(values) - min(values)) + 1
    return [[table.get(i, {}).get(m, penalty) for m in methods] for i in instances]


def _friedman_and_control(scores, methods) -> dict:
    test = stats.friedman(scores)
    out = {"instances_used": len(scores),
           "friedman": {"average_ranks": dict(zip(methods, map(float, test.average_ranks))),
                        "f_stat": test.f_stat, "df1": test.df1, "df2": test.df2,
                        "p_value": test.p_value, "significant": bool(test.p_value < ALPHA)}}
    if CONTROL in methods:
        # Two-sided: these comparisons are not hypotheses. To be read only when the Friedman
        # test is significant (protocol, statistical plan).
        control = stats.wilcoxon_vs_control(scores, methods.index(CONTROL), alpha=ALPHA)
        out["against_control"] = {
            methods[i]: {"p_value": float(p), "p_holm": float(q), "differs": bool(r), **_wtl(w)}
            for i, p, q, r, w in zip(control.others, control.p_values, control.p_adjusted,
                                     control.rejected, control.wtl)}
    return out


def compare_methods(rows: list[dict]) -> dict:
    """Friedman test on the mean gaps, then every method against RWLS (Wilcoxon and Holm)."""
    gaps = by_instance(rows, "gap_pct")
    methods = [m for m in METHODS if any(m in v for v in gaps.values())]
    kept = complete(gaps, methods)
    instances = list(dict.fromkeys(r["instance"] for r in rows))   # also those without any cover
    left_out = [i for i in instances if i not in kept]
    out = {"methods": methods, "instances_used": len(kept), "instances_left_out": left_out}
    if len(methods) < 3:
        out["skipped"] = "at least 3 methods are needed"
        return out
    if len(kept) >= 2:
        out.update(_friedman_and_control([[gaps[i][m] for m in methods] for i in kept], methods))
    else:
        out["skipped"] = "at least 2 instances where every method has a cover are needed"
    if left_out and len(instances) >= 2:
        # Check that leaving the failures out does not change the conclusion.
        out["worst_rank"] = _friedman_and_control(_with_worst_rank(gaps, instances, methods), methods)
    return out


def family_overview(rows: list[dict]) -> list[dict]:
    """Per family and method: mean gaps over the instances, hits, and wins against RWLS."""
    sizes = by_instance(rows, "mean_size")
    out = []
    for family in dict.fromkeys(r["family"] for r in rows):
        for method in METHODS:
            group = [r for r in rows if r["family"] == family and r["method"] == method]
            if not group:
                continue
            valued = [r for r in group if r["gap_pct"] is not None]
            lp = [r["lp_gap_pct"] for r in valued if r["lp_gap_pct"] is not None]
            pairs = [i for i in (r["instance"] for r in valued) if CONTROL in sizes[i]]
            wtl = stats.win_tie_loss([sizes[i][method] for i in pairs], [sizes[i][CONTROL] for i in pairs])
            out.append({"family": family, "method": method, "instances": len(group),
                        "instances_with_cover": len(valued),
                        "mean_gap_pct": mean(r["gap_pct"] for r in valued) if valued else None,
                        "mean_lp_gap_pct": mean(lp) if lp else None,
                        "hits": sum(r["hits"] for r in group), "runs": sum(r["runs"] for r in group),
                        "wins_vs_rwls": wtl.wins, "ties_vs_rwls": wtl.ties, "losses_vs_rwls": wtl.losses})
    return out


def hypothesis_h2a(rows: list[dict]) -> dict:
    """H2a: the greedy gap is larger on CLR than on CYC (exact Mann-Whitney test)."""
    gaps = {f: [r["gap_pct"] for r in rows if r["method"] == "greedy" and r["family"] == f
                and r["gap_pct"] is not None] for f in ("clr", "cyc")}
    if not gaps["clr"] or not gaps["cyc"]:
        return {"skipped": "greedy gaps are needed on both CLR and CYC"}
    # One-sided, in the direction of the hypothesis: the gaps are larger on CLR than on CYC.
    one_sided = stats.mann_whitney_exact(gaps["clr"], gaps["cyc"], alternative="greater")
    two_sided = stats.mann_whitney_exact(gaps["clr"], gaps["cyc"])
    medians = {f: median(g) for f, g in gaps.items()}
    left_out = [r["instance"] for r in rows if r["method"] == "greedy" and r["family"] in gaps
                and r["gap_pct"] is None]
    return {"n_clr": len(gaps["clr"]), "n_cyc": len(gaps["cyc"]), "instances_left_out": left_out,
            "median_gap_pct_clr": medians["clr"], "median_gap_pct_cyc": medians["cyc"],
            "u_statistic": one_sided.statistic, "p_value": one_sided.p_value,
            "p_value_two_sided": two_sided.p_value,   # for information only
            "confirmed": bool(medians["clr"] > medians["cyc"] and one_sided.p_value < ALPHA)}


def against_greedy(rows: list[dict], refs: dict[str, dict], method: str) -> dict:
    """H2b for RWLS (and the same figures for simulated annealing): method against greedy.

    The test is a one-sided Wilcoxon test on the mean gaps: the method has smaller gaps than
    greedy. The instances counted for "most instances" are those where the mean greedy cover is
    above the reference value: where greedy is already at the reference, the method cannot do
    better. On these instances a tie counts against the method. r is the share of the greedy
    gap that the method removes on the same instances: r = (z_G - z_method) / (z_G - z_ref).
    """
    sizes = by_instance(rows, "mean_size")
    gaps = by_instance(rows, "gap_pct")
    pairs = complete(gaps, (method, "greedy"))
    if not pairs:
        return {"skipped": f"no instance with a cover for both {method} and greedy"}
    test = stats.wilcoxon([gaps[i][method] for i in pairs], [gaps[i]["greedy"] for i in pairs],
                          alternative="less")
    above = [i for i in pairs if sizes[i]["greedy"] > refs[i]["value"]]
    wins_above = sum(sizes[i][method] < sizes[i]["greedy"] for i in above)
    shares = {i: (sizes[i]["greedy"] - sizes[i][method]) / (sizes[i]["greedy"] - refs[i]["value"])
              for i in above}
    out = {"instances": len(pairs), **_wtl(test.wtl), "p_value": test.p_value,
           "pairs_used_by_the_test": test.n_used,
           "instances_above_reference": len(above), "wins_above_reference": wins_above,
           "confirmed": bool(wins_above > len(above) / 2 and test.p_value < ALPHA),
           "share_removed": shares,
           "median_share_removed": median(shares.values()) if shares else None,
           "mean_share_removed": mean(shares.values()) if shares else None}
    instances = list(dict.fromkeys(r["instance"] for r in rows))
    out["instances_left_out"] = [i for i in instances if i not in pairs]
    if out["instances_left_out"]:
        # The same test with the worst rank for the failures.
        ours, greedy = zip(*_with_worst_rank(gaps, instances, (method, "greedy")))
        worst = stats.wilcoxon(ours, greedy, alternative="less")
        out["worst_rank"] = {"instances": len(instances), **_wtl(worst.wtl), "p_value": worst.p_value}
    return out


def order_effect(runs: list[dict]) -> dict:
    """Covers on the file order (shuffle 0) against the covers on the shuffles, per method."""
    out = {}
    for method in METHODS:
        file_order, shuffled, family = defaultdict(list), defaultdict(list), {}
        for run in runs:
            if run["method"] == method and run["size"] is not None:
                (file_order if run["shuffle"] == 0 else shuffled)[run["instance"]].append(run["size"])
                family[run["instance"]] = run["family"]
        both = sorted((i for i in file_order if i in shuffled), key=lambda i: instance_order(i, family[i]))
        if not both:
            continue
        rows = [{"instance": i, "family": family[i], "file_order": mean(file_order[i]),
                 "shuffled_mean": mean(shuffled[i]), "shuffled_min": min(shuffled[i]),
                 "shuffled_max": max(shuffled[i]),
                 "change_pct": 100 * (mean(shuffled[i]) - mean(file_order[i])) / mean(file_order[i])}
                for i in both]
        # A win: the file order gives a smaller cover than the mean of the shuffles.
        wtl = stats.win_tie_loss([r["file_order"] for r in rows], [r["shuffled_mean"] for r in rows])
        out[method] = {"instances": rows, "file_order_vs_shuffles": _wtl(wtl),
                       "median_change_pct": median(r["change_pct"] for r in rows)}
    return out


def best_time_positions(runs: list[dict]) -> dict:
    """best_time divided by the budget, for the methods that record best_time."""
    out = {}
    for method in METHODS:
        ratios = sorted(r["best_time"] / r["budget"] for r in runs
                        if r["method"] == method and r["shuffle"] >= 1 and r["best_time"] is not None)
        if ratios:
            out[method] = {"runs": len(ratios), "median": median(ratios),
                           "share_late": sum(x > LATE for x in ratios) / len(ratios), "ratios": ratios}
    return out


def performance_profiles(rows: list[dict]) -> dict:
    """For each method, the sorted ratios z / z_ref of its instances, and the number of instances.

    The profile at tau is the share of all instances with a ratio of at most tau. An instance
    without a cover has no ratio, so it never counts: failures are kept, not removed.
    """
    instances = list(dict.fromkeys(r["instance"] for r in rows))
    out = {"instances": len(instances), "ratios": {}}
    for method in METHODS:
        ratios = sorted(r["mean_size"] / r["reference"] for r in rows
                        if r["method"] == method and r["mean_size"] is not None)
        if any(r["method"] == method for r in rows):
            out["ratios"][method] = ratios
    return out


def analyze(batch: Path, references: Path) -> dict:
    """Everything the report needs, as plain Python values."""
    runs = read_runs(batch / "q2.csv")
    refs = read_references(references)
    rows = summarize(runs, refs)
    if not rows:
        raise ValueError("q2.csv contains no run on a shuffle k >= 1")
    return {
        "rows": rows,
        "runs": {"total": len(runs), "compared": sum(r["shuffle"] >= 1 for r in runs),
                 "without_cover": sum(r["shuffle"] >= 1 and r["size"] is None for r in runs),
                 "overruns": sum(r["overruns"] for r in rows),
                 "below_reference": [(r["instance"], r["method"], r["below_reference"])
                                     for r in rows if r["below_reference"]]},
        "comparison": compare_methods(rows),
        "families": family_overview(rows),
        "h2a": hypothesis_h2a(rows),
        "h2b": against_greedy(rows, refs, "rwls"),
        "simulated_annealing_vs_greedy": against_greedy(rows, refs, "simulated_annealing"),
        "order_effect": order_effect(runs),
        "best_time": best_time_positions(runs),
        "profiles": performance_profiles(rows),
    }


# ----------------------------------------------------------------------------
# Tables and text
# ----------------------------------------------------------------------------

def _fmt(value, spec: str) -> str:
    return "--" if value is None else format(value, spec)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_tables(path: Path, result: dict, per_table: int = 6) -> None:
    """One table per family (split every per_table instances), then the gaps by family."""
    rows = result["rows"]
    lines = []
    for family in dict.fromkeys(r["family"] for r in rows):
        instances = list(dict.fromkeys(r["instance"] for r in rows if r["family"] == family))
        for start in range(0, len(instances), per_table):
            part = instances[start:start + per_table]
            lines += [r"\begin{table}[htbp]\centering\small",
                      r"\begin{tabular}{|l|r|l|r|r|r|r|r|r|}\hline",
                      r"Instance & $\zref$ & Method & Best & Mean & Hits & Time (s) & $g$ (\%) & $g_{\LB}$ (\%) \\ \hline"]
            for instance in part:
                group = [r for r in rows if r["instance"] == instance]
                proved = "$^{*}$" if group[0]["reference_type"] == "optimal" else ""
                for k, row in enumerate(group):
                    head = [instance.replace("_", r"\_"), f"{row['reference']}{proved}"] if k == 0 else ["", ""]
                    cells = head + [TABLE_LABELS[row["method"]], _fmt(row["best_size"], "d"),
                                    _fmt(row["mean_size"], ".1f"), f"{row['hits']}/{row['runs']}",
                                    _fmt(row["mean_hit_time_s"], ".3g"), _fmt(row["gap_pct"], ".1f"),
                                    _fmt(row["lp_gap_pct"], ".1f")]
                    end = r" \\ \hline" if k == len(group) - 1 else r" \\ \cline{3-9}"
                    lines.append(" & ".join(cells) + end)
            more = " (continued)" if start else ""
            lines += [r"\end{tabular}",
                      rf"\caption{{Family {family.upper()}{more}. Best and mean size over the runs, number of "
                      r"runs that reach the reference value $\zref$, mean time of these runs, and mean gaps. "
                      r"A star marks a proved optimum.}",
                      rf"\label{{tab:q2-{family}{'-' + str(start // per_table + 1) if start else ''}}}",
                      r"\end{table}", ""]
    lines += [r"\begin{table}[htbp]\centering\small",
              r"\begin{tabular}{|l|l|r|r|r|r|}\hline",
              r"Family & Method & Mean $g$ (\%) & Mean $g_{\LB}$ (\%) & Hits & Against RWLS \\ \hline"]
    for row in result["families"]:
        versus = "--" if row["method"] == CONTROL else \
            f"{row['wins_vs_rwls']} / {row['ties_vs_rwls']} / {row['losses_vs_rwls']}"
        lines.append(" & ".join([row["family"].upper(), TABLE_LABELS[row["method"]],
                                 _fmt(row["mean_gap_pct"], ".1f"), _fmt(row["mean_lp_gap_pct"], ".1f"),
                                 f"{row['hits']}/{row['runs']}", versus]) + r" \\ \hline")
    lines += [r"\end{tabular}",
              r"\caption{Mean gaps over the instances of each family, runs that reach the reference value, "
              r"and, in the last column, number of instances where the method has a smaller, an equal or a larger "
              r"mean cover than RWLS.}",
              r"\label{tab:q2-families}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _comparison_lines(comparison: dict, prefix: str) -> list[str]:
    """Friedman test and comparisons with the control, as sentences."""
    test = comparison["friedman"]
    ranks = ", ".join(f"{m} {r:.2f}" for m, r in test["average_ranks"].items())
    out = [f"{prefix}Friedman (Iman-Davenport) on {comparison['instances_used']} instances: "
           f"F({test['df1']}, {test['df2']}) = {test['f_stat']:.3f}, p = {test['p_value']:.4g}, "
           f"{'significant' if test['significant'] else 'not significant'} at {ALPHA:.0%}.",
           f"{prefix}Average ranks: {ranks}."]
    for method, row in comparison.get("against_control", {}).items():
        out.append(f"{prefix}{method} against {CONTROL}: {row['wins']} wins, {row['ties']} ties, "
                   f"{row['losses']} losses, two-sided p = {row['p_value']:.4g}, Holm p = {row['p_holm']:.4g}"
                   f"{', differs' if row['differs'] else ', no significant difference'}.")
    return out


def write_summary(path: Path, result: dict) -> None:
    """The figures of the tests in plain text, to be quoted in the report."""
    out = [f"Runs: {result['runs']['compared']} compared, {result['runs']['without_cover']} without a cover, "
           f"{result['runs']['overruns']} overruns."]
    comparison = result["comparison"]
    if "friedman" in comparison:
        out += _comparison_lines(comparison, "")
    else:
        out.append(f"Friedman test skipped: {comparison['skipped']}.")
    if comparison["instances_left_out"]:
        out.append(f"Instances left out of the tests (a method has no cover): {', '.join(comparison['instances_left_out'])}.")
    if "worst_rank" in comparison:
        out += _comparison_lines(comparison["worst_rank"], "With the worst rank for the failures: ")
    h2a = result["h2a"]
    if "skipped" in h2a:
        out.append(f"H2a skipped: {h2a['skipped']}.")
    else:
        out.append(f"H2a: median greedy gap {h2a['median_gap_pct_clr']:.2f}% on {h2a['n_clr']} CLR instances, "
                   f"{h2a['median_gap_pct_cyc']:.2f}% on {h2a['n_cyc']} CYC instances, exact one-sided "
                   f"Mann-Whitney p = {h2a['p_value']:.4g} (two-sided {h2a['p_value_two_sided']:.4g}, for "
                   f"information): {'confirmed' if h2a['confirmed'] else 'not confirmed'}.")
        if h2a["instances_left_out"]:
            out.append(f"H2a, instances left out (greedy has no cover): {', '.join(h2a['instances_left_out'])}.")
    for name, key in (("H2b, RWLS", "h2b"), ("Simulated annealing", "simulated_annealing_vs_greedy")):
        row = result[key]
        if "skipped" in row:
            out.append(f"{name} against greedy skipped: {row['skipped']}.")
            continue
        share = "" if row["median_share_removed"] is None else \
            f", median share of the greedy gap removed {row['median_share_removed']:.2f}"
        verdict = f": {'confirmed' if row['confirmed'] else 'not confirmed'}" if key == "h2b" else ""
        out.append(f"{name} against greedy on {row['instances']} instances: {row['wins']} wins, {row['ties']} ties, "
                   f"{row['losses']} losses, one-sided Wilcoxon p = {row['p_value']:.4g}. Greedy is above the "
                   f"reference value on {row['instances_above_reference']} instances, with "
                   f"{row['wins_above_reference']} wins{share}{verdict}.")
        if "worst_rank" in row:
            worst = row["worst_rank"]
            out.append(f"{name} against greedy with the worst rank for the failures, on {worst['instances']} "
                       f"instances: {worst['wins']} wins, {worst['ties']} ties, {worst['losses']} losses, "
                       f"one-sided Wilcoxon p = {worst['p_value']:.4g}.")
    for method, row in result["order_effect"].items():
        wtl = row["file_order_vs_shuffles"]
        out.append(f"Order of the subsets, {method}: the file order gives a smaller cover than the mean of the "
                   f"shuffles on {wtl['wins']} instances, the same on {wtl['ties']}, a larger one on {wtl['losses']}; "
                   f"median change from the file order to the shuffles {row['median_change_pct']:+.1f}%.")
    for method, row in result["best_time"].items():
        out.append(f"best_time / budget, {method}: median {row['median']:.2f}, "
                   f"{row['share_late']:.0%} of {row['runs']} runs after {LATE:.0%} of the budget.")
    for instance, method, count in result["runs"]["below_reference"]:
        out.append(f"Below the reference value: {method} on {instance}, {count} run(s). To be checked and stated.")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def _save(fig, output: Path, name: str) -> None:
    # Same call as plotting.save, which only writes to results/figures: a trial batch must not.
    import matplotlib.pyplot as plt
    fig.savefig(output / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def _legend(fig, methods, lines: bool = False) -> None:
    """One legend above the panels, with the colour and the label of each method.

    plotting.legend_above puts up to 4 labels on a row, which is too wide for our 5 methods.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from analysis import plotting
    handles = [Line2D([], [], color=plotting.METHODS[m][0], label=plotting.METHODS[m][1]) if lines
               else Patch(color=plotting.METHODS[m][0], label=plotting.METHODS[m][1]) for m in methods]
    fig.legend(handles=handles, loc="outside upper center", ncols=min(len(handles), 3))


def draw_gap_boxplots(result: dict, output: Path) -> None:
    """One panel per family, one box per method: mean gap of each instance of the family."""
    import matplotlib.pyplot as plt
    from analysis import plotting
    rows = result["rows"]
    families = list(dict.fromkeys(r["family"] for r in rows))
    methods = plotting.ordered({r["method"] for r in rows})
    fig, axes = plt.subplots(1, len(families), figsize=plotting.FULL, squeeze=False)
    for ax, family in zip(axes[0], families):
        data = [[r["gap_pct"] for r in rows if r["family"] == family and r["method"] == m
                 and r["gap_pct"] is not None] for m in methods]
        shown = [(d, m) for d, m in zip(data, methods) if d]
        if not shown:
            continue
        boxes = ax.boxplot([d for d, _ in shown], positions=list(range(len(shown))), widths=0.6,
                           patch_artist=True, medianprops={"color": "black"}, flierprops={"markersize": 3})
        for patch, (_, m) in zip(boxes["boxes"], shown):
            patch.set_facecolor(plotting.METHODS[m][0])
        count = len({r["instance"] for r in rows if r["family"] == family})
        ax.set_title(f"{family.upper()} ({count} instances)")
        ax.set_xticks([])
    axes[0][0].set_ylabel("Gap to the reference value (%)")
    _legend(fig, methods)
    _save(fig, output, "gap-boxplots")


def draw_performance_profile(result: dict, output: Path) -> None:
    """Share of the instances whose mean cover is within a factor tau of the reference value."""
    import matplotlib.pyplot as plt
    from analysis import plotting
    profiles = result["profiles"]
    total = profiles["instances"]
    ratios = [x for values in profiles["ratios"].values() for x in values]
    low, high = min([1.0] + ratios), max([1.0] + ratios) * 1.02
    fig, ax = plt.subplots(figsize=plotting.FULL)
    for method in plotting.ordered(profiles["ratios"]):
        values = profiles["ratios"][method]
        xs = [low] + values + [high]
        ys = [0] + [(k + 1) / total for k in range(len(values))] + [len(values) / total]
        plotting.curve(ax, xs, ys, method, drawstyle="steps-post")
    ax.set_xlabel(r"Factor $\tau$ of the reference value")
    ax.set_ylabel(r"Share of instances with $z / z_{\mathrm{ref}} \leq \tau$")
    ax.set_xlim(low, high)
    ax.set_ylim(0, 1.02)
    _legend(fig, plotting.ordered(profiles["ratios"]), lines=True)
    _save(fig, output, "performance-profile")


def draw_order_effect(result: dict, output: Path) -> None:
    """Greedy on the shuffles, relative to greedy on the file order, instance by instance."""
    import matplotlib.pyplot as plt
    from analysis import plotting
    effect = result["order_effect"].get("greedy") or next(iter(result["order_effect"].values()), None)
    if effect is None:
        (output / "order-effect.pdf").unlink(missing_ok=True)
        return
    rows = effect["instances"]
    xs = range(len(rows))
    ys = [r["change_pct"] for r in rows]
    low = [100 * (r["shuffled_mean"] - r["shuffled_min"]) / r["file_order"] for r in rows]
    high = [100 * (r["shuffled_max"] - r["shuffled_mean"]) / r["file_order"] for r in rows]
    fig, ax = plt.subplots(figsize=plotting.FULL)
    ax.axhline(0, color="black", linewidth=0.6)
    # One point per instance, no line: the instances are not ordered on a scale.
    ax.errorbar(xs, ys, yerr=[low, high], color=plotting.METHODS["greedy"][0], linestyle="none", **plotting.POINT)
    ax.set_xticks(list(xs), [r["instance"].removeprefix("scp") for r in rows], rotation=90)
    ax.set_ylabel("Change of the greedy cover size (%)")
    _save(fig, output, "order-effect")


def draw_best_time(result: dict, output: Path) -> None:
    """Cumulative distribution of best_time / budget over the runs."""
    import matplotlib.pyplot as plt
    from analysis import plotting
    positions = result["best_time"]
    if not positions:
        (output / "best-time.pdf").unlink(missing_ok=True)
        return
    fig, ax = plt.subplots(figsize=plotting.HALF)
    for method in plotting.ordered(positions):
        ratios = positions[method]["ratios"]
        xs = [0.0] + ratios + [max(1.0, ratios[-1])]
        ys = [0] + [(k + 1) / len(ratios) for k in range(len(ratios))] + [1]
        plotting.curve(ax, xs, ys, method, drawstyle="steps-post")
    ax.set_xlabel("Time of the best cover / budget")
    ax.set_ylabel("Share of runs")
    ax.set_xlim(0, None)
    ax.set_ylim(0, 1.02)
    plotting.legend_above(fig, ax)
    _save(fig, output, "best-time")


def export(batch: Path, references: Path) -> Path:
    from analysis import plotting
    result = analyze(batch, references)
    output = ROOT / "results/figures" / QUESTION if batch.resolve() == RAW else batch / "figures" / QUESTION
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "summary.csv", result["rows"])
    write_tables(output / "q2-tables.tex", result)
    write_summary(output / "summary.txt", result)
    (output / "statistics.json").write_text(
        json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2, default=float) + "\n",
        encoding="utf-8")
    plotting.use_style()
    draw_gap_boxplots(result, output)
    draw_performance_profile(result, output)
    draw_order_effect(result, output)
    draw_best_time(result, output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=Path, default=RAW, help="directory containing q2.csv")
    parser.add_argument("--references", type=Path, default=ROOT / "data/reference.csv")
    args = parser.parse_args()
    try:
        print(export(args.batch, args.references))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Q2 analysis: {exc}\n")
