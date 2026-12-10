import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from analysis import exact_methods as q1

PILOT = Path(__file__).resolve().parents[1] / "results" / "pilot"


def run(method, instance, n, m, time, status="optimal", experiment="Q1-B", run_status="ok", **fields):
    """The fields of a parsed run that the analysis reads."""
    out = dict(experiment=experiment, method=method, instance=instance, n=n, m=m, p=0.2, time=time,
               time_limit=30.0, status=status if run_status == "ok" else None, run_status=run_status,
               size=5, best_time=None, nodes=None, shuffle=0, stop_reason=None, lower_bound=None)
    return out | fields


def test_median_needs_more_than_half_of_the_instances():
    assert q1.median_or_none([1.0, 2.0, math.inf]) == 2.0
    assert q1.median_or_none([1.0, math.inf]) is None
    assert q1.median_or_none([]) is None


def test_fit_recovers_both_models():
    sizes = [10, 15, 20, 25, 30]
    exponential = q1.fit(sizes, [0.001 * 1.3 ** n for n in sizes])["exponential"]
    assert exponential["a"] == pytest.approx(0.001) and exponential["b"] == pytest.approx(1.3)
    polynomial = q1.fit(sizes, [2e-6 * n ** 3 for n in sizes])["polynomial"]
    assert polynomial["a"] == pytest.approx(2e-6) and polynomial["b"] == pytest.approx(3)


def test_verdict_uses_the_categories_of_esa():
    assert q1._verdict(5, 6, 1, 2) == "underestimates"
    assert q1._verdict(0.1, 0.5, 1, 2) == "overestimates"
    assert q1._verdict(1.2, 1.8, 1, 2) == "strongly consistent"
    assert q1._verdict(1.5, math.inf, 1, 2) == "weakly consistent"


def test_a_failed_median_is_only_known_to_be_above_the_budget():
    # Observed median of failures (infinite): above a prediction below the budget,
    # but compatible with a prediction interval that goes beyond the budget.
    assert q1._verdict(math.inf, math.inf, 1, 20, budget=30) == "underestimates"
    assert q1._verdict(math.inf, math.inf, 10, 50, budget=30) == "weakly consistent"


def test_h1a_counts_failures_with_the_budget():
    runs = []
    for k in range(4):
        name = f"i{k}"
        runs.append(run("dp_bottom_up", name, 10, 40, 0.01))
        runs.append(run("brute_force", name, 10, 40, 0.02))
        runs.append(run("branch_and_bound", name, 10, 40, 0.02))
        # branch and bound v2 fails on every instance: it counts with 30 s
        runs.append(run("branch_and_bound_v2", name, 10, 40, 30.0, status="feasible"))
    runs.append(run("dp_bottom_up", "other", 10, 20, 0.01))     # m/n = 2: not in H1a
    result = q1.hypothesis_h1a(runs)
    assert result["instances"] == 4
    v2 = result["against"]["branch_and_bound_v2"]
    assert (v2["wins"], v2["losses"]) == (4, 0)
    assert v2["p_value"] == pytest.approx(1 / 16)      # 4 pairs: exact one-sided p-value 2^-4
    assert not v2["significant"] and not result["confirmed"]


def test_find_vs_prove_uses_the_successful_runs_only():
    runs = [run("branch_and_bound_v2", "a", 10, 20, 2.0, best_time=0.5, nodes=10),
            run("branch_and_bound_v2", "b", 10, 20, 30.0, status="feasible", best_time=1.0, nodes=10),
            run("greedy", "a", 10, 20, 0.001, status="feasible")]
    result = q1.find_vs_prove(runs)
    assert result["runs"] == 1 and result["ratios"] == [0.25]
    assert result["greedy_optimal"] == 1


@pytest.mark.skipif(not (PILOT / "q1a.csv").exists(), reason="no pilot batch")
def test_export_runs_on_the_pilot(tmp_path):
    for name in ("q1a.csv", "q1b.csv", "q1c.csv"):
        shutil.copy(PILOT / name, tmp_path / name)
    output = q1.export(tmp_path)
    assert output == tmp_path / "figures" / "exact-methods"
    for name in ("summary.txt", "statistics.json", "q1-success.tex", "q1-models.tex", "q1-benchmarks.tex",
                 "success-rate.pdf", "scaling.pdf"):
        assert (output / name).exists(), name
