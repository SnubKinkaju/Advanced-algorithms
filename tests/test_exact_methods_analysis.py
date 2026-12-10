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
               size=5, best_time=None, nodes=None, shuffle=0, stop_reason=None, lower_bound=None,
               valid=run_status == "ok")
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
    assert q1._verdict(5, 6, 1, 2, budget=30) == "underestimates"
    assert q1._verdict(0.1, 0.5, 1, 2, budget=30) == "overestimates"
    assert q1._verdict(1.2, 1.8, 1, 2, budget=30) == "strongly consistent"
    assert q1._verdict(1.5, math.inf, 1, 2, budget=30) == "weakly consistent"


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


def _q1_row(run_id, experiment, method, instance, n, m, p="0.2", **changes):
    """A valid run of an exact method on a generated instance (file order), as run.py writes it."""
    from test_results import base_run
    row = base_run(run_id=run_id, experiment=experiment, method=method, instance=instance, family="generated",
                   n=str(n), m=str(m), p=p, shuffle="0", seed="1000", time_limit="30", size="3",
                   status="optimal", timed_out="0", lower_bound="3", nodes="10", best_time="", time="0.5")
    row.update(changes)
    return row


def _failed_row(run_id, experiment, method, instance, n, m, state, time, p="0.2"):
    """A run that was killed (60 s after its budget) or that crashed: no result columns."""
    row = _q1_row(run_id, experiment, method, instance, n, m, p=p, run_status=state, time=str(time),
                  error="stopped" if state == "killed" else "Traceback")
    for column in ("size", "status", "timed_out", "stop_reason", "lower_bound", "nodes", "best_time",
                   "lp_time", "valid", "peak_memory_mb"):
        row[column] = ""
    return row


def test_killed_crashed_overrun_and_not_run_runs(tmp_path):
    from test_results import not_run_row, write_csv
    a = "rand_n10_m20_p0.1_s1"
    q1a = [_q1_row("q1a-00001", "Q1-A", "brute_force", a, 10, 20, p="0.1"),
           _q1_row("q1a-00002", "Q1-A", "branch_and_bound_v2", a, 10, 20, p="0.1", time="31.5"),  # overrun
           _failed_row("q1a-00003", "Q1-A", "dp_memoized", a, 10, 20, "killed", 90.0, p="0.1"),
           _failed_row("q1a-00004", "Q1-A", "branch_and_bound", a, 10, 20, "crash", 0.2, p="0.1"),
           not_run_row(run_id="q1a-00005", instance="rand_n15_m30_p0.1_s1", n="15", m="30")]
    b = "rand_n10_m40_p0.2_s1"                                                            # m/n = 4: in H1a
    q1b = [_q1_row("q1b-00001", "Q1-B", "dp_bottom_up", b, 10, 40, time="0.01"),
           _q1_row("q1b-00002", "Q1-B", "branch_and_bound", b, 10, 40, time="0.02"),
           _failed_row("q1b-00003", "Q1-B", "branch_and_bound_v2", b, 10, 40, "killed", 90.0),
           not_run_row(run_id="q1b-00004", experiment="Q1-B", instance=b, n="10", m="40", p="0.2")]
    write_csv(tmp_path / "q1a.csv", q1a)
    write_csv(tmp_path / "q1b.csv", q1b)
    write_csv(tmp_path / "q1c.csv", [])
    result = q1.analyze(tmp_path)

    rates = {(r["method"], r["n"]): r for r in result["success_rates"]}
    assert (rates["brute_force", 10]["successes"], rates["brute_force", 10]["runs"]) == (1, 1)
    for method in ("branch_and_bound_v2", "dp_memoized", "branch_and_bound"):   # overrun, killed, crash
        assert (rates[method, 10]["successes"], rates[method, 10]["runs"]) == (0, 1), method
    assert rates["branch_and_bound_v2", 10]["overruns"] == 1
    not_run = rates["brute_force", 15]                     # neither a success nor a failure
    assert (not_run["runs"], not_run["not_run"], not_run["rate"]) == (0, 1, None)

    h1a = result["h1a"]["against"]                         # killed and not run count with 30 s
    assert (h1a["branch_and_bound_v2"]["wins"], h1a["brute_force"]["wins"]) == (1, 1)
    assert h1a["branch_and_bound"]["wins"] == 1
    assert h1a["branch_and_bound_v2"]["median_ratio"] == pytest.approx(0.01 / 30)


def test_a_proved_optimum_must_match_the_reference(tmp_path):
    from test_results import write_csv
    write_csv(tmp_path / "q1a.csv", [])
    write_csv(tmp_path / "q1b.csv", [])
    write_csv(tmp_path / "q1c.csv", [_q1_row("q1c-00001", "Q1-C", "branch_and_bound_v2", "scpe1", 50, 500,
                                             family="e", p="", size="5", lower_bound="5")])
    refs = tmp_path / "reference.csv"
    refs.write_text("instance,type,value,source\nscpe1,optimal,5,test\nscpe1,lp_bound,4,test\n", encoding="utf-8")
    assert q1.analyze(tmp_path, refs)["reference_check"] == {"agree": 1, "instances_without_reference": 0}
    refs.write_text("instance,type,value,source\nscpe1,optimal,6,test\nscpe1,lp_bound,4,test\n", encoding="utf-8")
    with pytest.raises(ValueError, match="proved optimum 5"):
        q1.analyze(tmp_path, refs)


def test_the_budget_is_read_from_the_runs():
    runs = [run("brute_force", "a", 10, 20, 0.5, experiment="Q1-A"),
            run("branch_and_bound_v2", "a", 10, 20, 0.2, experiment="Q1-A")]
    assert q1.budget_of(runs, "Q1-A") == 30.0 and q1.budget_of(runs, "Q1-B") is None
    runs.append(run("dp_memoized", "a", 10, 20, 0.1, experiment="Q1-A", time_limit=60.0))
    assert q1.budget_of(runs, "Q1-A") == 60.0          # several budgets (trial): the largest, for the figures


def test_a_failed_median_is_judged_against_the_budget_of_its_own_runs():
    # Times that double every 5 elements up to n = 30, then all five runs fail at n = 60. The
    # exponential model predicts about 1 s at n = 60, and the failed median is only known to be
    # above the budget of these runs: with 2 s the model underestimates, with 0.5 s it may not.
    def runs_with(budget_at_60):
        runs = []
        for n, t in ((10, 0.001), (15, 0.002), (20, 0.004), (25, 0.008), (30, 0.016), (60, 3.0)):
            for k in range(5):
                limit = budget_at_60 if n == 60 else 2.0
                runs.append(run("branch_and_bound_v2", f"i{n}_{k}", n, 2 * n, t, experiment="Q1-A",
                                time_limit=limit, status="optimal" if n < 60 else "feasible"))
        return runs
    (challenge,) = q1.scaling(runs_with(2.0), "branch_and_bound_v2", 0.2)["challenge"]
    assert challenge["observed"] is None and challenge["observed_low"] == math.inf
    assert challenge["exponential"]["predicted"] == pytest.approx(1.024)
    assert challenge["exponential"]["verdict"] == "underestimates"
    (challenge,) = q1.scaling(runs_with(0.5), "branch_and_bound_v2", 0.2)["challenge"]
    assert challenge["exponential"]["verdict"] == "weakly consistent"
