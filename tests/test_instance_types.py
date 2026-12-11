"""Tests of analysis/instance_types.py (Q3)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_results import REF_COLUMNS, base_run, not_run_row, ref, write_csv  # noqa: E402

from analysis import instance_types as q3  # noqa: E402
from setcover import results  # noqa: E402
from setcover.results import ContractError, Reference  # noqa: E402

COUNTER = iter(range(1, 100_000))


def exact(experiment="Q1-A", method="branch_and_bound_v2", n=10, ratio=2, p=0.2, k=1, success=True, **changes):
    """One parsed exact run of Q1 on the instance rand_n{n}_m{m}_p{p}_s{k}."""
    m = ratio * n
    row = base_run(run_id=f"{experiment.lower().replace('-', '')}-{next(COUNTER):05d}", experiment=experiment,
                   method=method, instance=f"rand_n{n}_m{m}_p{p}_s{k}", family="generated", n=str(n), m=str(m),
                   p=str(p), shuffle="0", seed="1000", time_limit="30", size="5",
                   status="optimal" if success else "feasible", timed_out="0" if success else "1",
                   best_time="", lower_bound="5" if success else "3", time="1.0" if success else "30.0")
    row.update({key: str(value) for key, value in changes.items()})
    return results.parse_run(row)


def skipped(experiment="Q1-A", method="brute_force", n=60, ratio=2, p=0.1, k=1):
    m = ratio * n
    return results.parse_run(not_run_row(run_id=f"{experiment.lower().replace('-', '')}-{next(COUNTER):05d}",
                                         experiment=experiment, method=method, instance=f"rand_n{n}_m{m}_p{p}_s{k}",
                                         n=str(n), m=str(m), p=str(p)))


def heuristic_run(**changes):
    """A heuristic run, as a plain dict with the keys the functions read."""
    run = {"run_id": "q3c-00001", "experiment": "Q3-C", "method": "rwls", "instance": "instance_1",
           "family": "generated", "n": 500, "m": 1000, "p": 0.02, "shuffle": 0, "run_status": "ok",
           "status": "feasible", "time": 10.0, "time_limit": 10.0, "size": 25, "valid": True}
    run.update(changes)
    return run


# Q3-A

def test_q1a_and_q1b_are_never_pooled():
    """The same n, m/n and p exist in both experiments: they stay two rows."""
    rows = q3.success_rates([exact("Q1-A"), exact("Q1-B", success=False)])
    assert [(r["experiment"], r["successes"], r["runs"]) for r in rows] == [("Q1-A", 1, 1), ("Q1-B", 0, 1)]


def test_success_rate_has_a_wilson_interval():
    rows = q3.success_rates([exact(k=1), exact(k=2), exact(k=3, success=False)])
    assert rows[0]["success_rate"] == pytest.approx(2 / 3)
    low, high = results_wilson(2, 3)
    assert (rows[0]["low"], rows[0]["high"]) == pytest.approx((low, high))


def results_wilson(successes, total):
    from setcover import stats
    return stats.wilson_interval(successes, total)


def test_not_run_is_neither_a_success_nor_a_failure():
    rows = q3.success_rates([exact(method="brute_force", n=60, p=0.1), skipped(n=60, p=0.1, k=2)])
    assert (rows[0]["runs"], rows[0]["not_run"], rows[0]["successes"]) == (1, 1, 1)


def test_an_overrun_is_a_failure():
    rows = q3.success_rates([exact(time="31.5")])
    assert rows[0]["successes"] == 0 and rows[0]["runs"] == 1


def test_a_run_of_q1_on_a_shuffle_is_refused():
    with pytest.raises(ContractError, match="shuffle"):
        q3.success_rates([exact(shuffle="1", seed="1001")])


def test_ratio_effect_reads_q1b_only():
    """The failures of Q1-A at large n must not lower the rate of m/n = 2."""
    runs = [exact("Q1-A", n=100, p=0.1, k=k, success=False) for k in range(5)]
    runs += [exact("Q1-A", n=10, p=0.1, k=k, success=False) for k in range(5, 8)]
    runs += [exact("Q1-B", n=n, ratio=ratio, k=n) for n in (10, 20) for ratio in (2, 4, 8)]
    rows = q3.ratio_effect(runs)
    assert [(r["ratio"], r["successes"], r["runs"]) for r in rows] == [(2, 2, 2), (4, 2, 2), (8, 2, 2)]
    # The pooled reading of the first version gave 2/10 at m/n = 2 and 2/2 at 4 and 8.
    pooled = [r for r in runs if r["m"] == 2 * r["n"]]
    assert sum(results.is_success(r) for r in pooled) / len(pooled) == pytest.approx(2 / 10)


def test_ratio_effect_keeps_the_same_sizes_at_every_ratio():
    runs = [exact("Q1-B", n=10, ratio=ratio) for ratio in (2, 4)] + [exact("Q1-B", n=12, ratio=2, success=False)]
    rows = q3.ratio_effect(runs)
    assert all(r["sizes"] == "10" and r["runs"] == 1 and r["successes"] == 1 for r in rows)


def test_median_time_only_when_more_than_half_succeed():
    runs = [exact("Q1-B", n=10, ratio=2, k=1, time="2.0"), exact("Q1-B", n=10, ratio=2, k=2, success=False),
            exact("Q1-B", n=10, ratio=4, k=3, time="1.0"), exact("Q1-B", n=10, ratio=4, k=4, time="3.0"),
            exact("Q1-B", n=10, ratio=4, k=5, success=False)]
    rows = {r["ratio"]: r for r in q3.ratio_effect(runs)}
    assert rows[2]["median_time_s"] is None
    assert rows[4]["median_time_s"] == 3.0 and rows[4]["q3_time_s"] == float("inf")
    even = {r["ratio"]: r for r in q3.ratio_effect([exact("Q1-B", ratio=2, k=k, time=str(t)) for k, t in enumerate((1, 2, 3, 4))])}
    assert even[2]["median_time_s"] == 2.5   # the usual median, as in the Q1 analysis


def test_the_time_of_a_ratio_is_read_at_one_size():
    """Pooled over n = 10 and n = 20, the time would mostly show the spread of n."""
    runs = [exact("Q1-B", n=n, ratio=ratio, k=k, time=str(t))
            for ratio in (2, 4) for n, t in ((10, 0.001), (20, 1.0 * ratio)) for k in (1, 2, 3)]
    rows = {r["ratio"]: r for r in q3.ratio_effect(runs)}
    assert (rows[2]["time_n"], rows[2]["time_runs"], rows[2]["median_time_s"]) == (20, 3, 2.0)
    assert rows[4]["median_time_s"] == 4.0 and rows[4]["runs"] == 6


def test_proved_optima_come_from_the_runs_and_the_references():
    runs = [exact(k=1, size="5", lower_bound="5"), exact(k=2, success=False)]
    refs = {"rand_n10_m20_p0.2_s2": Reference(6, "optimal", 5), "rand_n10_m20_p0.2_s3": Reference(7, "best_known", 6)}
    assert q3.proved_optima(runs, refs) == {"rand_n10_m20_p0.2_s1": 5, "rand_n10_m20_p0.2_s2": 6}


def test_disagreeing_optima_stop_the_analysis():
    with pytest.raises(ContractError, match="different optima"):
        q3.proved_optima([exact(k=1, size="5", lower_bound="5"),
                          exact(k=1, method="brute_force", size="6", lower_bound="6")], {})
    with pytest.raises(ContractError, match="reference file"):
        q3.proved_optima([exact(k=1)], {"rand_n10_m20_p0.2_s1": Reference(6, "optimal", 5)})
    with pytest.raises(ContractError, match="cover of 4 exists"):
        q3.proved_optima([exact(k=1)], {"rand_n10_m20_p0.2_s1": Reference(4, "best_known", 3)})


def test_runs_without_a_proved_optimum_are_listed():
    runs = [exact(k=1), exact(k=2, success=False), exact(method="brute_force", k=2, success=False)]
    rows, missing = q3.optimum_effect(runs, q3.proved_optima(runs, {}))
    assert [(r["method"], r["optimum"], r["successes"], r["runs"]) for r in rows] == [("branch_and_bound_v2", 5, 1, 1)]
    assert {(m["method"], m["runs_without_optimum"]) for m in missing} == {("branch_and_bound_v2", 1), ("brute_force", 1)}


def test_optimum_effect_keeps_p_and_the_experiment_apart():
    runs = [exact("Q1-A", p=0.1, k=1), exact("Q1-A", p=0.3, k=2), exact("Q1-B", ratio=4, k=3)]
    rows, _ = q3.optimum_effect(runs, q3.proved_optima(runs, {}))
    assert {(r["experiment"], r["setting"]) for r in rows} == {("Q1-A", 0.1), ("Q1-A", 0.3), ("Q1-B", 4)}


# Q3-C

def test_q3c_central_configuration():
    assert set(q3.q3c_factors(heuristic_run())) == {("n", 500), ("ratio", 2), ("p", 0.02)}


def test_q3c_size_configuration():
    assert q3.q3c_factors(heuristic_run(n=200, m=400, p=0.05)) == [("n", 200)]


def test_q3c_missing_reference():
    assert q3.analyse_q3c([heuristic_run()], {}, allow_missing=True) == []
    with pytest.raises(ContractError, match="without a reference value"):
        q3.analyse_q3c([heuristic_run()], {})


def test_q3c_run_on_a_shuffle_is_refused():
    with pytest.raises(ContractError, match="shuffle"):
        q3.analyse_q3c([heuristic_run(shuffle=1)], {"instance_1": Reference(20, "best_known", 10)})


def test_q3c_overrun():
    assert q3.analyse_q3c([heuristic_run(time=12.0)], {"instance_1": Reference(20, "best_known", 10)}) == []


def test_q3c_quartiles():
    runs = [heuristic_run(instance=f"instance_{i}", size=size) for i, size in enumerate([20, 22, 24, 26, 28])]
    refs = {f"instance_{i}": Reference(20, "best_known", 10) for i in range(5)}
    row = next(r for r in q3.analyse_q3c(runs, refs) if r["factor"] == "n" and r["measure"] == "gap")
    assert row["total"] == 5
    assert (row["median"], row["q1"], row["q3"]) == pytest.approx((0.2, 0.1, 0.3))


# Q3-B

ORIGIN = {"instance_1": "Q1-A"}


def test_q3b_greedy_gap():
    rows = q3.analyse_q3b([heuristic_run(method="greedy", size=25)], {"instance_1": 20}, {}, ORIGIN)
    assert rows[0]["gap"] == pytest.approx(0.25) and rows[0]["time_to_optimum"] is None
    assert rows[0]["experiment"] == "Q1-A"


def test_q3b_time_to_optimum():
    runs = [heuristic_run(run_id="run_1", size=20, time=5.0, time_limit=5.0)]
    solutions = {"run_1": {"trajectory": [(0.1, 25), (0.3, 22), (0.8, 20)]}}
    rows = q3.analyse_q3b(runs, {"instance_1": 20}, solutions, ORIGIN)
    assert rows[0]["gap"] == 0.0 and rows[0]["time_to_optimum"] == 0.8


def test_q3b_optimum_not_reached():
    rows = q3.analyse_q3b([heuristic_run(run_id="run_1", size=25)], {"instance_1": 20}, {}, ORIGIN)
    assert rows[0]["time_to_optimum"] is None and rows[0]["gap"] == pytest.approx(0.25)


def test_q3b_instance_without_a_proved_optimum_is_left_out():
    assert q3.analyse_q3b([heuristic_run()], {}, {}, ORIGIN) == []


def test_q3b_invalid_cover():
    rows = q3.analyse_q3b([heuristic_run(run_id="run_1", size=20, valid=False)], {"instance_1": 20}, {}, ORIGIN)
    assert rows[0]["gap"] is None and rows[0]["time_to_optimum"] is None


def test_q3b_outputs(tmp_path):
    from analysis import plotting
    plotting.use_style()
    runs = [heuristic_run(method="greedy", size=25),
            heuristic_run(method="rwls", run_id="rwls_1", size=20, time=5.0, time_limit=5.0),
            heuristic_run(method="simulated_annealing", run_id="sa_1", size=22, time=5.0, time_limit=5.0)]
    rows = q3.analyse_q3b(runs, {"instance_1": 20}, {"rwls_1": {"trajectory": [(0.1, 25), (0.5, 20)]}}, ORIGIN)
    q3.write_q3b_summary(rows, tmp_path / "q3b-summary.csv")
    q3.plot_q3b_profile(rows, tmp_path)
    q3.plot_q3b_comparison(rows, tmp_path)
    q3.plot_q3b_gaps(rows, tmp_path)
    for name in ("q3b-summary.csv", "q3b-profile.pdf", "q3b-comparison.pdf", "q3b-gap-n.pdf", "q3b-gap-optimum.pdf"):
        assert (tmp_path / name).stat().st_size > 0
    assert not (tmp_path / "q3b-gap-ratio.pdf").exists()   # no instance of Q1-B


# Whole script

def test_the_script_writes_every_q3a_output(tmp_path):
    rows = []
    for experiment, ratios, p in (("Q1-A", (2,), 0.1), ("Q1-B", (2, 4, 8), 0.2)):
        for ratio in ratios:
            for k, n in enumerate((10, 20)):
                m = ratio * n
                rows.append(base_run(run_id=f"{experiment.lower().replace('-', '')}-{len(rows) + 1:05d}",
                                     experiment=experiment, method="branch_and_bound_v2",
                                     instance=f"rand_n{n}_m{m}_p{p}_s{k}", family="generated", n=str(n), m=str(m),
                                     p=str(p), shuffle="0", seed="1000", time_limit="30", size="4",
                                     status="optimal", timed_out="0", lower_bound="4", best_time="", time="0.5"))
    write_csv(tmp_path / "q1a.csv", [r for r in rows if r["experiment"] == "Q1-A"])
    write_csv(tmp_path / "q1b.csv", [r for r in rows if r["experiment"] == "Q1-B"])
    write_csv(tmp_path / "reference.csv", [ref("scpe1", "optimal", 5), ref("scpe1", "lp_bound", 4)], REF_COLUMNS)
    q3.main(["--batch", str(tmp_path), "--references", str(tmp_path / "reference.csv")])
    out = tmp_path / "figures" / "instance-types"
    for name in ("q3a-success.csv", "q3a-ratio.csv", "q3a-optimum.csv", "q3a-ratio.pdf", "q3a-optimum.pdf",
                 "summary.txt"):
        assert (out / name).stat().st_size > 0, name
    assert "campaign data not available yet" in (out / "summary.txt").read_text()
