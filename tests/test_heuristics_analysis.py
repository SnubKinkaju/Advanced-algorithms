"""Tests of analysis/heuristics.py on small batches written in the format of the data contract.

Every expected value is computed by hand from the rules of the contract and of the protocol.
"""

import json

import pytest

from analysis.heuristics import METHODS, analyze, export
from setcover import stats
from test_results import base_run, write_csv, write_jsonl

RECORDED = ("rwls", "simulated_annealing")     # the methods of Q2 that record a trajectory
RESULT_CELLS = ("size", "status", "timed_out", "stop_reason", "lower_bound", "nodes", "best_time",
                "lp_time", "valid")


def run(method, instance, family, size, shuffle=1, trajectory=None, **cells):
    """A valid row of Q2, as the campaign script writes it. size None: the run returns no cover.

    RWLS and simulated annealing run until their budget of 10 s and find their cover at 0.5 s;
    the greedy methods end after 0.01 s and record no best_time.
    """
    recorded = method in RECORDED
    row = base_run(method=method, instance=instance, family=family, n="1000", m="5000",
                   shuffle=str(shuffle), seed=str(1000 + shuffle),
                   size="" if size is None else str(size), status="none" if size is None else "feasible",
                   timed_out="1" if recorded else "0", time="10.0" if recorded else "0.01",
                   best_time="0.5" if recorded and size is not None else "")
    row.update({name: str(value) for name, value in cells.items()})
    if trajectory is not None:
        row["trajectory"] = trajectory
    return row


def stopped(method, instance, family, run_status, shuffle=1, time="12.5"):
    """A row of a run that was killed, crashed or not run: no result, no solution line."""
    row = run(method, instance, family, None, shuffle)
    for name in RESULT_CELLS:
        row[name] = ""
    row["run_status"] = run_status
    if run_status == "not_run":
        for name in ("time", "setup_time", "base_memory_mb", "peak_memory_mb"):
            row[name] = ""
    else:
        row.update(time=time, error="stopped by the campaign script")
        if run_status == "killed":
            row["peak_memory_mb"] = ""
    return row


def write_batch(tmp_path, runs, references):
    """Write q2.csv, q2-solutions.jsonl and the reference file; return the path of the latter.

    references: (instance, type, value, LP bound). The trajectory of a run of RWLS or of
    simulated annealing is the single point (best_time, size), unless the run gives one.
    """
    rows, lines = [], []
    for number, row in enumerate(runs, start=1):
        row = dict(row, run_id=f"q2-{number:05d}")
        trajectory = row.pop("trajectory", None)
        rows.append(row)
        if row["run_status"] != "ok":
            continue
        size = int(row["size"]) if row["size"] else None
        line = {"run_id": row["run_id"], "selected": list(range(size or 0))}
        if row["method"] in RECORDED:
            single = [[float(row["best_time"]), size]] if size is not None else []
            line["trajectory"] = trajectory if trajectory is not None else single
        lines.append(line)
    write_csv(tmp_path / "q2.csv", rows)
    write_jsonl(tmp_path / "q2-solutions.jsonl", lines)
    refs = tmp_path / "reference.csv"
    refs.write_text("instance,type,value,source\n" + "".join(
        f"{instance},{kind},{value},test\n{instance},lp_bound,{bound},test\n"
        for instance, kind, value, bound in references), encoding="utf-8")
    return refs


def row_of(result, instance, method):
    return next(r for r in result["rows"] if r["instance"] == instance and r["method"] == method)


def test_sizes_hits_and_gaps_of_one_instance(tmp_path):
    runs = [run("greedy", "scpclr10", "clr", size, shuffle=k) for k, size in enumerate([30, 32, 34], 1)]
    runs += [run("rwls", "scpclr10", "clr", size, shuffle=k, best_time=t)
             for k, (size, t) in enumerate([(25, 0.1), (25, 0.3), (26, 0.9)], 1)]
    result = analyze(tmp_path, write_batch(tmp_path, runs, [("scpclr10", "best_known", 25, 21)]))

    greedy = row_of(result, "scpclr10", "greedy")
    assert (greedy["runs"], greedy["covers"], greedy["best_size"], greedy["mean_size"]) == (3, 3, 30, 32)
    assert (greedy["median_size"], greedy["worst_size"]) == (32, 34)
    assert greedy["hits"] == 0 and greedy["mean_hit_time_s"] is None
    assert greedy["gap_pct"] == pytest.approx(100 * 7 / 25)
    assert greedy["lp_gap_pct"] == pytest.approx(100 * 11 / 21)

    rwls = row_of(result, "scpclr10", "rwls")
    assert rwls["hits"] == 2
    # RWLS runs until its budget: the time of a hit comes from its trajectory, not from time.
    assert rwls["mean_hit_time_s"] == pytest.approx(0.2)
    assert (rwls["reference"], rwls["reference_type"], rwls["lp_bound"]) == (25, "best_known", 21)


def test_time_of_a_greedy_hit_is_its_running_time(tmp_path):
    runs = [run("greedy", "scpe1", "e", 5, time=0.002), run("greedy", "scpe1", "e", 5, shuffle=2, time=0.004)]
    greedy = row_of(analyze(tmp_path, write_batch(tmp_path, runs, [("scpe1", "optimal", 5, 4)])), "scpe1", "greedy")
    assert greedy["hits"] == 2
    assert greedy["mean_hit_time_s"] == pytest.approx(0.003)
    assert greedy["reference_type"] == "optimal"
    assert (greedy["gap_pct"], greedy["lp_gap_pct"]) == (0, pytest.approx(25))


def test_time_to_reach_the_reference_comes_from_the_trajectory(tmp_path):
    # The cover goes through 7 at 0.1 s, 5 at 1.0 s and 4 at 3.0 s. The reference value is 5:
    # it is reached at 1.0 s, although the best cover is only found at 3.0 s.
    runs = [run("rwls", "scpe1", "e", 4, best_time=3.0, trajectory=[[0.1, 7], [1.0, 5], [3.0, 4]])]
    rwls = row_of(analyze(tmp_path, write_batch(tmp_path, runs, [("scpe1", "best_known", 5, 3)])), "scpe1", "rwls")
    assert rwls["hits"] == 1
    assert rwls["mean_hit_time_s"] == pytest.approx(1.0)
    assert rwls["below_reference"] == 1


def test_the_cover_of_an_overrun_is_not_used(tmp_path):
    # Budget 10 s. The first run gives 6 subsets in 5 s. The second gives 5, the reference value,
    # but in 12 s: it is an overrun, so it counts neither in the sizes nor as reaching the reference.
    runs = [run("rwls", "scpe1", "e", 6, shuffle=1, time=5.0),
            run("rwls", "scpe1", "e", 5, shuffle=2, time=12.0)]
    rwls = row_of(analyze(tmp_path, write_batch(tmp_path, runs, [("scpe1", "optimal", 5, 4)])), "scpe1", "rwls")
    assert (rwls["runs"], rwls["covers"], rwls["overruns"]) == (2, 1, 1)
    assert (rwls["best_size"], rwls["mean_size"], rwls["median_size"], rwls["worst_size"]) == (6, 6, 6, 6)
    assert rwls["gap_pct"] == pytest.approx(20)        # 10 % if the overrun cover were averaged in
    assert rwls["lp_gap_pct"] == pytest.approx(50)
    assert rwls["hits"] == 0 and rwls["mean_hit_time_s"] is None


def test_overrun_covers_are_left_out_of_every_output(tmp_path):
    # Greedy on scpcyc06, reference 60: 60 on the file order, 66 on shuffle 1, and 50 on shuffle 2
    # in 11.5 s, an overrun. RWLS: 60 found at 2 s, and 58 found at 9.5 s by a run of 11.5 s.
    runs = [run("greedy", "scpcyc06", "cyc", 60, shuffle=0),
            run("greedy", "scpcyc06", "cyc", 66, shuffle=1),
            run("greedy", "scpcyc06", "cyc", 50, shuffle=2, time=11.5),
            run("rwls", "scpcyc06", "cyc", 60, shuffle=1, best_time=2.0),
            run("rwls", "scpcyc06", "cyc", 58, shuffle=2, best_time=9.5, time=11.5)]
    result = analyze(tmp_path, write_batch(tmp_path, runs, [("scpcyc06", "best_known", 60, 48)]))

    greedy = row_of(result, "scpcyc06", "greedy")
    assert (greedy["runs"], greedy["covers"], greedy["best_size"], greedy["mean_size"]) == (2, 1, 66, 66)
    assert greedy["gap_pct"] == pytest.approx(10)
    # The cover of 50 is below the reference value, but it is not used: nothing to report.
    assert greedy["below_reference"] == 0 and result["runs"]["below_reference"] == []
    assert result["runs"]["without_usable_cover"] == 2 and result["runs"]["overruns"] == 2

    effect = result["order_effect"]["greedy"]["instances"][0]
    assert (effect["shuffled_mean"], effect["shuffled_min"], effect["shuffled_max"]) == (66, 66, 66)
    assert effect["change_pct"] == pytest.approx(10)

    position = result["best_time"]["rwls"]
    assert position["runs"] == 1 and position["ratios"] == [pytest.approx(0.2)]


def test_an_instance_where_every_run_overruns_has_no_value(tmp_path):
    runs = []
    for instance in ("scpcyc10", "scpcyc11"):
        runs += [run(method, instance, "cyc", 100) for method in METHODS]
    runs = [r | {"time": "11.5"} if (r["method"], r["instance"]) == ("rwls", "scpcyc11") else r for r in runs]
    references = [("scpcyc10", "best_known", 100, 90), ("scpcyc11", "best_known", 100, 90)]
    result = analyze(tmp_path, write_batch(tmp_path, runs, references))
    rwls = row_of(result, "scpcyc11", "rwls")
    assert (rwls["covers"], rwls["overruns"], rwls["mean_size"], rwls["gap_pct"]) == (0, 1, None, None)
    # The rule "No cover" applies: the instance leaves the tests and stays in the profiles.
    assert result["comparison"]["instances_left_out"] == ["scpcyc11"]
    assert result["profiles"]["ratios"]["rwls"] == [1.0] and result["profiles"]["instances"] == 2


def test_file_order_is_only_used_for_the_order_effect(tmp_path):
    runs = [run("greedy", "scpcyc06", "cyc", 60, shuffle=0),
            run("greedy", "scpcyc06", "cyc", 66, shuffle=1), run("greedy", "scpcyc06", "cyc", 68, shuffle=2)]
    result = analyze(tmp_path, write_batch(tmp_path, runs, [("scpcyc06", "best_known", 60, 48)]))
    greedy = row_of(result, "scpcyc06", "greedy")
    assert (greedy["runs"], greedy["mean_size"], greedy["hits"]) == (2, 67, 0)

    effect = result["order_effect"]["greedy"]
    assert effect["file_order_vs_shuffles"] == {"wins": 1, "ties": 0, "losses": 0}
    assert effect["instances"][0]["change_pct"] == pytest.approx(100 * 7 / 60)
    assert (effect["instances"][0]["shuffled_min"], effect["instances"][0]["shuffled_max"]) == (66, 68)


def test_runs_without_a_cover_are_counted_and_left_out_of_the_tests(tmp_path):
    runs = []
    for instance in ("scpcyc10", "scpcyc11"):
        runs += [run(method, instance, "cyc", 100) for method in METHODS]
    # On scpcyc11, RWLS never returns a cover: one status none, one killed after its budget, one not run.
    runs = [r for r in runs if (r["method"], r["instance"]) != ("rwls", "scpcyc11")]
    runs += [run("rwls", "scpcyc11", "cyc", None),
             stopped("rwls", "scpcyc11", "cyc", "killed", shuffle=2, time="12.5"),
             stopped("rwls", "scpcyc11", "cyc", "not_run", shuffle=3)]
    references = [("scpcyc10", "best_known", 100, 90), ("scpcyc11", "best_known", 100, 90)]
    result = analyze(tmp_path, write_batch(tmp_path, runs, references))

    rwls = row_of(result, "scpcyc11", "rwls")
    assert (rwls["runs"], rwls["covers"], rwls["killed"], rwls["not_run"], rwls["overruns"]) == (3, 0, 1, 1, 1)
    assert rwls["mean_size"] is None and rwls["gap_pct"] is None and rwls["lp_gap_pct"] is None
    assert result["runs"]["without_usable_cover"] == 3
    assert result["comparison"]["instances_left_out"] == ["scpcyc11"]
    # The profile keeps the failure: RWLS has a ratio on one of the two instances only.
    assert result["profiles"]["instances"] == 2
    assert result["profiles"]["ratios"]["rwls"] == [1.0]


def test_invalid_inputs_are_refused(tmp_path):
    good = [run("greedy", "scpe1", "e", 5)]
    reference = [("scpe1", "optimal", 5, 4)]

    def refused(runs, references=reference):
        return analyze(tmp_path, write_batch(tmp_path, runs, references))

    with pytest.raises(ValueError, match="invalid result"):
        refused([run("greedy", "scpe1", "e", 5, valid=0, error="2 element(s) not covered")])
    with pytest.raises(ValueError, match="unknown in the reference values"):
        refused(good, [("scpe2", "optimal", 5, 4)])
    with pytest.raises(ValueError, match="not a run of Q2"):
        refused([run("brute_force", "scpe1", "e", 5)])
    with pytest.raises(ValueError, match="not a run of Q2"):
        refused([run("greedy", "scpe1", "e", 5, experiment="Q5")])
    with pytest.raises(ValueError, match="different budgets"):
        refused(good + [run("greedy", "scpe1", "e", 5, shuffle=2, time_limit=60)])
    with pytest.raises(ValueError, match="seed is 1003"):
        refused([run("greedy", "scpe1", "e", 5, seed=1003)])


def test_incomplete_files_are_refused(tmp_path):
    runs = [run("rwls", "scpe1", "e", 5)]
    refs = write_batch(tmp_path, runs, [("scpe1", "optimal", 5, 4)])

    # A reference file without the LP bound, which the contract gives for every instance.
    refs.write_text("instance,type,value,source\nscpe1,optimal,5,test\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no lp_bound"):
        analyze(tmp_path, refs)

    refs = write_batch(tmp_path, runs, [("scpe1", "optimal", 5, 4)])
    write_jsonl(tmp_path / "q2-solutions.jsonl", [])
    with pytest.raises(ValueError, match="no solution line"):
        analyze(tmp_path, refs)
    write_jsonl(tmp_path / "q2-solutions.jsonl", [{"run_id": "q2-00001", "selected": [0, 1, 2, 3, 4]}])
    with pytest.raises(ValueError, match="must give a trajectory"):
        analyze(tmp_path, refs)
    (tmp_path / "q2-solutions.jsonl").unlink()
    with pytest.raises(OSError):
        analyze(tmp_path, refs)


def synthetic_runs():
    """4 CLR and 6 CYC instances with a reference of 100: greedy is far on CLR, close on CYC."""
    sizes = {"greedy": (130, 104), "greedy_random": (128, 110), "greedy_clean": (129, 103),
             "rwls": (101, 100), "simulated_annealing": (103, 101)}
    runs, references = [], []
    for family, count in (("clr", 4), ("cyc", 6)):
        for number in range(count):
            instance = f"scp{family}{number:02d}"
            references.append((instance, "best_known", 100, 90))
            for method, (on_clr, on_cyc) in sizes.items():
                base = on_clr if family == "clr" else on_cyc
                for shuffle in (1, 2):
                    # number shifts the sizes a little, so that the instances are not all equal.
                    runs.append(run(method, instance, family, base + number + shuffle - 1, shuffle=shuffle))
    return runs, references


def test_hypotheses_h2a_and_h2b(tmp_path):
    runs, references = synthetic_runs()
    result = analyze(tmp_path, write_batch(tmp_path, runs, references))

    h2a = result["h2a"]
    assert (h2a["n_clr"], h2a["n_cyc"]) == (4, 6)
    assert h2a["median_gap_pct_clr"] > h2a["median_gap_pct_cyc"]
    # Complete separation of 4 and 6 values: 1 of the C(10, 4) = 210 splits is as extreme
    # in the direction of the hypothesis, 2 in both directions.
    assert (h2a["u_statistic"], h2a["pairs"], h2a["u_share"]) == (24, 24, 1)
    assert h2a["p_value"] == pytest.approx(1 / 210)
    assert h2a["p_value_two_sided"] == pytest.approx(2 / 210)
    assert h2a["confirmed"]

    h2b = result["h2b"]
    assert (h2b["instances"], h2b["instances_above_reference"]) == (10, 10)
    assert (h2b["wins"], h2b["ties"], h2b["losses"]) == (10, 0, 0)
    assert h2b["confirmed"]
    # First CLR instance: greedy 130.5, RWLS 101.5, reference 100.
    assert h2b["share_removed"]["scpclr00"] == pytest.approx(29 / 30.5)
    assert "worst_rank" not in h2b and "worst_rank" not in result["comparison"]


def test_h2a_is_decided_by_the_one_sided_test(tmp_path):
    # Mean greedy gaps: 3.5, 7, 8, 9 on CLR and 1 to 6 on CYC (reference 200, two runs each).
    # Exactly 3 of the 24 pairs are inverted (3.5 is below 4, 5 and 6): 7 of the 210 splits have
    # at most 3 inversions, so p = 7/210 = 0.033 one-sided and 14/210 = 0.067 two-sided.
    gaps = {"clr": [3.5, 7, 8, 9], "cyc": [1, 2, 3, 4, 5, 6]}
    runs, references = [], []
    for family, values in gaps.items():
        for number, gap in enumerate(values):
            instance = f"scp{family}{number:02d}"
            references.append((instance, "best_known", 200, 150))
            runs += [run("greedy", instance, family, int(200 + 2 * gap), shuffle=k) for k in (1, 2)]
    h2a = analyze(tmp_path, write_batch(tmp_path, runs, references))["h2a"]
    assert h2a["median_gap_pct_clr"] == pytest.approx(7.5) and h2a["median_gap_pct_cyc"] == pytest.approx(3.5)
    assert (h2a["u_statistic"], h2a["u_share"]) == (21, pytest.approx(21 / 24))
    assert h2a["p_value"] == pytest.approx(7 / 210)
    assert h2a["p_value_two_sided"] == pytest.approx(14 / 210)
    assert h2a["confirmed"]


def h2b_of(tmp_path, pairs):
    """H2b on instances with a reference of 100, given the sizes (greedy, RWLS) of each instance."""
    runs, references = [], []
    for number, (greedy, rwls) in enumerate(pairs):
        instance = f"sts{number}"
        references.append((instance, "best_known", 100, 90))
        runs += [run("greedy", instance, "sts", greedy), run("rwls", instance, "sts", rwls)]
    return analyze(tmp_path, write_batch(tmp_path, runs, references))["h2b"]


def test_h2b_only_uses_the_instances_where_greedy_is_above_the_reference(tmp_path):
    # On 6 instances greedy is already at the reference and RWLS ties. On 6 others greedy is
    # above it: RWLS wins on 5 and ties on 1.
    pairs = [(100, 100)] * 6 + [(110, 105), (120, 110), (130, 115), (140, 120), (150, 125), (160, 160)]
    h2b = h2b_of(tmp_path, pairs)

    assert (h2b["instances"], h2b["instances_above_reference"]) == (12, 6)
    assert h2b["instances_at_reference"] == [f"sts{k}" for k in range(6)]
    # The count and the test are made on the 6 instances above the reference value.
    assert (h2b["wins"], h2b["ties"], h2b["losses"]) == (5, 1, 0)
    # 5 differences of the same sign, the tie is left out of the test: p = 1 / 2^5.
    assert h2b["p_value"] == pytest.approx(1 / 32)
    assert h2b["confirmed"]
    assert set(h2b["share_removed"]) == {f"sts{k}" for k in range(6, 12)}
    assert h2b["share_removed"]["sts11"] == 0          # the tie above the reference removes nothing


def test_h2b_test_leaves_out_the_instances_where_greedy_is_at_the_reference(tmp_path):
    # RWLS beats the reference value on an instance where greedy is at it. This instance is not
    # in the test: 4 differences of the same sign give p = 1/16, above 5 %. With it, p = 1/32.
    h2b = h2b_of(tmp_path, [(110, 105), (120, 110), (130, 115), (140, 120), (100, 99)])
    assert (h2b["instances_above_reference"], h2b["wins"]) == (4, 4)
    assert h2b["p_value"] == pytest.approx(1 / 16)
    assert not h2b["confirmed"]

    # RWLS is far above the reference value on an instance where greedy is at it. This loss is
    # not in the test either: 5 differences of the same sign give p = 1/32.
    h2b = h2b_of(tmp_path, [(110, 105), (120, 110), (130, 115), (140, 120), (150, 125), (100, 140)])
    assert (h2b["instances_above_reference"], h2b["wins"], h2b["losses"]) == (5, 5, 0)
    assert h2b["p_value"] == pytest.approx(1 / 32)
    assert h2b["confirmed"]


def test_a_tie_above_the_reference_counts_against_rwls(tmp_path):
    # Greedy is above the reference on 4 instances: RWLS wins on 2 and ties on 2, not more than half.
    h2b = h2b_of(tmp_path, [(110, 105), (120, 110), (130, 130), (140, 140)])
    assert (h2b["instances_above_reference"], h2b["wins"], h2b["ties"]) == (4, 2, 2)
    assert not h2b["confirmed"]


def test_h2b_is_skipped_when_greedy_is_never_above_the_reference(tmp_path):
    h2b = h2b_of(tmp_path, [(100, 100), (100, 99)])
    assert h2b["instances_above_reference"] == 0 and "skipped" in h2b


def test_failures_get_the_worst_rank_in_a_second_set_of_tests(tmp_path):
    runs, references = synthetic_runs()
    # RWLS returns no cover on the last CYC instance.
    runs = [run("rwls", "scpcyc05", "cyc", None, shuffle=int(r["shuffle"]))
            if (r["method"], r["instance"]) == ("rwls", "scpcyc05") else r for r in runs]
    result = analyze(tmp_path, write_batch(tmp_path, runs, references))
    comparison = result["comparison"]
    assert comparison["instances_left_out"] == ["scpcyc05"] and comparison["instances_used"] == 9
    assert comparison["against_control"]["greedy"]["losses"] == 9

    # With the worst rank, the instance comes back and RWLS loses it against every method.
    worst = comparison["worst_rank"]
    assert worst["instances_used"] == 10
    for method in set(METHODS) - {"rwls"}:
        assert (worst["against_control"][method]["wins"], worst["against_control"][method]["losses"]) == (1, 9)
    assert worst["friedman"]["average_ranks"]["rwls"] > comparison["friedman"]["average_ranks"]["rwls"]

    h2b = result["h2b"]
    assert h2b["instances"] == 9 and h2b["instances_left_out"] == ["scpcyc05"]
    assert (h2b["worst_rank"]["instances"], h2b["worst_rank"]["wins"], h2b["worst_rank"]["losses"]) == (10, 9, 1)


def test_comparison_uses_the_shared_statistical_tools(tmp_path):
    runs, references = synthetic_runs()
    result = analyze(tmp_path, write_batch(tmp_path, runs, references))
    comparison = result["comparison"]
    methods = comparison["methods"]
    assert methods == list(METHODS) and comparison["instances_used"] == 10

    gaps = [[row_of(result, i, m)["gap_pct"] for m in methods] for i, *_ in references]
    expected = stats.friedman(gaps)
    assert comparison["friedman"]["p_value"] == pytest.approx(expected.p_value)
    ranks = comparison["friedman"]["average_ranks"]
    assert min(ranks, key=ranks.get) == "rwls"
    # RWLS is the control: the four other methods are compared with it.
    assert set(comparison["against_control"]) == set(METHODS) - {"rwls"}
    assert comparison["against_control"]["greedy"]["losses"] == 10


def test_family_overview_and_best_time(tmp_path):
    runs, references = synthetic_runs()
    for r in runs:
        if r["method"] == "rwls":
            r["best_time"] = "9.5" if r["shuffle"] == "1" else "2.0"
    result = analyze(tmp_path, write_batch(tmp_path, runs, references))
    clr_greedy = next(f for f in result["families"] if f["family"] == "clr" and f["method"] == "greedy")
    assert (clr_greedy["instances"], clr_greedy["runs"], clr_greedy["hits"]) == (4, 8, 0)
    assert (clr_greedy["wins_vs_rwls"], clr_greedy["losses_vs_rwls"]) == (0, 4)

    position = result["best_time"]["rwls"]
    assert position["runs"] == 20
    assert position["share_late"] == pytest.approx(0.5)   # 9.5 s of 10 s is after 90% of the budget
    assert "greedy" not in result["best_time"]             # greedy records no best_time


def test_export_writes_the_tables_and_the_figures(tmp_path):
    pytest.importorskip("matplotlib")
    runs, references = synthetic_runs()
    runs += [run("greedy", "scpclr00", "clr", 125, shuffle=0)]
    output = export(tmp_path, write_batch(tmp_path, runs, references))

    # A batch that is not results/raw keeps its outputs next to it.
    assert output == tmp_path / "figures" / "heuristics"
    for name in ("summary.csv", "q2-tables.tex", "q2-families.tex", "summary.txt", "statistics.json", "gap-boxplots.pdf",
                 "performance-profile.pdf", "order-effect.pdf", "best-time.pdf", "reach-reference.pdf"):
        assert (output / name).stat().st_size > 0, name
    statistics = json.loads((output / "statistics.json").read_text())
    assert statistics["h2a"]["confirmed"] is True
    tables = (output / "q2-tables.tex").read_text()
    assert tables.count(r"\begin{table}") == 2          # CLR and CYC
    assert (output / "q2-families.tex").read_text().count(r"\begin{table}") == 1
    assert "H2a" in (output / "summary.txt").read_text()


# Pratt's rule for the zero differences

def disagreeing_runs():
    """26 instances with a reference of 1000. RWLS finds 1050 everywhere and greedy 1200. Simulated
    annealing ties RWLS on 13 instances, beats it by much on 2 (45 and 83 subsets) and loses by
    little on 11 (3 to 57 subsets): the pattern of Q2 in the campaign."""
    deltas = [0] * 13 + [-45, -83] + [3, 4, 5, 6, 8, 12, 22, 26, 42, 53, 57]
    runs, references = [], []
    for number, delta in enumerate(deltas):
        instance = f"sts{number}"
        references.append((instance, "best_known", 1000, 900))
        runs += [run("greedy", instance, "sts", 1200), run("rwls", instance, "sts", 1050),
                 run("simulated_annealing", instance, "sts", 1050 + delta)]
    return runs, references


def test_pratts_rule_is_given_and_a_disagreement_is_stated(tmp_path):
    runs, references = disagreeing_runs()
    result = analyze(tmp_path, write_batch(tmp_path, runs, references))
    row = result["comparison"]["against_control"]["simulated_annealing"]
    gaps = {m: [row_of(result, f"sts{k}", m)["gap_pct"] for k in range(26)] for m in ("rwls", "simulated_annealing")}
    expected = stats.wilcoxon(gaps["simulated_annealing"], gaps["rwls"])
    assert row["p_value"] == pytest.approx(expected.p_value)
    assert row["p_value_pratt"] == pytest.approx(expected.p_value_pratt)
    # Wilcoxon's rule ranks the 2 large wins 10th and 13th of 13; Pratt's rule puts the 13 zeros
    # below them, which gives more weight to the count, 11 losses against 2 wins.
    assert row["p_holm"] > 0.05 and row["p_holm_pratt"] < 0.05
    assert not row["differs"] and row["differs_pratt"] and row["rules_disagree"]
    assert not result["comparison"]["against_control"]["greedy"]["rules_disagree"]

    export(tmp_path, write_batch(tmp_path, runs, references))
    text = (tmp_path / "figures" / "heuristics" / "summary.txt").read_text()
    line = next(x for x in text.splitlines() if x.startswith("simulated_annealing against rwls"))
    assert "with Pratt's rule" in line and "The two rules for zero differences disagree" in line


def test_h2b_gives_pratts_p_value(tmp_path):
    # Greedy is above the reference on 6 instances: RWLS wins on 4, ties on 1, loses on 1.
    pairs = [(110, 108), (120, 115), (130, 120), (140, 125), (150, 150), (160, 190)]
    h2b = h2b_of(tmp_path, pairs)
    rwls = [100 * (r - 100) / 100 for _, r in pairs]
    greedy = [100 * (g - 100) / 100 for g, _ in pairs]
    expected = stats.wilcoxon(rwls, greedy, alternative="less")
    assert h2b["p_value"] == pytest.approx(expected.p_value)
    assert h2b["p_value_pratt"] == pytest.approx(expected.p_value_pratt)
    assert h2b["confirmed_pratt"] == bool(4 > 3 and expected.p_value_pratt < 0.05)
    assert h2b["rules_disagree"] == (h2b["confirmed"] != h2b["confirmed_pratt"])


# Time to reach the reference value

def test_reach_curves_keep_the_runs_that_never_reach_the_reference(tmp_path):
    runs = [run("rwls", "scpe1", "e", 5, shuffle=1, trajectory=[[0.2, 7], [1.0, 5]], best_time=1.0),
            run("rwls", "scpe1", "e", 6, shuffle=2),                      # never reaches 5
            run("rwls", "scpe1", "e", 5, shuffle=3, time=12.0),           # an overrun: not a hit
            run("rwls", "scpe1", "e", 5, shuffle=0, best_time=0.1),       # file order: not compared
            run("greedy", "scpe1", "e", 5, shuffle=1, time=0.003),
            run("rwls", "scpcyc11", "cyc", 3968, shuffle=1, time_limit=60, time=60.0,
                trajectory=[[10.0, 4100], [40.0, 3968]], best_time=40.0)]
    refs = write_batch(tmp_path, runs, [("scpe1", "optimal", 5, 4), ("scpcyc11", "best_known", 3968, 3800)])
    reach = analyze(tmp_path, refs)["reach"]
    assert set(reach) == {10.0, 60.0}
    assert reach[10.0]["instances"] == 1 and reach[60.0]["instances"] == 1
    assert reach[10.0]["methods"]["rwls"] == {"runs": 3, "times": [1.0]}
    assert reach[10.0]["methods"]["greedy"] == {"runs": 1, "times": [0.003]}
    assert reach[60.0]["methods"]["rwls"] == {"runs": 1, "times": [40.0]}


def test_overruns_are_counted_by_method(tmp_path):
    runs = [run("rwls", "scpe1", "e", 6, shuffle=1, time=5.0), run("rwls", "scpe1", "e", 5, shuffle=2, time=12.0),
            run("greedy", "scpe1", "e", 6, shuffle=1)]
    result = analyze(tmp_path, write_batch(tmp_path, runs, [("scpe1", "optimal", 5, 4)]))
    assert result["overruns_by_method"] == {"greedy": 0, "rwls": 1}
