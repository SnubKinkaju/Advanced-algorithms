import csv
import json

import pytest

from analysis.heuristics import METHODS, analyze, export
from setcover import stats

HEADER = ["run_id", "experiment", "method", "instance", "family", "shuffle", "time_limit", "size",
          "status", "run_status", "best_time", "time", "valid"]


def run(method, instance, family, size, **fields):
    return dict(method=method, instance=instance, family=family, size=size, **fields)


def write_batch(tmp_path, runs, references):
    """Write q2.csv and reference.csv; a run is a valid feasible run on shuffle 1 unless stated."""
    with (tmp_path / "q2.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=HEADER)
        writer.writeheader()
        for k, fields in enumerate(runs):
            writer.writerow(dict(run_id=f"r{k}", experiment="Q2", shuffle=1, time_limit=10, status="feasible",
                                 run_status="ok", best_time="", time=0.5, valid=1) | fields)
    refs = tmp_path / "reference.csv"
    refs.write_text("instance,type,value,source\n"
                    + "".join(f"{i},{t},{v},test\n" for i, t, v in references), encoding="utf-8")
    return refs


def row_of(result, instance, method):
    return next(r for r in result["rows"] if r["instance"] == instance and r["method"] == method)


def test_sizes_hits_and_gaps_of_one_instance(tmp_path):
    runs = [run("greedy", "scpclr10", "clr", size, shuffle=k) for k, size in enumerate([30, 32, 34], 1)]
    runs += [run("rwls", "scpclr10", "clr", size, shuffle=k, best_time=t, time=10.0)
             for k, (size, t) in enumerate([(25, 0.1), (25, 0.3), (26, 0.9)], 1)]
    refs = write_batch(tmp_path, runs, [("scpclr10", "best_known", 25), ("scpclr10", "lp_bound", 21)])
    result = analyze(tmp_path, refs)

    greedy = row_of(result, "scpclr10", "greedy")
    assert (greedy["runs"], greedy["covers"], greedy["best_size"], greedy["mean_size"]) == (3, 3, 30, 32)
    assert greedy["hits"] == 0 and greedy["mean_hit_time_s"] is None
    assert greedy["gap_pct"] == pytest.approx(100 * 7 / 25)
    assert greedy["lp_gap_pct"] == pytest.approx(100 * 11 / 21)

    rwls = row_of(result, "scpclr10", "rwls")
    assert rwls["hits"] == 2
    # RWLS runs until its budget: the time of a hit is best_time, not time.
    assert rwls["mean_hit_time_s"] == pytest.approx(0.2)
    assert rwls["reference_type"] == "best_known"


def test_time_of_a_hit_is_the_run_time_when_best_time_is_not_recorded(tmp_path):
    runs = [run("greedy", "scpe1", "e", 5, time=0.002), run("greedy", "scpe1", "e", 5, shuffle=2, time=0.004)]
    refs = write_batch(tmp_path, runs, [("scpe1", "optimal", 5)])
    greedy = row_of(analyze(tmp_path, refs), "scpe1", "greedy")
    assert greedy["hits"] == 2
    assert greedy["mean_hit_time_s"] == pytest.approx(0.003)
    assert greedy["lp_gap_pct"] is None   # no LP bound given for this instance


def test_file_order_is_only_used_for_the_order_effect(tmp_path):
    runs = [run("greedy", "scpcyc06", "cyc", 60, shuffle=0),
            run("greedy", "scpcyc06", "cyc", 66, shuffle=1), run("greedy", "scpcyc06", "cyc", 68, shuffle=2)]
    refs = write_batch(tmp_path, runs, [("scpcyc06", "best_known", 60)])
    result = analyze(tmp_path, refs)
    greedy = row_of(result, "scpcyc06", "greedy")
    assert (greedy["runs"], greedy["mean_size"], greedy["hits"]) == (2, 67, 0)

    effect = result["order_effect"]["greedy"]
    assert effect["file_order_vs_shuffles"] == {"wins": 1, "ties": 0, "losses": 0}
    assert effect["instances"][0]["change_pct"] == pytest.approx(100 * 7 / 60)
    assert (effect["instances"][0]["shuffled_min"], effect["instances"][0]["shuffled_max"]) == (66, 68)


def test_runs_without_a_cover_are_counted_and_left_out_of_the_tests(tmp_path):
    runs = []
    for instance in ("scpcyc10", "scpcyc11"):
        for method in METHODS:
            runs.append(run(method, instance, "cyc", 100))
    # On scpcyc11, RWLS never returns a cover: one status none, one killed after its budget, one not run.
    runs = [r for r in runs if not (r["instance"] == "scpcyc11" and r["method"] == "rwls")]
    runs += [run("rwls", "scpcyc11", "cyc", "", status="none"),
             run("rwls", "scpcyc11", "cyc", "", shuffle=2, run_status="killed", status="", valid="", time=12.5),
             run("rwls", "scpcyc11", "cyc", "", shuffle=3, run_status="not_run", status="", valid="", time="")]
    refs = write_batch(tmp_path, runs, [("scpcyc10", "best_known", 100), ("scpcyc11", "best_known", 100)])
    result = analyze(tmp_path, refs)

    rwls = row_of(result, "scpcyc11", "rwls")
    assert (rwls["runs"], rwls["covers"], rwls["killed"], rwls["not_run"], rwls["overruns"]) == (3, 0, 1, 1, 1)
    assert rwls["mean_size"] is None and rwls["gap_pct"] is None
    assert result["runs"]["without_cover"] == 3
    assert result["comparison"]["instances_left_out"] == ["scpcyc11"]
    # The profile keeps the failure: RWLS has a ratio on one of the two instances only.
    assert result["profiles"]["instances"] == 2
    assert result["profiles"]["ratios"]["rwls"] == [1.0]


def test_invalid_inputs_are_refused(tmp_path):
    good = [run("greedy", "scpe1", "e", 5)]
    with pytest.raises(ValueError, match="invalid result"):
        analyze(tmp_path, write_batch(tmp_path, [run("greedy", "scpe1", "e", 5, valid=0)], [("scpe1", "optimal", 5)]))
    with pytest.raises(ValueError, match="no reference"):
        analyze(tmp_path, write_batch(tmp_path, good, [("scpe2", "optimal", 5)]))
    with pytest.raises(ValueError, match="both an optimal"):
        analyze(tmp_path, write_batch(tmp_path, good, [("scpe1", "optimal", 5), ("scpe1", "best_known", 5)]))
    with pytest.raises(ValueError, match="not a run of Q2"):
        analyze(tmp_path, write_batch(tmp_path, [run("brute_force", "scpe1", "e", 5)], [("scpe1", "optimal", 5)]))
    with pytest.raises(ValueError, match="different budgets"):
        analyze(tmp_path, write_batch(tmp_path, good + [run("greedy", "scpe1", "e", 5, shuffle=2, time_limit=60)],
                                      [("scpe1", "optimal", 5)]))


def synthetic_runs():
    """4 CLR and 6 CYC instances with a reference of 100: greedy is far on CLR, close on CYC."""
    sizes = {"greedy": (130, 104), "greedy_random": (128, 110), "greedy_clean": (129, 103),
             "rwls": (101, 100), "simulated_annealing": (103, 101)}
    runs, references = [], []
    for family, count in (("clr", 4), ("cyc", 6)):
        for number in range(count):
            instance = f"scp{family}{number:02d}"
            references.append((instance, "best_known", 100))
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
    # Complete separation of 4 and 6 values: 2 of the C(10, 4) = 210 splits are as extreme.
    assert h2a["p_value"] == pytest.approx(2 / 210)
    assert h2a["confirmed"]

    h2b = result["h2b"]
    assert (h2b["instances"], h2b["wins"], h2b["ties"], h2b["losses"]) == (10, 10, 0, 0)
    assert h2b["confirmed"]
    # First CLR instance: greedy 130.5, RWLS 101.5, reference 100.
    assert h2b["share_removed"]["scpclr00"] == pytest.approx(29 / 30.5)


def test_comparison_uses_the_shared_statistical_tools(tmp_path):
    runs, references = synthetic_runs()
    result = analyze(tmp_path, write_batch(tmp_path, runs, references))
    comparison = result["comparison"]
    methods = comparison["methods"]
    assert methods == list(METHODS) and comparison["instances_used"] == 10

    gaps = [[row_of(result, i, m)["gap_pct"] for m in methods] for i, _, _ in references]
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
            r["best_time"] = 9.5 if r["shuffle"] == 1 else 2.0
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
    for r in runs:
        if r["method"] in ("rwls", "simulated_annealing"):
            r["best_time"] = 1.0 + r["shuffle"]
    output = export(tmp_path, write_batch(tmp_path, runs, references))

    # A batch that is not results/raw keeps its outputs next to it.
    assert output == tmp_path / "figures" / "heuristics"
    for name in ("summary.csv", "q2-tables.tex", "summary.txt", "statistics.json", "gap-boxplots.pdf",
                 "performance-profile.pdf", "order-effect.pdf", "best-time.pdf"):
        assert (output / name).stat().st_size > 0, name
    statistics = json.loads((output / "statistics.json").read_text())
    assert statistics["h2a"]["confirmed"] is True
    tables = (output / "q2-tables.tex").read_text()
    assert tables.count(r"\begin{table}") == 3          # CLR, CYC and the table by family
    assert "H2a" in (output / "summary.txt").read_text()
