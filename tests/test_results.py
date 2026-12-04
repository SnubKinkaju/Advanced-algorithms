"""Tests of setcover.results against the data contract (doc/data-contract.md).

Every expected value below is computed by hand from the rules of the contract.
"""

import csv
import json
from pathlib import Path

import pytest

from setcover import results
from setcover.registry import METHODS

RUN_COLUMNS = results.RUN_COLUMNS


# ----------------------------------------------------------------------------
# Small files written by the tests
# ----------------------------------------------------------------------------

def base_run(**changes) -> dict:
    """A valid run of RWLS on a benchmark, as the campaign script writes it (all cells are text)."""
    row = {
        "run_id": "q2-00001", "experiment": "Q2", "method": "rwls", "instance": "scpclr10",
        "family": "clr", "n": "511", "m": "210", "p": "", "density": "0.123", "shuffle": "3",
        "seed": "1003", "time_limit": "10", "size": "25", "status": "feasible", "timed_out": "1",
        "stop_reason": "", "run_status": "ok", "lower_bound": "", "nodes": "", "best_time": "0.84",
        "lp_time": "", "time": "10.0", "setup_time": "0.05", "base_memory_mb": "80.5",
        "peak_memory_mb": "95.0", "valid": "1", "error": "", "commit": "abc1234",
    }
    row.update(changes)
    return row


def not_run_row(**changes) -> dict:
    row = base_run(run_id="q1a-00009", experiment="Q1-A", method="brute_force",
                   instance="rand_n60_m120_p0.1_s7", family="generated", n="60", m="120", p="0.1",
                   shuffle="0", seed="1000", time_limit="30", run_status="not_run")
    for column in ("size", "status", "timed_out", "best_time", "time", "setup_time",
                   "base_memory_mb", "peak_memory_mb", "valid"):
        row[column] = ""
    row.update(changes)
    return row


def write_csv(path: Path, rows: list[dict], columns=RUN_COLUMNS) -> Path:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_jsonl(path: Path, lines: list[dict]) -> Path:
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return path


def run(**changes) -> dict:
    """One parsed run, checked."""
    return results.parse_run(base_run(**changes))


# ----------------------------------------------------------------------------
# Classification of the methods (decision B2)
# ----------------------------------------------------------------------------

def test_every_registered_method_has_a_kind():
    for name in METHODS:
        assert results.method_kind(name) in {"exact", "heuristic", "reference", "other"}


def test_method_kinds():
    assert results.method_kind("branch_and_bound_v2") == "exact"
    assert results.method_kind("greedy_clean") == "heuristic"
    assert results.method_kind("highs") == "reference"
    with pytest.raises(results.ContractError):
        results.method_kind("unknown_method")


# ----------------------------------------------------------------------------
# Section 1: runs
# ----------------------------------------------------------------------------

def test_parse_a_valid_run():
    r = run()
    assert r["size"] == 25 and r["status"] == "feasible" and r["timed_out"] is True
    assert r["p"] is None and r["lower_bound"] is None and r["best_time"] == 0.84
    assert r["valid"] is True and r["error"] is None


def test_read_runs_concatenates_files_and_checks_unique_ids(tmp_path):
    a = write_csv(tmp_path / "q2.csv", [base_run()])
    b = write_csv(tmp_path / "q1a.csv", [not_run_row()])
    runs = results.read_runs([a, b])
    assert [r["run_id"] for r in runs] == ["q2-00001", "q1a-00009"]
    c = write_csv(tmp_path / "copy.csv", [base_run()])
    with pytest.raises(results.ContractError, match="q2-00001"):
        results.read_runs([a, c])


@pytest.mark.parametrize("changes, message", [
    ({"experiment": "Q9"}, "experiment"),
    ({"method": "magic"}, "method"),
    ({"family": "rail"}, "family"),
    ({"seed": "1004"}, "seed"),
    ({"p": "0.1"}, "p"),                                   # not a generated instance
    ({"run_status": "timeout"}, "run_status"),
    ({"status": "good"}, "status"),
    ({"timed_out": "yes"}, "timed_out"),
    ({"size": ""}, "size"),                                # a cover needs a size
    ({"status": "none"}, "size"),                          # no cover but a size
    ({"stop_reason": "tired"}, "stop_reason"),
    ({"time": ""}, "time"),
    ({"peak_memory_mb": ""}, "peak_memory_mb"),
    ({"commit": ""}, "commit"),
    ({"valid": "1", "error": "boom"}, "error"),            # a valid run has no error
    ({"lower_bound": "26"}, "lower_bound"),                # bound above the cover
    ({"best_time": "11.5"}, "best_time"),                  # found after the end of the run
    ({"n": "-3"}, "n"),
    ({"time_limit": "0"}, "time_limit"),
])
def test_check_run_rejects_each_broken_rule(changes, message):
    with pytest.raises(results.ContractError, match=message):
        results.parse_run(base_run(**changes))


def test_generated_instance_needs_p():
    row = not_run_row(p="")
    with pytest.raises(results.ContractError, match="p"):
        results.parse_run(row)


def test_invalid_result_is_refused_by_default():
    # The protocol stops the campaign on an invalid result: it never reaches the analysis.
    row = base_run(valid="0", error="2 element(s) not covered")
    with pytest.raises(results.ContractError, match="invalid"):
        results.parse_run(row)
    assert results.parse_run(row, allow_invalid=True)["valid"] is False


def test_empty_cells_by_run_status():
    nr = results.parse_run(not_run_row())
    assert nr["time"] is None and nr["size"] is None and nr["status"] is None
    with pytest.raises(results.ContractError, match="not_run"):
        results.parse_run(not_run_row(time="1.0"))
    killed = base_run(run_status="killed", size="", status="", timed_out="", best_time="",
                      valid="", peak_memory_mb="", time="71.2", error="stopped 60 s after the budget")
    assert results.parse_run(killed)["time"] == 71.2
    with pytest.raises(results.ContractError, match="peak_memory_mb"):
        results.parse_run(dict(killed, peak_memory_mb="90"))
    with pytest.raises(results.ContractError, match="error"):
        results.parse_run(dict(killed, error=""))
    crash = dict(killed, run_status="crash", peak_memory_mb="", setup_time="", base_memory_mb="",
                 time="0.2", error="MemoryError")
    assert results.parse_run(crash)["setup_time"] is None          # crash before the method started


# ----------------------------------------------------------------------------
# Section 2: solutions
# ----------------------------------------------------------------------------

def solutions_for(runs_rows, lines, tmp_path):
    runs = results.read_runs([write_csv(tmp_path / "q2.csv", runs_rows)])
    sols = results.read_solutions([write_jsonl(tmp_path / "q2-solutions.jsonl", lines)])
    results.check_solutions(runs, sols)
    return runs, sols


def test_valid_solutions(tmp_path):
    line = {"run_id": "q2-00001", "selected": list(range(25)),
            "trajectory": [[0.01, 27], [0.31, 26], [0.84, 25]]}
    runs, sols = solutions_for([base_run()], [line], tmp_path)
    assert sols["q2-00001"]["trajectory"][-1] == [0.84, 25]


@pytest.mark.parametrize("line, message", [
    ({"run_id": "q2-00001", "selected": list(range(24)), "trajectory": [[0.84, 25]]}, "selected"),
    ({"run_id": "q2-00001", "selected": [0] * 25, "trajectory": [[0.84, 25]]}, "twice"),
    ({"run_id": "q2-00001", "selected": list(range(190, 215)), "trajectory": [[0.84, 25]]}, "outside"),
    ({"run_id": "q2-00001", "selected": list(range(25))}, "trajectory"),
    ({"run_id": "q2-00001", "selected": list(range(25)), "trajectory": [[0.84, 26]]}, "last point"),
    ({"run_id": "q2-00001", "selected": list(range(25)),
      "trajectory": [[0.5, 25], [0.84, 25]]}, "decrease"),
    ({"run_id": "q2-00001", "selected": list(range(25)),
      "trajectory": [[0.9, 26], [0.84, 25]]}, "time"),
])
def test_check_solutions_rejects_each_broken_rule(tmp_path, line, message):
    with pytest.raises(results.ContractError, match=message):
        solutions_for([base_run()], [line], tmp_path)


def test_one_solution_line_for_each_ok_run_and_none_for_the_others(tmp_path):
    # Decision B5: a line for every run with run_status ok, no line for the others.
    with pytest.raises(results.ContractError, match="no solution line"):
        solutions_for([base_run()], [], tmp_path)
    line = {"run_id": "q1a-00009", "selected": [], "trajectory": []}
    with pytest.raises(results.ContractError, match="not_run"):
        solutions_for([not_run_row()], [line], tmp_path)


def test_no_trajectory_for_a_method_that_has_none(tmp_path):
    row = base_run(method="greedy", best_time="")
    line = {"run_id": "q2-00001", "selected": list(range(25)), "trajectory": [[0.1, 25]]}
    with pytest.raises(results.ContractError, match="trajectory"):
        solutions_for([row], [line], tmp_path)


def test_check_covers_against_the_instance(tmp_path):
    inst = tmp_path / "tiny.txt"
    inst.write_text("3 3\n1 1 1\n1 1\n2 1 2\n1 3\n")   # OR-Library: n m, the costs, then the subsets of each element
    row = base_run(instance="tiny", n="3", m="3", size="2", best_time="0.1",
                   time="0.2", family="e")
    runs = [results.parse_run(row)]
    good = {"q2-00001": {"selected": [0, 2], "trajectory": [[0.1, 2]]}}
    results.check_covers(runs, good, {"tiny": inst})
    bad = {"q2-00001": {"selected": [0, 1], "trajectory": [[0.1, 2]]}}
    with pytest.raises(results.ContractError, match="not covered"):
        results.check_covers(runs, bad, {"tiny": inst})


# ----------------------------------------------------------------------------
# Section 5: reference values
# ----------------------------------------------------------------------------

REF_COLUMNS = ("instance", "type", "value", "source")


def refs_from(tmp_path, rows):
    return results.read_references(write_csv(tmp_path / "reference.csv", rows, REF_COLUMNS))


def ref(instance, kind, value, source="highs"):
    return {"instance": instance, "type": kind, "value": str(value), "source": source}


def test_reference_value(tmp_path):
    refs = refs_from(tmp_path, [ref("a", "optimal", 10), ref("a", "lp_bound", 9),
                                ref("b", "best_known", 23, "gao2015"), ref("b", "lp_bound", 20),
                                ref("c", "lp_bound", 5)])
    assert results.z_ref(refs, "a") == 10 and refs["a"].kind == "optimal"
    assert results.z_ref(refs, "b") == 23 and refs["b"].kind == "best_known"
    assert refs["b"].lb == 20
    # Never the LP bound (decision B4: an error by default)
    with pytest.raises(results.ContractError, match="no reference"):
        results.z_ref(refs, "c")
    assert results.z_ref(refs, "c", allow_missing=True) is None
    with pytest.raises(results.ContractError, match="unknown"):
        results.z_ref(refs, "d")


@pytest.mark.parametrize("rows, message", [
    ([ref("a", "optimal", 10), ref("a", "best_known", 10), ref("a", "lp_bound", 9)], "both"),
    ([ref("a", "optimal", 10), ref("a", "optimal", 11), ref("a", "lp_bound", 9)], "twice"),
    ([ref("a", "optimal", 10)], "lp_bound"),
    ([ref("a", "optimal", 10), ref("a", "lp_bound", 12)], "above"),
    ([ref("a", "upper", 10), ref("a", "lp_bound", 9)], "type"),
    ([ref("a", "optimal", "ten"), ref("a", "lp_bound", 9)], "value"),
    ([ref("a", "optimal", 10, ""), ref("a", "lp_bound", 9)], "source"),
])
def test_check_references_rejects_each_broken_rule(tmp_path, rows, message):
    with pytest.raises(results.ContractError, match=message):
        refs_from(tmp_path, rows)


# ----------------------------------------------------------------------------
# Section 3: manifest, section 4: folds, section 6: features
# ----------------------------------------------------------------------------

MAN_COLUMNS = ("instance", "file", "family", "group", "block", "n", "m", "p", "seed", "density")


def man(instance, group="q1a", block="q1_n10_r2_p0.2", n=10, m=20, p="0.2", seed="1", family="generated"):
    return {"instance": instance, "file": f"data/instances/{instance}.txt", "family": family,
            "group": group, "block": block, "n": str(n), "m": str(m), "p": p, "seed": seed,
            "density": "0.2"}


def test_manifest_and_shared_blocks(tmp_path):
    rows = [man("a"), man("b", group="q1b"), man("scpe1", group="benchmark", block="e", n=50,
                                                    m=500, p="", seed="", family="e")]
    manifest = results.read_manifest(write_csv(tmp_path / "manifest.csv", rows, MAN_COLUMNS))
    assert manifest["b"]["group"] == "q1b" and manifest["scpe1"]["p"] is None
    # Same setting in Q1-A and Q1-B: one block (protocol, Q4)
    rows[1]["block"] = "q1b_n10_r2_p0.2"
    with pytest.raises(results.ContractError, match="block"):
        results.read_manifest(write_csv(tmp_path / "manifest.csv", rows, MAN_COLUMNS))


@pytest.mark.parametrize("changes, message", [
    ({"group": "q2"}, "group"),
    ({"p": ""}, "p"),
    ({"seed": ""}, "seed"),
    ({"block": ""}, "block"),
    ({"family": "e"}, "p"),           # a benchmark has no p
])
def test_check_manifest_rejects_each_broken_rule(tmp_path, changes, message):
    row = man("a")
    row.update(changes)
    with pytest.raises(results.ContractError, match=message):
        results.read_manifest(write_csv(tmp_path / "manifest.csv", [row], MAN_COLUMNS))


def test_folds(tmp_path):
    rows = [man("a"), man("b", group="q1b"), man("c", group="q4-extra", block="q4_b01")]
    manifest = results.read_manifest(write_csv(tmp_path / "manifest.csv", rows, MAN_COLUMNS))
    good = [{"instance": "a", "fold": "1"}, {"instance": "b", "fold": "1"}, {"instance": "c", "fold": "2"}]
    folds = results.read_folds(write_csv(tmp_path / "folds.csv", good, ("instance", "fold")), manifest)
    assert folds == {"a": 1, "b": 1, "c": 2}
    split = [dict(good[0]), {"instance": "b", "fold": "3"}, dict(good[2])]
    with pytest.raises(results.ContractError, match="block"):
        results.read_folds(write_csv(tmp_path / "folds.csv", split, ("instance", "fold")), manifest)
    with pytest.raises(results.ContractError, match="missing"):
        results.read_folds(write_csv(tmp_path / "folds.csv", good[:2], ("instance", "fold")), manifest)
    wrong = [dict(good[0], fold="6"), good[1], good[2]]
    with pytest.raises(results.ContractError, match="fold"):
        results.read_folds(write_csv(tmp_path / "folds.csv", wrong, ("instance", "fold")), manifest)


def test_features(tmp_path):
    row = {c: "1" for c in results.FEATURE_COLUMNS}
    row.update(instance="a", probe_status="presolved", commit="abc1234", feature_time="0.31")
    feats = results.read_features(write_csv(tmp_path / "features.csv", [row], results.FEATURE_COLUMNS))
    assert feats["a"]["probe_status"] == "presolved" and feats["a"]["feature_time"] == 0.31
    with pytest.raises(results.ContractError, match="probe_status"):
        results.read_features(write_csv(tmp_path / "features.csv", [dict(row, probe_status="done")],
                                        results.FEATURE_COLUMNS))


# ----------------------------------------------------------------------------
# Section 7: values computed by the analysis
# ----------------------------------------------------------------------------

def test_gaps():
    assert results.gap(25, 23) == pytest.approx(2 / 23)
    assert results.gap_lb(25, 20) == pytest.approx(5 / 20)
    assert results.gap(22, 23) == pytest.approx(-1 / 23)        # better than a best known value
    assert results.gap(None, 23) is None


def test_overrun_success_failure():
    assert not results.is_overrun(run(time="11.0"))                 # exactly budget + 1: no overrun
    assert results.is_overrun(run(time="11.01"))
    exact = dict(method="branch_and_bound_v2", status="optimal", timed_out="0", time="3.0",
                 best_time="1.0", lower_bound="25")
    assert results.is_success(run(**exact)) and not results.is_failure(run(**exact))
    late = run(**dict(exact, time="11.5", best_time="1.0"))
    assert not results.is_success(late) and results.is_failure(late)  # proof after the budget
    unproved = run(**dict(exact, status="feasible", lower_bound=""))
    assert results.is_failure(unproved)
    nr = results.parse_run(not_run_row())
    assert not results.is_success(nr) and not results.is_failure(nr)
    assert not results.counts_in_success_rate(nr)


def test_usable_cover():
    assert results.usable_cover(run())
    assert not results.usable_cover(run(time="12.0"))                       # heuristic with an overrun
    assert results.usable_cover(run(method="branch_and_bound_v2", time="12.0", best_time="2.0"))
    assert not results.usable_cover(run(status="none", size="", best_time=""))
    assert not results.usable_cover(results.parse_run(not_run_row()))


def test_reaching_the_reference_and_its_time():
    r = run()                                         # size 25, best_time 0.84
    sol = {"selected": list(range(25)), "trajectory": [[0.01, 27], [0.31, 26], [0.84, 25]]}
    assert results.reaches_reference(r, 26) and results.reaches_reference(r, 25)
    assert not results.reaches_reference(r, 24)
    assert results.time_to_reference(r, sol, 26) == 0.31             # first point at most 26
    assert results.time_to_reference(r, sol, 25) == 0.84
    assert results.time_to_reference(r, sol, 24) is None
    greedy = run(method="greedy", best_time="", time="0.2")
    assert results.time_to_reference(greedy, {"selected": list(range(25))}, 25) == 0.2   # decision B1
    over = run(time="12.0")
    assert not results.reaches_reference(over, 26) and results.time_to_reference(over, sol, 26) is None


def test_memory_used():
    assert results.memory_used(run()) == pytest.approx(14.5)
    killed = base_run(run_status="killed", size="", status="", timed_out="", best_time="", valid="",
                      peak_memory_mb="", time="71.2", error="stopped")
    assert results.memory_used(results.parse_run(killed)) is None


def test_per_instance_mean_and_counts():
    runs = [run(run_id=f"q2-{k}", shuffle=str(k), seed=str(1000 + k), size=str(s))
            for k, s in zip(range(1, 5), (25, 26, 27, 24))]
    runs.append(run(run_id="q2-9", shuffle="9", seed="1009", size="20", time="12.0"))   # overrun
    out = results.per_instance(runs, lambda r: r["size"])
    value = out["Q2", "rwls", "scpclr10"]
    assert value.mean == pytest.approx(25.5) and value.n_used == 4 and value.n_runs == 5
    assert value.n_overruns == 1 and value.flagged                       # decision B3


def test_per_instance_with_no_usable_run_has_no_value():
    runs = [run(run_id="q2-1", shuffle="1", seed="1001", status="none", size="", best_time="")]
    value = results.per_instance(runs, lambda r: r["size"])["Q2", "rwls", "scpclr10"]
    assert value.mean is None and value.n_used == 0 and value.flagged


def test_per_instance_never_averages_two_orders_of_an_exact_method():
    exact = dict(method="branch_and_bound_v2", experiment="Q1-C", status="optimal", timed_out="0",
                 time="3.0", best_time="1.0")
    runs = [run(run_id="a", shuffle="0", seed="1000", **exact),
            run(run_id="b", shuffle="1", seed="1001", **exact)]
    with pytest.raises(results.ContractError, match="order"):           # decision B7
        results.per_instance(runs, lambda r: r["time"])


def test_per_instance_never_averages_the_file_order_with_shuffles():
    greedy = dict(method="greedy", experiment="Q2")
    runs = [run(run_id="a", shuffle="0", seed="1000", **greedy),
            run(run_id="b", shuffle="1", seed="1001", **greedy)]
    with pytest.raises(results.ContractError, match="file order"):
        results.per_instance(runs, lambda r: r["size"])
    assert results.per_instance(runs[1:], lambda r: r["size"])


def test_per_instance_refuses_mixed_budgets():
    runs = [run(run_id="a"), run(run_id="b", shuffle="4", seed="1004", time_limit="60", time="60")]
    with pytest.raises(results.ContractError, match="budget"):
        results.per_instance(runs, lambda r: r["size"])


# ----------------------------------------------------------------------------
# Q4: the simulated selector
# ----------------------------------------------------------------------------

def bnb(**changes):
    values = dict(experiment="Q4", method="branch_and_bound_v2", instance="rand_n40_m80_p0.1_s1",
                  family="generated", n="40", m="80", p="0.1", shuffle="0", seed="1000",
                  status="feasible", timed_out="1", best_time="9.9", time="10.0", size="12",
                  lower_bound="10", lp_time="0.004")
    values.update(changes)
    return run(**values)


def test_selector_proof_within_the_reduced_budget():
    proved = bnb(status="optimal", timed_out="0", time="4.0", best_time="2.0")
    out = results.selector_outcome(proved, {"trajectory": [[0.01, 13], [2.0, 12]]}, 0.3, "ok")
    assert out.proved
    late = bnb(status="optimal", timed_out="0", time="9.8", best_time="2.0")
    out = results.selector_outcome(late, {"trajectory": [[0.01, 13], [2.0, 12]]}, 0.3, "ok")
    assert not out.proved and out.size == 12                       # 9.8 > 10 - 0.3
    on_time = bnb(status="optimal", timed_out="0", time="9.7", best_time="2.0")
    assert results.selector_outcome(on_time, {"trajectory": [[2.0, 12]]}, 0.3, "ok").proved   # 9.7 <= 9.7
    just_late = bnb(status="optimal", timed_out="0", time="9.71", best_time="2.0")
    assert not results.selector_outcome(just_late, {"trajectory": [[2.0, 12]]}, 0.3, "ok").proved


def test_selector_cover_at_the_reduced_budget():
    sol = {"trajectory": [[0.01, 14], [5.0, 13], [9.9, 12]]}
    out = results.selector_outcome(bnb(), sol, 0.3, "ok")
    assert not out.proved and out.size == 13                        # 9.9 > 9.7: last point is 13
    assert results.selector_score(out, 12) == pytest.approx(-1 / 12)
    assert results.selector_score(results.selector_outcome(bnb(), sol, 0.3, "presolved"), 12) == 1


def test_selector_without_cover_at_the_reduced_budget():
    out = results.selector_outcome(bnb(), {"trajectory": [[9.8, 12]]}, 0.3, "ok")
    assert out.size is None and results.selector_score(out, 12) is None     # decision B6


def test_lp_check():
    assert results.lp_check(bnb(lp_time="0.004"), 0.3)
    assert not results.lp_check(bnb(lp_time="1.95"), 0.3)              # 1.95 >= 0.2 * 9.7 = 1.94
    with pytest.raises(results.ContractError, match="lp_time"):
        results.lp_check(bnb(lp_time=""), 0.3)