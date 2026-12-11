import json
import sys

import pytest

from campaign import make_references as mr
from setcover.instance import make_instance


def run(run_id, method, status, size, experiment="reference"):
    return {"run_id": run_id, "experiment": experiment, "method": method, "status": status, "size": size,
            "run_status": "ok"}


def test_highs_proof_gives_an_optimal_value():
    row = mr.value_row("scpe1", {"type": "best_known", "value": 5, "source": "wang2021"},
                       [run("reference-1", "highs", "optimal", 5)], lp=4)
    assert row == {"instance": "scpe1", "type": "optimal", "value": 5, "source": "reference-1"}


def test_highs_proof_above_a_certificate_is_refused():
    with pytest.raises(SystemExit, match="certificate"):
        mr.value_row("scpe1", {"type": "best_known", "value": 5, "source": "wang2021"},
                     [run("reference-1", "highs", "optimal", 6)], lp=4)


def test_published_value_is_kept_without_a_proof():
    published = {"type": "best_known", "value": 25, "source": "wang2021"}
    row = mr.value_row("scpclr10", published, [run("reference-2", "highs", "feasible", 25)], lp=21)
    assert row == {"instance": "scpclr10", **published}


def test_hall_cover_at_the_lp_bound_is_optimal():
    runs = [run("reference-3", "rwls", "feasible", 20), run("reference-4", "highs", "feasible", 19)]
    row = mr.value_row("camera_large", None, runs, lp=19)
    assert row == {"instance": "camera_large", "type": "optimal", "value": 19, "source": "reference-4"}


def test_hall_without_proof_takes_the_best_cover():
    runs = [run("reference-5", "rwls", "feasible", 41), run("reference-6", "highs", "feasible", 43)]
    row = mr.value_row("camera_fov_large", None, runs, lp=30)
    assert row == {"instance": "camera_fov_large", "type": "best_known", "value": 41, "source": "reference-5"}


def test_hall_without_runs_has_no_value():
    assert mr.value_row("camera_small", None, [], lp=3) is None


def test_is_cover():
    inst = make_instance("tiny", 3, [[0, 1], [1, 2], [2]])
    assert mr.is_cover(inst, [0, 1])
    assert not mr.is_cover(inst, [0])
    assert not mr.is_cover(inst, [0, 0, 1])
    assert not mr.is_cover(inst, [0, 3])


@pytest.fixture
def literature_files(tmp_path, monkeypatch):
    protocol = tmp_path / "protocol.tex"
    protocol.write_text("\\bibitem{wang2021} A. \\bibitem{fulkerson1974} B.\n", encoding="utf-8")
    monkeypatch.setattr(mr, "PROTOCOL", protocol)
    literature = tmp_path / "literature.csv"
    monkeypatch.setattr(mr, "LITERATURE", literature)
    certificates = tmp_path / "certificates.jsonl"
    monkeypatch.setattr(mr, "CERTIFICATES", certificates)
    return literature, certificates


def test_unknown_source_is_refused(literature_files):
    literature, _ = literature_files
    literature.write_text("instance,type,value,source\ntiny,best_known,2,gao2015\n")
    with pytest.raises(SystemExit, match="bibliography"):
        mr.read_literature({"tiny"})


def test_missing_benchmark_is_refused(literature_files):
    literature, _ = literature_files
    literature.write_text("instance,type,value,source\ntiny,best_known,2,wang2021\n")
    with pytest.raises(SystemExit, match="no published value"):
        mr.read_literature({"tiny", "other"})


@pytest.mark.parametrize("selected, message", [([0], "size"), ([0, 2], "does not cover")])
def test_bad_certificate_is_refused(literature_files, selected, message):
    _, certificates = literature_files
    inst = make_instance("tiny", 4, [[0, 1], [1, 2], [2], [3]])
    certificates.write_text(json.dumps({"instance": "tiny", "selected": selected}) + "\n")
    literature = {"tiny": {"type": "best_known", "value": 2, "source": "wang2021"}}
    with pytest.raises(SystemExit, match=message):
        mr.check_certificates(literature, {"tiny": inst})


def test_committed_benchmark_values_are_reached_by_their_certificates(tmp_path, monkeypatch):
    out = tmp_path / "reference.csv"
    monkeypatch.setattr(sys, "argv", ["make_references", "--benchmarks-only", "--output", str(out)])
    mr.main()
    lines = out.read_text().splitlines()
    assert lines[0] == "instance,type,value,source"
    assert "scpcyc10,best_known,1792,pinard2020" in lines
    assert "sts2187,best_known,1963,pinard2020" in lines


def test_runs_of_another_folder_never_write_data_reference(tmp_path):
    with pytest.raises(SystemExit, match="results/raw"):
        mr.main(["--runs", str(tmp_path)])


def test_runs_are_read_from_the_folder_given(tmp_path):
    assert mr.campaign_runs({}, tmp_path) == {}


def test_proof_of_an_exact_method_gives_an_optimal_value():
    runs = [run("q1a-00007", "branch_and_bound_v2", "optimal", 12, "Q1-A"),
            run("q4-00003", "rwls", "feasible", 12, "Q4")]
    row = mr.value_row("rand_a", None, runs, lp=10)
    assert row == {"instance": "rand_a", "type": "optimal", "value": 12, "source": "q1a-00007"}


def test_highs_comes_before_an_exact_method():
    runs = [run("q1a-00001", "branch_and_bound", "optimal", 12, "Q1-A"),
            run("referenceq1-00002", "highs", "optimal", 12)]
    assert mr.value_row("rand_a", None, runs, lp=10)["source"] == "referenceq1-00002"


def test_published_optimum_comes_before_an_exact_method():
    published = {"type": "optimal", "value": 18, "source": "fulkerson1974"}
    runs = [run("q1c-00004", "brute_force", "optimal", 18, "Q1-C")]
    assert mr.value_row("sts27", published, runs, lp=9) == {"instance": "sts27", **published}


def test_proofs_of_different_sizes_are_refused():
    runs = [run("q1a-00001", "branch_and_bound", "optimal", 12, "Q1-A"),
            run("q1a-00002", "dp_memoized", "optimal", 13, "Q1-A")]
    with pytest.raises(SystemExit, match="different sizes"):
        mr.value_row("rand_a", None, runs, lp=10)


def test_proof_against_a_published_optimum_is_refused():
    published = {"type": "optimal", "value": 18, "source": "fulkerson1974"}
    with pytest.raises(SystemExit, match="published optimum"):
        mr.value_row("sts27", published, [run("q1c-00004", "brute_force", "optimal", 17, "Q1-C")], lp=9)


def test_proof_of_a_heuristic_status_is_not_a_proof():
    runs = [run("q2-00001", "rwls", "optimal", 7, "Q2"), run("q2-00002", "greedy", "feasible", 8, "Q2")]
    row = mr.value_row("rand_a", None, runs, lp=5)
    assert row["type"] == "best_known" and row["value"] == 7


def test_z_best_prefers_the_separate_run_on_a_tie():
    runs = [run("q4-00001", "rwls", "feasible", 30, "Q4"),
            run("reference-00090", "rwls", "feasible", 30),
            run("q1a-00002", "greedy", "feasible", 33, "Q1-A")]
    row = mr.value_row("rand_b", None, runs, lp=25)
    assert row == {"instance": "rand_b", "type": "best_known", "value": 30, "source": "reference-00090"}


def test_z_best_is_the_smallest_cover_of_any_experiment():
    runs = [run("reference-00090", "rwls", "feasible", 31), run("q4-00001", "rwls", "feasible", 30, "Q4")]
    assert mr.value_row("rand_b", None, runs, lp=25)["source"] == "q4-00001"


def test_cover_below_an_optimum_is_refused():
    row = {"instance": "rand_a", "type": "optimal", "value": 12, "source": "q1a-00007"}
    with pytest.raises(SystemExit, match="below the optimum"):
        mr.check_row(row, 10, [run("q4-00003", "rwls", "feasible", 11, "Q4")])


def test_cover_below_a_published_best_known_value_is_refused():
    row = {"instance": "scpcyc09", "type": "best_known", "value": 772, "source": "pinard2020"}
    with pytest.raises(SystemExit, match="below the best known value"):
        mr.check_row(row, 576, [run("q2-00003", "rwls", "feasible", 771, "Q2")])


def test_lp_bound_above_the_value_is_refused():
    row = {"instance": "rand_a", "type": "best_known", "value": 12, "source": "q4-00001"}
    with pytest.raises(SystemExit, match="LP bound"):
        mr.check_row(row, 13, [])


def test_run_files_lists_one_file_per_experiment_without_calibration(tmp_path):
    for name in ("q1a", "q3b", "reference", "calibration", "folds", "features"):
        (tmp_path / f"{name}.csv").write_text("")
    assert mr.run_files(tmp_path) == ["q1a", "q3b", "reference"]


@pytest.fixture
def stored(tmp_path, monkeypatch):
    """A reference file of two instances, checked against runs given by the test."""
    manifest = {"rand_a": {"group": "q1a"}, "rand_x": {"group": "q4-extra"}}
    runs = {"rand_a": [run("q1a-00007", "branch_and_bound_v2", "optimal", 12, "Q1-A")]}
    monkeypatch.setattr(mr, "read_manifest", lambda path: manifest)
    monkeypatch.setattr(mr, "read_literature", lambda benchmarks: {})
    monkeypatch.setattr(mr, "campaign_runs", lambda m, folder: runs)
    path = tmp_path / "reference.csv"
    path.write_text("instance,type,value,source\nrand_a,optimal,12,q1a-00007\nrand_a,lp_bound,10,highs\n")
    return path, runs


def test_up_to_date_file_passes(stored):
    path, runs = stored
    assert mr.check_up_to_date(path, path.parent) is runs


def test_file_older_than_a_new_proof_is_stale(stored):
    path, runs = stored
    runs["rand_a"] = [run("q1a-00007", "branch_and_bound_v2", "feasible", 12, "Q1-A"),
                      run("referenceq1-00001", "highs", "optimal", 12)]
    with pytest.raises(SystemExit, match="out of date"):
        mr.check_up_to_date(path, path.parent)


def test_file_without_a_generated_instance_that_ran_is_stale(stored):
    path, runs = stored
    runs["rand_x"] = [run("q4extra-00001", "rwls", "feasible", 9, "Q4")]
    with pytest.raises(SystemExit, match="rand_x is missing"):
        mr.check_up_to_date(path, path.parent)


def test_highs_comes_before_a_published_optimum():
    published = {"type": "optimal", "value": 18, "source": "fulkerson1974"}
    row = mr.value_row("sts27", published, [run("reference-00011", "highs", "optimal", 18)], lp=9)
    assert row == {"instance": "sts27", "type": "optimal", "value": 18, "source": "reference-00011"}
