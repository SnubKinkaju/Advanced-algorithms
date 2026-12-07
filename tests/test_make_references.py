import json
import sys

import pytest

from campaign import make_references as mr
from setcover.instance import make_instance


def run(run_id, method, status, size):
    return {"run_id": run_id, "method": method, "status": status, "size": size}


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


def test_reference_runs_are_read_from_the_folder_given(tmp_path):
    assert mr.reference_runs({}, tmp_path) == {}
