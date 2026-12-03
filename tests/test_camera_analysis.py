import json

import numpy as np
import pytest

from analysis.cameras import analyze


def batch(tmp_path, *, selected=(0, 3, 5), shuffle=0):
    header = "run_id,experiment,instance,method,time_limit,run_status,status,valid,time,size,shuffle"
    (tmp_path / "q5.csv").write_text(
        f"{header}\na,Q5,camera_small,rwls,2,ok,feasible,1,2.1,3,{shuffle}\n"
        "b,Q5,camera_small,rwls,2,killed,,,3.5,,0\n"
        "c,Q5,camera_small,rwls,2,not_run,,,,,0\n"
    )
    (tmp_path / "q5-solutions.jsonl").write_text(json.dumps(dict(run_id="a", selected=selected)) + "\n")
    refs = tmp_path / "reference.csv"
    refs.write_text("instance,type,value,source\ncamera_small,optimal,3,proof\ncamera_small,lp_bound,3,lp\n")
    return refs


def test_q5_statistics_use_correct_denominators(tmp_path):
    refs = batch(tmp_path)
    (row,), winners = analyze(tmp_path, refs)
    assert (row["planned"], row["attempted"], row["killed"], row["overruns"]) == (3, 2, 1, 1)
    assert row["mean_time_s"] == pytest.approx(2.8)
    assert (row["valid_covers"], row["mean_size"], row["mean_gap_pct"], row["mean_lp_gap_pct"]) == (1, 3, 0, 0)
    assert winners["camera_small"] == (3, "a", "rwls", [0, 3, 5])


def test_q5_restores_shuffled_camera_ids(tmp_path):
    perm = np.random.default_rng(4).permutation(6).tolist()
    refs = batch(tmp_path, selected=[perm.index(j) for j in (0, 3, 5)], shuffle=4)
    with pytest.raises(ValueError, match="specify --indices"):
        analyze(tmp_path, refs)
    _, winners = analyze(tmp_path, refs, "numpy-shuffled")
    assert winners["camera_small"][-1] == [0, 3, 5]


def test_q5_rejects_an_uncovered_exhibit(tmp_path):
    refs = batch(tmp_path, selected=[0, 1, 3])
    with pytest.raises(ValueError, match="not covered"):
        analyze(tmp_path, refs)


def test_q5_best_known_can_be_improved(tmp_path):
    refs = batch(tmp_path)
    refs.write_text("instance,type,value,source\ncamera_small,best_known,4,previous\n")
    (row,), _ = analyze(tmp_path, refs)
    assert row["reference_type"] == "best_known" and row["mean_gap_pct"] == -25
    assert row["mean_lp_gap_pct"] is None
