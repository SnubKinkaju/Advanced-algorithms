import json
from pathlib import Path

import pytest

from setcover.instance import make_instance
from setcover.io import write_orlib
from setcover.runner import run_one

E1 = Path(__file__).resolve().parents[1] / "data" / "benchmarks" / "e" / "scpe1.txt"


def test_run_one_on_e1():
    record = run_one("trivial", E1, seed=0, time_limit=10.0)
    assert record["valid"]
    assert record["error"] is None
    assert record["size"] == 10
    assert record["status"] == "feasible"
    assert record["time"] >= 0


@pytest.mark.parametrize("method", ["rwls", "simulated_annealing"])
def test_json_run_contains_every_improvement(method, tmp_path):
    # In each half, greedy picks the largest subset first. The other two
    # subsets are forced and make that first choice redundant.
    subsets = [[0, 1, 2, 3], [0, 1, 4], [2, 3, 5],
               [6, 7, 8, 9], [6, 7, 10], [8, 9, 11]]
    path = tmp_path / "two-removals.txt"
    write_orlib(make_instance("two-removals", 12, subsets), path)

    record = run_one(method, path, seed=0, time_limit=10.0)
    record = json.loads(json.dumps(record, allow_nan=False))
    assert record["valid"] and record["size"] == 4
    trajectory = record["extra"]["trajectory"]
    assert [size for _, size in trajectory] == [6, 5, 4]
    times = [elapsed for elapsed, _ in trajectory]
    assert 0 <= times[0] <= times[1] <= times[2] <= record["time"]
    assert times[-1] == record["extra"]["best_time"]


def test_unknown_method_is_refused():
    with pytest.raises(ValueError):
        run_one("does_not_exist", E1, seed=0, time_limit=10.0)


def test_same_seed_gives_same_result():
    first = run_one("trivial", E1, seed=42, time_limit=10.0)
    second = run_one("trivial", E1, seed=42, time_limit=10.0)
    assert first["selected"] == second["selected"]


def test_mask_construction_is_not_timed():
    # Building the masks of sts/data.2187 takes about 0.5 s; with a limit of
    # 0.05 s the brute force used to be measured at about 0.6 s.
    path = Path(__file__).resolve().parents[1] / "data" / "benchmarks" / "sts" / "data.2187"
    record = run_one("brute_force", path, seed=0, time_limit=0.05)
    assert record["valid"]
    assert record["timed_out"]
    assert record["time"] < 0.2
    assert record["setup_time"] > record["time"]
