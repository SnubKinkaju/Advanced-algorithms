import csv
from pathlib import Path

import pytest

from setcover.io import read_instance

CASES = Path(__file__).resolve().parents[1] / "data" / "instances" / "camera"


@pytest.mark.parametrize("name,n,m", [("camera_small", 8, 6), ("camera_large", 96, 64)])
def test_solver_file_matches_floor_plan(name, n, m):
    inst = read_instance(CASES / f"{name}.txt")
    assert (inst.name, inst.n, inst.m) == (name, n, m)

    with (CASES / f"{name}-layout.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    locations = {row["id"]: (float(row["x_m"]), float(row["y_m"])) for row in rows}
    assert len(locations) == len(rows) == n + m
    points = [locations[f"P{i + 1}"] for i in range(n)]
    for j, subset in enumerate(inst.sets):
        x, y = locations[f"C{j + 1}"]
        visible = tuple(i for i, (px, py) in enumerate(points)
                        if (px - x) ** 2 + (py - y) ** 2 <= 3 ** 2)
        assert subset == visible
        assert subset
    assert all(inst.covering)


def test_small_hall_cover_and_lower_bound():
    inst = read_instance(CASES / "camera_small.txt")
    # C1, C4 and C6 cover the floor. No camera sees two of P1, P3 and P8.
    assert set().union(*(inst.sets[j] for j in (0, 3, 5))) == set(range(inst.n))
    assert all(len({0, 2, 7}.intersection(subset)) <= 1 for subset in inst.sets)
