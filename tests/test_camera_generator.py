import math
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import Bounds, LinearConstraint, milp

from setcover import camera
from setcover.instance import make_instance

CASES = Path(__file__).resolve().parents[1] / "data" / "instances" / "camera"
TINY = camera.Spec("tiny", 12, 8, stands=2, point_step=2.0, wall_step=2.0, ceiling_step=2.0, seed=1)


def optimum(sets, n):
    A = np.zeros((n, len(sets)))
    for j, s in enumerate(sets):
        A[list(s), j] = 1
    res = milp(np.ones(len(sets)), constraints=LinearConstraint(A, lb=1),
               integrality=np.ones(len(sets)), bounds=Bounds(0, 1))
    assert res.status == 0
    return round(res.fun)


def test_range_follows_the_pixel_density_formula():
    spec = camera.SPECS[0]
    # Kritter et al. (2021): r = R_h / (2 P tan(F_h / 2)), with 1920 px, 65 degrees and 125 px/m.
    assert camera.camera_range(spec) == pytest.approx(1920 / (2 * 125 * math.tan(math.radians(32.5))))
    assert camera.camera_range(spec) == pytest.approx(12.06, abs=0.01)
    # Camera at 2.5 m, target at 1.5 m: the floor range removes a height difference of 1 m.
    assert camera.floor_range(spec) == pytest.approx(math.sqrt(camera.camera_range(spec) ** 2 - 1))


def test_segment_against_a_stand():
    box = (2, 2, 4, 3)
    assert camera.crosses((0, 2.5), (6, 2.5), box)          # goes through it
    assert not camera.crosses((0, 4), (6, 4), box)          # passes above it
    assert not camera.crosses((0, 0), (1.9, 2.5), box)      # stops before it
    assert not camera.crosses((0, 3), (6, 3), box)          # runs along an edge only


def test_field_of_view_range_and_occlusion():
    spec = camera.Spec("t", 30, 10, stands=0, point_step=1, wall_step=1, ceiling_step=1, seed=0)
    reach = camera.floor_range(spec)
    points = [
        (10.0, 5.0),                # 0: straight ahead, behind the stand
        (8.0, 7.0),                 # 1: 33.7 degrees off the 0-degree axis, visible
        (9.0, 7.0),                 # 2: 26.6 degrees off the 0-degree axis, visible
        (5.0 + reach + 0.5, 9.0),   # 3: in the field of view of the 0-degree axis, too far
    ]
    stand = (6.0, 4.8, 7.0, 5.2)
    seen = {angle: s for _, angle, s in camera.candidates(spec, points, [(5.0, 5.0)], [stand])}
    assert seen[0.0] == [2]
    assert seen[45.0] == [1, 2]


def test_reduction_keeps_the_optimum_and_removes_contained_candidates():
    stands = camera.place_stands(TINY)
    points = camera.floor_points(TINY, stands)
    raw = camera.candidates(TINY, points, camera.mounts(TINY, stands), stands)
    kept = camera.reduce(raw)
    sets = [set(s) for _, _, s in kept]
    assert all(sets) and len(sets) < len(raw)
    assert not any(a <= b for i, a in enumerate(sets) for j, b in enumerate(sets) if i != j)
    raw_sets = [s for _, _, s in raw if s]
    assert optimum([s for _, _, s in kept], len(points)) == optimum(raw_sets, len(points))


def test_points_avoid_the_stands_and_are_all_covered():
    inst, points, cameras, stands = camera.generate(TINY)
    assert inst.n == len(points) and inst.m == len(cameras)
    assert all(inst.covering)
    for x, y in points:
        assert not any(b[0] - camera.CLEARANCE <= x <= b[2] + camera.CLEARANCE
                       and b[1] - camera.CLEARANCE <= y <= b[3] + camera.CLEARANCE for b in stands)


def test_the_seed_fixes_the_instance():
    first, second = camera.generate(TINY), camera.generate(TINY)
    assert first[0] == second[0] and first[3] == second[3]
    other = camera.generate(camera.Spec(**{**TINY.__dict__, "seed": 2}))
    assert other[3] != first[3]


@pytest.mark.parametrize("spec", camera.SPECS, ids=lambda s: s.name)
def test_frozen_files_are_the_generator_output(spec, tmp_path):
    camera.write(spec, tmp_path)
    for suffix in (".txt", "-layout.csv", "-stands.csv", "-spec.json"):
        name = f"{spec.name}{suffix}"
        assert (tmp_path / name).read_bytes() == (CASES / name).read_bytes(), name


def test_make_instance_of_the_frozen_layout_matches_the_file():
    # The layout alone (points, camera positions and axes, stands) gives back the solver file.
    from setcover.io import read_instance
    import csv
    import json

    for spec in camera.SPECS:
        params = json.loads((CASES / f"{spec.name}-spec.json").read_text())
        with (CASES / f"{spec.name}-layout.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        points = [(float(r["x_m"]), float(r["y_m"])) for r in rows if r["id"].startswith("P")]
        with (CASES / f"{spec.name}-stands.csv").open(newline="") as stream:
            stands = [tuple(map(float, r.values())) for r in csv.DictReader(stream)]
        reach, half = camera.floor_range(spec), math.radians(params["fov_deg"]) / 2
        sets = []
        for r in (r for r in rows if r["id"].startswith("C")):
            c, axis = (float(r["x_m"]), float(r["y_m"])), math.radians(float(r["angle_deg"]))
            sets.append([i for i, p in enumerate(points)
                         if math.dist(p, c) <= reach
                         and abs((math.atan2(p[1] - c[1], p[0] - c[0]) - axis + math.pi) % (2 * math.pi) - math.pi) <= half
                         and not any(camera.crosses(c, p, b) for b in stands)])
        assert make_instance(spec.name, len(points), sets).sets == read_instance(CASES / f"{spec.name}.txt").sets
