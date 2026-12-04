import time
from pathlib import Path

import numpy as np
import pytest

from setcover.bounds import counting_bound
from setcover.generator import generate
from setcover.instance import make_instance
from setcover.io import read_instance
from setcover.methods import branch_and_bound, branch_and_bound_v2, greedy, highs_ref
from setcover.registry import METHODS
from setcover.result import verify

BENCHMARKS = Path(__file__).resolve().parents[1] / "data" / "benchmarks"


def run(inst, time_limit=10.0, **params):
    return branch_and_bound_v2.solve(inst, time_limit, np.random.default_rng(0), **params)


def test_small_instance():
    inst = make_instance("toy", 5, [[0, 1, 2], [2, 3], [3, 4], [0, 4], [1]])
    res = run(inst)
    verify(inst, res)
    assert res.status == "optimal"
    assert res.size == 2


@pytest.mark.parametrize("use_lp", [True, False])
def test_beats_greedy(use_lp):
    # Greedy takes {0,1,2,3} then two other subsets: 3 in total.
    # The optimum is {0,1,4} + {2,3,5}: 2 subsets.
    inst = make_instance("trap", 6, [[0, 1, 2, 3], [0, 1, 4], [2, 3, 5]])
    res = run(inst, use_lp=use_lp)
    verify(inst, res)
    assert res.status == "optimal"
    assert res.size == 2
    assert res.lower_bound == 2


def test_uncoverable():
    inst = make_instance("bad", 3, [[0, 1]])
    res = run(inst)
    verify(inst, res)
    assert res.status == "none"
    assert res.extra["reason"] == "infeasible"


def test_empty_instance():
    inst = make_instance("empty", 0, [[]])
    res = run(inst)
    verify(inst, res)
    assert res.status == "optimal"
    assert res.size == 0


def test_zero_time_limit():
    inst = make_instance("trap", 6, [[0, 1, 2, 3], [0, 1, 4], [2, 3, 5]])
    res = run(inst, time_limit=0.0)
    verify(inst, res)
    assert res.status == "none"
    assert res.timed_out


def test_timeout_returns_valid_cover():
    inst = read_instance(BENCHMARKS / "clr" / "scpclr10.txt")
    res = run(inst, time_limit=1.0)
    verify(inst, res)
    assert res.timed_out
    assert res.status == "feasible"
    assert res.lower_bound <= res.size


def test_matches_highs_on_random_instances():
    rng = np.random.default_rng(42)
    for k in range(20):
        n, m = 12, 15
        sets = [[e for e in range(n) if rng.random() < 0.3] for _ in range(m)]
        for e in range(n):
            sets[rng.integers(m)].append(e)
        inst = make_instance(f"rand{k}", n, sets)
        res = run(inst)
        ref = highs_ref.solve(inst, 10.0, np.random.default_rng(0))
        verify(inst, res)
        assert res.status == "optimal"
        assert res.size == ref.size


def test_matches_brute_force_and_dp_with_and_without_lp():
    for seed in range(30):
        inst = generate(6 + seed % 12, 6 + seed % 14, [0.15, 0.25, 0.35][seed % 3], seed)
        bf = METHODS["brute_force"](inst, 30.0, np.random.default_rng(seed))
        dp = METHODS["dp_bottom_up"](inst, 30.0, np.random.default_rng(seed))
        for use_lp in (True, False):
            res = run(inst, use_lp=use_lp)
            verify(inst, res)
            assert res.status == "optimal"
            assert res.size == bf.size == dp.size


def test_matches_highs_on_larger_generated_instances():
    # Larger than brute force and DP can handle, and the same optimum as v1.
    for seed in range(15):
        inst = generate(30, 45, 0.15, seed)
        res = run(inst)
        ref = highs_ref.solve(inst, 30.0, np.random.default_rng(0))
        v1 = branch_and_bound.solve(inst, 30.0, np.random.default_rng(0))
        verify(inst, res)
        assert res.status == "optimal"
        assert res.size == ref.size == v1.size


@pytest.mark.parametrize(
    "relative_path, optimum",
    [("sts/data.9", 5), ("sts/data.15", 9), ("sts/data.27", 18), ("e/scpe1.txt", 5)],
)
def test_benchmarks_solved_to_optimality(relative_path, optimum):
    inst = read_instance(BENCHMARKS / relative_path)
    res = run(inst, time_limit=60.0)
    verify(inst, res)
    assert res.status == "optimal"
    assert res.size == optimum


def test_stops_when_the_lp_bound_is_reached():
    # On this instance the greedy cover is not optimal, the search finds a
    # cover of the size of the LP bound and stops there: fewer nodes than
    # without the LP, which has to explore the rest of the tree.
    inst = generate(25, 40, 0.15, 5)
    with_lp = run(inst, use_lp=True)
    without_lp = run(inst, use_lp=False)
    verify(inst, with_lp)
    assert with_lp.status == without_lp.status == "optimal"
    assert with_lp.size == without_lp.size == with_lp.extra["lp_bound"]
    assert 0 < with_lp.nodes < without_lp.nodes


def test_explores_fewer_nodes_than_v1():
    # The stronger node bounds cut more branches than the counting bound of v1.
    inst = read_instance(BENCHMARKS / "e" / "scpe1.txt")
    v1 = branch_and_bound.solve(inst, 60.0, np.random.default_rng(0), use_lp=False)
    v2 = run(inst, time_limit=60.0, use_lp=False)
    assert v1.status == v2.status == "optimal"
    assert v2.nodes < v1.nodes


def test_starts_from_the_greedy_cover():
    inst = read_instance(BENCHMARKS / "cyc" / "scpcyc06.txt")
    start = METHODS["greedy"](inst, 10.0, np.random.default_rng(0))
    res = run(inst, time_limit=0.5)
    verify(inst, res)
    assert res.size <= start.size


def test_lp_gets_only_a_share_of_the_budget():
    # In v1 the LP could take the whole budget and leave no node to explore.
    inst = read_instance(BENCHMARKS / "cyc" / "scpcyc11.txt")
    begin = time.perf_counter()
    res = run(inst, time_limit=2.0, lp_fraction=0.2)
    elapsed = time.perf_counter() - begin
    verify(inst, res)
    assert res.timed_out
    assert res.nodes > 0
    assert elapsed < 4.0


@pytest.mark.parametrize("relative_path", ["sts/data.1215", "sts/data.2187"])
def test_time_limit_respected_without_lp_on_large_instance(relative_path):
    inst = read_instance(BENCHMARKS / relative_path)
    begin = time.perf_counter()
    res = run(inst, time_limit=1.0, use_lp=False)
    elapsed = time.perf_counter() - begin
    verify(inst, res)
    assert res.timed_out
    assert elapsed < 2.0


@pytest.mark.parametrize("relative_path, bound", [("sts/data.1215", 405), ("sts/data.2187", 729)])
def test_time_limit_respected_with_lp_on_regular_instance(relative_path, bound):
    # Regular instance: the LP value is n/p, so HiGHS is not called.
    inst = read_instance(BENCHMARKS / relative_path)
    inst.masks  # built before the clock, as in the runner
    begin = time.perf_counter()
    res = run(inst, time_limit=1.0)
    elapsed = time.perf_counter() - begin
    verify(inst, res)
    assert res.timed_out
    assert res.lower_bound == res.extra["lp_bound"] == bound
    assert elapsed < 2.0


@pytest.mark.parametrize("relative_path", ["sts/data.1215", "cyc/scpcyc11.txt"])
def test_search_starts_with_lp_on_regular_instance(relative_path):
    # Before the shortcut, HiGHS took the budget and no node was explored.
    inst = read_instance(BENCHMARKS / relative_path)
    res = run(inst, time_limit=1.0)
    verify(inst, res)
    assert res.nodes > 0


def test_counting_bound_is_the_default_root_bound():
    inst = read_instance(BENCHMARKS / "sts" / "data.1215")
    res = run(inst, time_limit=1.0, use_lp=False)
    verify(inst, res)
    assert res.lower_bound == counting_bound(inst) == 405
    assert res.extra["lp_bound"] is None
    assert res.extra["lp_time"] == 0.0


def test_registry():
    assert METHODS["branch_and_bound_v2"] is branch_and_bound_v2.solve


def _timed(inst, **params):
    begin = time.perf_counter()
    res = run(inst, **params)
    return res, time.perf_counter() - begin


def test_best_time_is_recorded():
    # Greedy is optimal at once (root), the search improves greedy (trap),
    # and the time limit is reached (CLR10): best_time is always set and
    # lies between 0 and the running time.
    cases = [
        (make_instance("toy", 5, [[0, 1, 2], [2, 3], [3, 4], [0, 4], [1]]), {}),
        (make_instance("trap", 6, [[0, 1, 2, 3], [0, 1, 4], [2, 3, 5]]), {"use_lp": False}),
        (read_instance(BENCHMARKS / "clr" / "scpclr10.txt"), {"time_limit": 1.0}),
    ]
    for inst, params in cases:
        res, elapsed = _timed(inst, **params)
        verify(inst, res)
        assert 0 <= res.extra["best_time"] <= elapsed


def test_best_time_marks_the_improvement_over_greedy():
    # On the trap the greedy cover has 3 subsets and the search finds 2.
    # The LP bound is computed after the greedy and before the search, so
    # best_time > lp_time shows that best_time was updated during the search,
    # and not left at the end of the greedy.
    inst = make_instance("trap", 6, [[0, 1, 2, 3], [0, 1, 4], [2, 3, 5]])
    res = run(inst)
    verify(inst, res)
    assert res.size == 2 and res.nodes > 0
    assert res.extra["best_time"] > res.extra["lp_time"] > 0


def test_no_best_time_without_cover():
    inst = make_instance("bad", 3, [[0, 1]])
    res = run(inst)
    assert "best_time" not in res.extra
    assert res.extra["trajectory"] == []


def _check_trajectory(res):
    times = [t for t, _ in res.extra["trajectory"]]
    sizes = [s for _, s in res.extra["trajectory"]]
    assert times == sorted(times)
    assert all(s2 < s1 for s1, s2 in zip(sizes, sizes[1:]))
    assert res.extra["trajectory"][-1] == [res.extra["best_time"], res.size]
    return sizes


def test_trajectory_records_each_improvement():
    # Root (greedy optimal at once), trap (the search improves greedy) and CLR10
    # (stopped by the time limit): the trajectory starts with the greedy cover and
    # ends with the returned cover, found at best_time.
    cases = [
        (make_instance("toy", 5, [[0, 1, 2], [2, 3], [3, 4], [0, 4], [1]]), {}),
        (make_instance("trap", 6, [[0, 1, 2, 3], [0, 1, 4], [2, 3, 5]]), {"use_lp": False}),
        (read_instance(BENCHMARKS / "clr" / "scpclr10.txt"), {"time_limit": 1.0}),
    ]
    for inst, params in cases:
        res = run(inst, **params)
        verify(inst, res)
        sizes = _check_trajectory(res)
        greedy_size = greedy.solve(inst, 10.0, np.random.default_rng(0)).size
        assert sizes[0] == greedy_size


def test_trajectory_on_the_trap():
    # Greedy takes 3 subsets, the search finds 2: two points.
    inst = make_instance("trap", 6, [[0, 1, 2, 3], [0, 1, 4], [2, 3, 5]])
    res = run(inst)
    assert [s for _, s in res.extra["trajectory"]] == [3, 2]


def test_trajectory_does_not_change_the_search():
    # Recording the trajectory must not change the explored tree: the result is
    # the same with or without a list given to the search.
    inst = generate(30, 60, 0.15, seed=4)
    res = run(inst, time_limit=30.0)
    assert not res.timed_out
    assert res.nodes > 0
    start = greedy.solve(inst, 10.0, np.random.default_rng(0))
    root_lb = max(counting_bound(inst), res.extra["lp_bound"] or 0)
    search = branch_and_bound_v2._Search(inst, float("inf"), list(start.selected), root_lb, time.perf_counter(), 0.0)
    search.run()
    assert sorted(search.best) == res.selected
    assert search.nodes == res.nodes
