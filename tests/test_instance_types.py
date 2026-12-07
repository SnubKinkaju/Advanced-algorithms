"""Tests for Q3 instance properties analysis."""

import pytest

from setcover.results import Reference

from analysis.instance_types import (
    success_rates,
    optimal_size,
    analyse_q3a,
    q3c_factors,
    analyse_q3c,
)


def exact_run(**changes):
    """Create an exact method run for analysis tests."""

    run = {
        "method": "dp_bottom_up",
        "instance": "instance_1",
        "family": "generated",
        "n": 10,
        "m": 20,
        "p": 0.1,
        "shuffle": 0,
        "run_status": "ok",
        "status": "optimal",
        "time": 1.0,
        "time_limit": 30.0,
        "size": 5,
        "valid": True,
    }

    run.update(changes)
    return run


def heuristic_run(**changes):
    """Create a heuristic run for analysis tests."""

    run = {
        "method": "rwls",
        "instance": "instance_1",
        "family": "generated",
        "n": 500,
        "m": 1000,
        "p": 0.02,
        "shuffle": 0,
        "run_status": "ok",
        "status": "feasible",
        "time": 10.0,
        "time_limit": 10.0,
        "size": 25,
        "valid": True,
    }

    run.update(changes)
    return run


def test_success_rate():
    runs = [
        exact_run(),
        exact_run(status="feasible"),
    ]

    rows = success_rates(runs, lambda r: r["n"])

    assert rows[0]["total"] == 2
    assert rows[0]["successes"] == 1
    assert rows[0]["success_rate"] == 0.5


def test_not_run_excluded():
    runs = [
        exact_run(),
        exact_run(run_status="not_run"),
    ]

    rows = success_rates(runs, lambda r: r["n"])

    assert rows[0]["total"] == 1
    assert rows[0]["success_rate"] == 1.0


def test_exact_overrun():
    runs = [
        exact_run(time=32.0),
    ]

    rows = success_rates(runs, lambda r: r["n"])

    assert rows[0]["success_rate"] == 0.0


def test_proved_optimum():
    refs = {
        "instance_1": Reference(5, "optimal", 4)
    }

    assert optimal_size(exact_run(), refs) == 5


def test_best_known_is_not_optimal():
    refs = {
        "instance_1": Reference(5, "best_known", 4)
    }

    assert optimal_size(exact_run(), refs) is None


def test_missing_optimum():
    assert optimal_size(exact_run(), {}) is None


def test_q3a_original_order():
    runs = [
        exact_run(shuffle=0),
        exact_run(shuffle=1, status="feasible"),
    ]

    rows = analyse_q3a(runs, {})

    assert len(rows) == 3

    for row in rows:
        assert row["success_rate"] == 1.0


def test_q3c_central_configuration():
    factors = q3c_factors(heuristic_run())

    assert set(factors) == {
        ("n", 500),
        ("ratio", 2),
        ("p", 0.02),
    }


def test_q3c_size_configuration():
    run = heuristic_run(n=200, m=400, p=0.05)

    assert q3c_factors(run) == [("n", 200)]


def test_q3c_missing_reference():
    assert analyse_q3c([heuristic_run()], {}) == []


def test_q3c_overrun():
    runs = [heuristic_run(time=12.0)]

    refs = {
        "instance_1": Reference(20, "best_known", 10)
    }

    assert analyse_q3c(runs, refs) == []


def test_q3c_quartiles():
    runs = [
        heuristic_run(instance=f"instance_{i}", size=size)
        for i, size in enumerate([20, 22, 24, 26, 28])
    ]

    refs = {
        f"instance_{i}": Reference(20, "best_known", 10)
        for i in range(5)
    }

    rows = analyse_q3c(runs, refs)

    row = next(
        r for r in rows
        if r["factor"] == "n"
        and r["measure"] == "gap"
    )

    assert row["total"] == 5
    assert row["median"] == pytest.approx(0.2)
    assert row["q1"] == pytest.approx(0.1)
    assert row["q3"] == pytest.approx(0.3)