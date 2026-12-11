"""Tests of the plans of the pilot (campaign/make_pilot.py)."""

import csv
from pathlib import Path

from campaign import make_pilot
from campaign.run import load_plan
from setcover.results import method_kind, read_manifest

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "campaign/plans/pilot"


def committed(name):
    return {(r["method"], r["instance"], r["shuffle"]): r for r in make_pilot.read_plan(name)}


def test_committed_pilot_plans_match_a_new_build():
    make_pilot.main(["--check"])


def test_every_pilot_row_is_a_row_of_the_campaign_with_its_real_budget():
    for path in sorted(PILOT.glob("*.csv")):
        rows = list(csv.DictReader(path.open()))
        source = committed(make_pilot.source_plan(path.stem))
        assert rows, path.name
        for r in rows:
            original = source[(r["method"], r["instance"], r["shuffle"])]
            assert r == {c: original[c] for c in make_pilot.COLUMNS}, (path.name, r)


def test_every_experiment_and_every_method_is_in_the_pilot():
    assert sorted(p.stem for p in PILOT.glob("*.csv")) == sorted(make_pilot.ORDER)
    assert {make_pilot.source_plan(n) for n in make_pilot.ORDER} == {
        "q1a", "q1b", "q1c", "q2", "q3c", "q4", "q5", "reference"}
    q1 = {r["method"] for name in ("q1a", "q1b", "q1c") for r in make_pilot.read_plan(name, PILOT)}
    assert {m for m in q1 if method_kind(m) == "exact"} == {
        "brute_force", "dp_bottom_up", "dp_memoized", "branch_and_bound", "branch_and_bound_v2"}
    heuristics = {r["method"] for name in ("q2", "q3c") for r in make_pilot.read_plan(name, PILOT)}
    assert heuristics == {"greedy", "greedy_clean", "greedy_random", "rwls", "simulated_annealing"}


def test_the_longest_run_of_the_campaign_is_in_the_pilot():
    q1c = make_pilot.read_plan("q1c", PILOT)
    assert any(r["method"] == "brute_force" and r["instance"] == "sts27" and r["time_limit"] == "600" for r in q1c)


def test_the_pilot_keeps_the_machine_busy_about_one_hour():
    # RWLS and simulated annealing always use their whole budget: they give a lower bound.
    rows = [r for path in PILOT.glob("*.csv") for r in csv.DictReader(path.open())]
    always_full = sum(float(r["time_limit"]) for r in rows if r["method"] in ("rwls", "simulated_annealing"))
    every_budget = sum(float(r["time_limit"]) for r in rows)
    assert always_full >= 50 * 60
    assert every_budget <= 90 * 60


def test_pilot_plans_load_in_the_campaign_script():
    manifest = read_manifest(ROOT / "data/instances/manifest.csv")
    for path in sorted(PILOT.glob("*.csv")):
        rows = load_plan(path, manifest)
        assert rows[0].run_id == f"{path.stem.replace('-', '')}-00001"


def test_exploratory_runs_are_in_the_plans_of_q1():
    for (name, method, instance) in make_pilot.EXPLORATORY:
        rows = make_pilot.read_plan(name, PILOT)
        assert any(r["method"] == method and r["instance"] == instance for r in rows)


def test_the_runs_of_z_best_are_split_so_that_the_calibration_comes_often():
    sizes = [len(make_pilot.read_plan(f"reference-{k}", PILOT)) for k in range(1, make_pilot.Z_BEST_PLANS + 1)]
    assert sizes == [10] * 5
    positions = [make_pilot.ORDER.index(f"reference-{k}") for k in range(1, 6)]
    assert all(b - a >= 2 for a, b in zip(positions, positions[1:])), "other plans sit between them"
