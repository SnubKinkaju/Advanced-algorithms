"""Tests of the composition of the end-to-end trial (campaign/trial.py), built from the committed plans.

The trial itself runs for a few minutes and is launched by hand: python -m campaign.trial.
"""

from pathlib import Path

import pytest

from campaign import trial
from setcover.results import method_kind, read_manifest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def built():
    manifest = read_manifest(ROOT / "data/instances/manifest.csv")
    return manifest, trial.trial_plans(manifest)


def test_every_plan_and_every_method_of_each_plan_is_in_the_trial(built):
    manifest, plans = built
    assert set(plans) == {"reference", *trial.EXPERIMENT_PLANS}
    for name, rows in plans.items():
        committed = {r["method"] for r in trial.read_plan(name)}
        assert {r["method"] for r in rows} == committed, name


def test_rows_come_from_the_plans_with_their_budget_capped(built):
    manifest, plans = built
    for name, rows in plans.items():
        committed = {(r["method"], r["instance"], r["shuffle"]): float(r["time_limit"]) for r in trial.read_plan(name)}
        for r in rows:
            key = (r["method"], r["instance"], r["shuffle"])
            assert key in committed, (name, key)
            assert float(r["time_limit"]) <= committed[key]
            assert int(r["seed"]) == 1000 + int(r["shuffle"])
        assert len({(r["method"], r["instance"], r["shuffle"]) for r in rows}) == len(rows), name


def test_reference_rows_cover_every_benchmark_and_hall_and_one_z_best(built):
    manifest, plans = built
    rows = plans["reference"]
    targets = {r["instance"] for r in trial.read_plan("reference")
               if manifest[r["instance"]]["group"] in ("benchmark", "camera")}
    assert {r["instance"] for r in rows if manifest[r["instance"]]["group"] != "q3c"} == targets
    assert sum(manifest[r["instance"]]["group"] == "q3c" for r in rows) == 1
    for r in rows:
        assert float(r["time_limit"]) == trial.REFERENCE_CAPS[r["method"]]
    assert all(r["shuffle"] == "11" for r in rows if r["method"] == "rwls")


def test_other_budgets_are_at_most_two_seconds(built):
    manifest, plans = built
    for name in trial.EXPERIMENT_PLANS:
        assert all(float(r["time_limit"]) <= trial.CAP for r in plans[name]), name


def test_the_chain_of_brute_force_is_sorted_by_size(built):
    manifest, plans = built
    chain = [r for r in plans["q1a"] if r["method"] == "brute_force" and float(r["time_limit"]) == 0.01]
    sizes = [manifest[r["instance"]]["n"] for r in chain]
    assert sizes == sorted(sizes) and sorted(set(sizes)) == list(trial.CHAIN["sizes"])
    assert all(sizes.count(n) == trial.CHAIN["per_size"] for n in set(sizes))
    assert all(manifest[r["instance"]]["p"] == 0.1 for r in chain)
    for name in ("q1a", "q1b", "q1c"):
        n = [manifest[r["instance"]]["n"] for r in plans[name]]
        assert n == sorted(n), "the rule for larger sizes needs the plan sorted by size"


def test_q2_has_a_shuffled_run_and_q5_the_exact_methods_on_a_larger_hall(built):
    manifest, plans = built
    assert any(r["shuffle"] != "0" for r in plans["q2"])
    fov = [r for r in plans["q5"] if r["instance"] == "camera_fov_small"]
    assert fov and all(method_kind(r["method"]) == "exact" for r in fov)


def test_written_plans_are_read_by_the_campaign_script(built, tmp_path):
    from campaign.run import load_plan

    manifest, plans = built
    paths = trial.write_plans(plans, tmp_path)
    for name, path in paths.items():
        rows = load_plan(path, manifest)
        assert len(rows) == len(plans[name])
        assert rows[0].run_id == f"{name}-00001"
