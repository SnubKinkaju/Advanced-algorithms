import json

import pytest

from campaign import make_plan as mp
from setcover.results import read_manifest


@pytest.fixture(scope="module")
def plans():
    manifest = read_manifest(mp.MANIFEST)
    budgets = json.loads(mp.BUDGETS.read_text())
    return manifest, mp.build(manifest, budgets)


def test_numbers_of_runs_follow_the_protocol(plans):
    _, built = plans
    assert {e: len(runs) for e, runs in built.items()} == mp.EXPECTED


def test_sizes_increase_in_q1a_and_q1b(plans):
    manifest, built = plans
    for experiment in ("Q1-A", "Q1-B"):
        sizes = [manifest[r["instance"]]["n"] for r in built[experiment]]
        assert sizes == sorted(sizes)


def test_dp_bottom_up_only_up_to_twenty_elements(plans):
    manifest, built = plans
    generated = [r for e in ("Q1-A", "Q1-B") for r in built[e] if r["method"] == "dp_bottom_up"]
    assert generated and all(manifest[r["instance"]]["n"] <= mp.DP_LIMIT for r in generated)
    assert {r["instance"] for r in built["Q1-C"] if r["method"] == "dp_bottom_up"} == {"sts9", "sts27"}


def test_seeds_and_budgets(plans):
    _, built = plans
    for runs in built.values():
        assert all(r["seed"] == 1000 + r["shuffle"] for r in runs)
    q2 = {(r["instance"], r["time_limit"]) for r in built["Q2"]}
    assert ("scpcyc09", 60) in q2 and ("scpcyc08", 10) in q2


def test_every_budget_key_is_used_except_calibration():
    budgets = json.loads(mp.BUDGETS.read_text())
    source = open(mp.__file__).read()
    assert [k for k in budgets if f'"{k}"' not in source] == ["calibration"]


def test_check_plan_refuses_a_duplicate_run(plans):
    manifest, built = plans
    runs = built["Q3-C"][:-1] + built["Q3-C"][:1]
    with pytest.raises(SystemExit, match="twice"):
        mp.check_plan("Q3-C", runs, manifest)


def test_check_plan_refuses_a_shuffled_generated_instance(plans):
    manifest, built = plans
    runs = [dict(r) for r in built["Q3-C"]]
    runs[0].update(shuffle=1, seed=1001)
    with pytest.raises(SystemExit, match="shuffled"):
        mp.check_plan("Q3-C", runs, manifest)


def test_committed_plans_match_a_new_build(monkeypatch):
    monkeypatch.setattr("sys.argv", ["make_plan", "--check"])
    mp.main()


def test_runs_for_z_best_use_a_shuffle_no_experiment_uses(plans):
    _, built = plans
    z_best = [r for r in built["reference"] if r["method"] == "rwls"]
    assert z_best and {(r["shuffle"], r["seed"]) for r in z_best} == {(11, 1011)}
    others = [r for e, runs in built.items() if e != "reference" for r in runs]
    assert all(r["shuffle"] != mp.Z_BEST_SHUFFLE for r in others)
