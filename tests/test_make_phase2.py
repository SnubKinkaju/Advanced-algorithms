import json

import pytest

from campaign import make_phase2 as mp
from campaign.make_plan import ORDER_SEED
from setcover.results import Reference

BUDGETS = {"heuristics_small_generated": 5, "q4": 10, "highs_reference": 300, "rwls_z_best": 60}


@pytest.fixture
def world():
    manifest = {"a1": {"group": "q1a"}, "a2": {"group": "q1a"}, "b1": {"group": "q1b"},
                "c1": {"group": "q3c"}, "x1": {"group": "q4-extra"}, "x2": {"group": "q4-extra"},
                "e1": {"group": "benchmark"}}
    refs = {"a1": Reference(5, "optimal", 4), "a2": Reference(9, "best_known", 7),
            "b1": Reference(3, "optimal", 3), "c1": Reference(40, "best_known", 30),
            "e1": Reference(5, "optimal", 4)}
    return manifest, refs


def keys(rows):
    return sorted((r["experiment"], r["method"], r["instance"], r["shuffle"], r["time_limit"]) for r in rows)


def test_stage_a(world):
    manifest, refs = world
    plans = mp.stage_a(manifest, refs, [], BUDGETS)
    assert keys(plans["q3b"]) == sorted(("Q3-B", m, n, 0, 5) for n in ("a1", "b1") for m in mp.Q3B_METHODS)
    assert keys(plans["q4-extra"]) == sorted(("Q4", m, n, 0, 10) for n in ("x1", "x2") for m in mp.Q4_METHODS)
    assert keys(plans["reference-q1"]) == [("reference", "highs", "a2", 0, 300)]


def bnb(name, status, rid):
    return {"run_id": rid, "experiment": "Q4", "method": "branch_and_bound_v2", "instance": name,
            "run_status": "ok", "status": status, "time": 3.0, "time_limit": 10.0}


@pytest.fixture
def planned_q3b(tmp_path, monkeypatch):
    monkeypatch.setattr(mp, "PLANS", tmp_path)
    (tmp_path / "q3b.csv").write_text("experiment,method,instance,shuffle,seed,time_limit\n"
                                      "Q3-B,rwls,a1,0,1000,5\nQ3-B,rwls,b1,0,1000,5\n")
    return tmp_path


def test_stage_b(world, planned_q3b):
    manifest, refs = world
    refs["a2"] = Reference(8, "optimal", 7)
    rows = [bnb("x1", "optimal", "q4extra-00001"), bnb("x2", "feasible", "q4extra-00002"),
            {**bnb("x1", "feasible", "q4extra-00003"), "method": "rwls"}]
    plans = mp.stage_b(manifest, refs, rows, BUDGETS)
    assert keys(plans["reference-q4"]) == [("reference", "highs", "x2", 0, 300)]
    assert keys(plans["q3b-b"]) == sorted(("Q3-B", m, "a2", 0, 5) for m in mp.Q3B_METHODS)


def test_stage_b_counts_an_overrun_as_a_failure(world, planned_q3b):
    manifest, refs = world
    rows = [bnb("x1", "optimal", "q4extra-00001"), {**bnb("x2", "optimal", "q4extra-00002"), "time": 11.5}]
    assert keys(mp.stage_b(manifest, refs, rows, BUDGETS)["reference-q4"]) == [("reference", "highs", "x2", 0, 300)]


def test_stage_b_needs_one_run_of_branch_and_bound_per_instance(world, planned_q3b):
    manifest, refs = world
    with pytest.raises(SystemExit, match="x2: 0 run"):
        mp.stage_b(manifest, refs, [bnb("x1", "optimal", "q4extra-00001")], BUDGETS)


def test_stage_c(world):
    manifest, refs = world
    plans = mp.stage_c(manifest, refs, [], BUDGETS)
    assert keys(plans["reference-zbest"]) == [("reference", "rwls", n, 11, 60) for n in ("a2", "x1", "x2")]


def row(experiment, method, instance, shuffle=0):
    return {"experiment": experiment, "method": method, "instance": instance, "shuffle": shuffle,
            "seed": 1000 + shuffle, "time_limit": 5}


@pytest.mark.parametrize("rows, message", [
    ([row("Q3-B", "rwls", "a1"), row("Q3-B", "rwls", "a1")], "twice"),
    ([row("Q3-B", "rwls", "zz")], "unknown"),
    ([row("Q3-B", "rwls", "a1", shuffle=1)], "shuffle"),
    ([row("reference", "rwls", "a2", shuffle=0)], "shuffle"),
    ([{**row("Q3-B", "rwls", "a1"), "seed": 1001}], "seed"),
    ([row("Q3-B", "greedy_clean", "a1")], "already in q3b.csv"),
])
def test_check_plan_refuses(world, tmp_path, monkeypatch, rows, message):
    manifest, _ = world
    monkeypatch.setattr(mp, "PLANS", tmp_path)
    (tmp_path / "q3b.csv").write_text("experiment,method,instance,shuffle,seed,time_limit\n"
                                      "Q3-B,greedy_clean,a1,0,1000,5\n")
    with pytest.raises(SystemExit, match=message):
        mp.check_plan("new", rows, manifest)


def test_check_plan_accepts_a_run_for_z_best(world, tmp_path, monkeypatch):
    manifest, _ = world
    monkeypatch.setattr(mp, "PLANS", tmp_path)
    mp.check_plan("reference-zbest", [row("reference", "rwls", "a2", shuffle=11)], manifest)


def test_previous_stage_must_be_complete(tmp_path, monkeypatch):
    manifest = {"a1": {"group": "q1a", "n": 10, "m": 20, "p": 0.1}}
    monkeypatch.setattr(mp, "PLANS", tmp_path)
    header = "experiment,method,instance,shuffle,seed,time_limit\n"
    (tmp_path / "q3b.csv").write_text(header + "Q3-B,rwls,a1,0,1000,5\nQ3-B,greedy_clean,a1,0,1000,5\n")
    (tmp_path / "q4-extra.csv").write_text(header + "Q4,rwls,a1,0,1000,10\n")
    done = [{"run_id": "q3b-00001"}, {"run_id": "q4extra-00001"}]
    with pytest.raises(SystemExit, match="q3b-00002"):
        mp.check_previous_stages("b", manifest, done)
    mp.check_previous_stages("b", manifest, done + [{"run_id": "q3b-00002"}])
    with pytest.raises(SystemExit, match="reference-q4.csv|stage b"):
        (tmp_path / "reference-q4.csv").write_text(header + "reference,highs,a1,0,1000,300\n")
        mp.check_previous_stages("c", manifest, done + [{"run_id": "q3b-00002"}])


def test_missing_required_plan_of_an_earlier_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(mp, "PLANS", tmp_path)
    with pytest.raises(SystemExit, match="q3b.csv is missing"):
        mp.check_previous_stages("b", {}, [])


def test_seeds_differ_from_phase_one():
    assert not set(mp.SEEDS.values()) & set(ORDER_SEED.values())
    assert set(mp.SEEDS) == {p for plans in mp.STAGES.values() for p in plans}


def test_budget_keys_exist():
    budgets = json.loads(mp.BUDGETS.read_text())
    assert set(BUDGETS) <= set(budgets)
    assert {k: budgets[k] for k in BUDGETS} == BUDGETS
