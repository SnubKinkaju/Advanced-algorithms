"""Check the read-only camera demonstration against the solvers and archived solutions."""

from itertools import combinations

import pytest

pytest.importorskip("flask")

from interface import demo
from interface.app import app
from interface.demo import HALLS, METHODS, campaign, instance
from interface.halls import ray_length
from setcover.registry import METHODS as REGISTRY
from setcover.runner import run_instance
from setcover.trace import SearchTrace


@pytest.fixture
def client():
    return app.test_client()


def test_camera_only_catalogue(client):
    page = client.get("/")
    assert page.status_code == 200
    assert set(METHODS) == set(REGISTRY) - {"highs", "trivial"}
    assert len(HALLS) == 5
    assert all(name.encode() in page.data for name in HALLS)
    assert b"scpclr10" not in page.data
    assert client.get("/api/demo/scpe1/greedy").status_code == 404
    assert client.post("/api/demo/camera_small/unknown").status_code == 404


@pytest.mark.parametrize("method", ["highs", "trivial"])
def test_reference_methods_are_excluded_from_demo(client, method):
    assert f'value="{method}"'.encode() not in client.get("/").data
    url = f"/api/demo/camera_small/{method}"
    assert client.get(url).status_code == 404
    assert client.get(url + "?recorded=1").status_code == 404


def check_replay(data):
    inst = instance(data["name"])
    assert len(data["hall"]["points"]) == inst.n
    for key, camera in data["cameras"].items():
        assert list(inst.sets[int(key)]) == camera["elements"]
        if data["hall"]["fov"] == 360:
            assert camera["radius"] == 3
        else:
            assert camera["outline"][0] == camera["position"]
    previous = set()
    for frame in data["frames"]:
        assert len(frame["selected"]) == len(set(frame["selected"]))
        covered = {e for j in frame["selected"] for e in data["cameras"][str(j)]["elements"]}
        assert len(covered) == frame["covered"]
        assert frame["gained"] == len(covered - previous)
        assert frame["lost"] == len(previous - covered)
        previous = covered
    run = data["run"]
    if run["size"] is not None:
        assert data["frames"][-1]["action"] == "result"
        assert data["frames"][-1]["selected"] == run["selected"]
        assert run["size"] == len(run["selected"])
        assert previous == set(range(inst.n))
    else:
        assert data["frames"][-1]["action"] == "stopped"
        assert not run["proved"]


@pytest.mark.parametrize("method", METHODS)
def test_all_methods_have_a_walkthrough(client, method, monkeypatch):
    if method in ("rwls", "simulated_annealing"):
        monkeypatch.setattr(demo, "LOCAL_BUDGET", .1)
    data = client.get(f"/api/demo/camera_small/{method}").get_json()
    assert data["run"]["id"] is None
    assert data["run"]["size"] is not None
    assert len(data["frames"]) >= 4
    check_replay(data)
    actions = {f["action"] for f in data["frames"]}
    if method.startswith("dp_"):
        assert "rebuild" in actions
    if method.startswith("branch_and_bound"):
        assert "bound" in actions
    if method == "greedy_clean":
        assert "cleanup" in actions


@pytest.mark.parametrize("name", HALLS)
def test_greedy_adds_one_camera_per_step(client, name):
    data = client.get(f"/api/demo/{name}/greedy").get_json()
    check_replay(data)
    for i, step in enumerate(data["frames"][:-1], 1):
        assert step["selected"] == data["run"]["selected"][:i]
        assert step["gain"] == step["gained"] > 0
        assert step["lost"] == 0


@pytest.mark.parametrize("name", HALLS)
def test_archived_covers_in_original_file_order(client, name):
    for hall, method in campaign():
        if hall != name:
            continue
        data = client.get(f"/api/demo/{hall}/{method}?recorded=1").get_json()
        assert data["run"]["id"]
        assert all(f["action"] == "verify" for f in data["frames"][:-1])
        check_replay(data)


def test_brute_force_replays_the_actual_combinations(client):
    data = client.get("/api/demo/camera_small/brute_force").get_json()
    trials = [f["selected"] for f in data["frames"] if f["action"] == "trial"]
    ordered = [list(c) for k in range(4) for c in combinations(range(6), k)]
    assert trials == ordered[:data["run"]["checked"]]
    assert trials[-1] == data["run"]["selected"]
    assert data["run"]["proved"] and data["run"]["size"] == 3


@pytest.mark.parametrize("method", ["rwls", "simulated_annealing"])
def test_search_snapshots_preserve_solver_choices(method):
    inst = instance("camera_fov_small")
    trace = SearchTrace(first=100)
    actual = run_instance(method, inst, 1000, 5, max_steps=100, trace=trace)
    original = run_instance(method, inst, 1000, 5, max_steps=100)
    assert actual["params"] == original["params"]
    assert actual["selected"] == original["selected"]
    assert actual["extra"]["steps"] == original["extra"]["steps"]
    events = trace.events
    assert events[0]["action"] == "initial"
    assert len(events[0]["selected"]) == actual["extra"]["trajectory"][0][1]
    if method == "rwls":
        assert events[1]["action"] == "remove"
        for e in events:
            if e["action"] == "swap":
                assert e["added"] in e["selected"]
                assert e["target"] in inst.sets[e["added"]]
    else:
        for last, event in zip(events, events[1:]):
            if event["action"] == "reject":
                assert set(last["selected"]) == set(event["selected"])
            else:
                assert len(event["selected"]) - len(last["selected"]) == event["delta"]
            assert event["temperature"] > 0


@pytest.mark.parametrize("method", ["dp_bottom_up", "dp_memoized", "brute_force"])
def test_limits_do_not_create_a_fake_solution(client, method, monkeypatch):
    monkeypatch.setattr(demo, "LOCAL_BUDGET", .05)
    data = client.get(f"/api/demo/camera_fov_large/{method}").get_json()
    check_replay(data)
    assert data["run"]["size"] is None
    if method == "brute_force":
        assert data["run"]["timed_out"] and data["run"]["checked"] > 0
    else:
        assert data["run"]["reason"] == "too_large"


def test_reference_and_proof_are_distinct(client):
    small = client.get("/api/demo/camera_fov_small/rwls?recorded=1").get_json()
    assert small["reference"] == small["run"]["size"] == 8
    assert small["kind"] == "optimal" and not small["run"]["proved"]
    assert any(r["proved"] and r["size"] == 8 for r in small["results"])
    large = client.get("/api/demo/camera_fov_large/greedy").get_json()
    assert large["kind"] == "best_known" and large["reference"] == 20


def test_local_run_leaves_campaign_unchanged(client):
    url = "/api/demo/camera_small/branch_and_bound_v2"
    before = client.get(url + "?recorded=1").get_json()
    local = client.post(url).get_json()
    assert local["run"]["id"] is None
    assert local["run"]["size"] == 3
    assert before["run"]["id"]
    assert before["results"] == local["results"]
    assert before == client.get(url + "?recorded=1").get_json()


def test_visible_area_stops_at_first_stand():
    stands = [(5, 0, 6, 2), (2, 0, 3, 2)]
    assert ray_length(0, 1, 1, 0, 12, stands) == 2
    assert ray_length(8, 1, -1, 0, 12, stands) == 2
    assert ray_length(2.5, 5, 0, -1, 12, stands) == 3
    assert ray_length(0, 3, 1, 0, 12, stands) == 12
