"""Run a camera example or inspect a verified, archived solution."""

from functools import lru_cache
from pathlib import Path

from setcover.io import read_instance
from setcover.result import Result, verify
from setcover.results import (check_solutions, is_success, read_manifest, read_references,
                              read_runs, read_solutions, usable_cover)
from setcover.runner import run_instance
from setcover.trace import SearchTrace

from .halls import footprint, read_hall
from .replay import build_frames

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results/raw"
HALLS = ("camera_fov_small", "camera_fov_medium", "camera_fov_large", "camera_small", "camera_large")
METHODS = {
    "greedy": "Greedy",
    "greedy_random": "Greedy · random ties",
    "greedy_clean": "Greedy · cleanup",
    "rwls": "RWLS",
    "simulated_annealing": "Simulated annealing",
    "brute_force": "Brute force",
    "dp_bottom_up": "DP · bottom-up",
    "dp_memoized": "DP · memoized",
    "branch_and_bound": "Branch and bound v1",
    "branch_and_bound_v2": "Branch and bound v2",
}
LOCAL_BUDGET = 2
SEED = 1000


@lru_cache(maxsize=1)
def campaign():
    """Choose one predetermined run per method, independently of its outcome."""
    runs = read_runs([RAW / "q5.csv"])
    solutions = read_solutions([RAW / "q5-solutions.jsonl"])
    check_solutions(runs, solutions)
    records = {}
    for run in runs:
        name, method = run["instance"], run["method"]
        if name not in HALLS or method not in METHODS:
            continue
        shuffle = int(method in ("rwls", "simulated_annealing", "greedy_random", "greedy_clean"))
        if run["shuffle"] != shuffle or not usable_cover(run):
            continue
        solution = solutions[run["run_id"]]
        records[name, method] = dict(
            id=run["run_id"], method=method, shuffle=shuffle, size=run["size"],
            time=run["time"], budget=run["time_limit"], proved=is_success(run),
            trajectory=solution.get("trajectory") or [], selected=solution["selected"],
        )
    return records


@lru_cache(maxsize=1)
def catalogue():
    manifest = read_manifest(ROOT / "data/instances/manifest.csv")
    references = read_references(ROOT / "data/reference.csv")
    return {name: (ROOT / manifest[name]["file"], references[name]) for name in HALLS}


@lru_cache(maxsize=len(HALLS))
def instance(name):
    path, _ = catalogue()[name]
    return read_instance(path)


@lru_cache(maxsize=4096)
def camera(name, index):
    plan, mounts, radius, fov = read_hall(name)
    mount = mounts[index]
    item = dict(label=f"C{index + 1}", position=mount[:2], elements=instance(name).sets[index])
    if fov == 360:
        item["radius"] = radius
    else:
        item["outline"] = footprint(mount, radius, fov, plan["stands"])
    return item


def local_run(inst, method):
    # The eight-point example is small enough to show every trial and DP transition.
    exhaustive = method in ("brute_force", "dp_bottom_up", "dp_memoized")
    trace = SearchTrace(first=512 if inst.name == "camera_small" and exhaustive else 12)
    result = run_instance(method, inst, seed=SEED, time_limit=LOCAL_BUDGET, trace=trace)
    if not result["valid"]:
        raise ValueError(result["error"])
    extra = result["extra"]
    run = dict(id=None, method=method, budget=LOCAL_BUDGET, seed=SEED,
               proved=result["status"] == "optimal", timed_out=result["timed_out"],
               time=result["time"], size=None if result["status"] == "none" else result["size"],
               selected=result["selected"], bound=result["lower_bound"], nodes=result["nodes"],
               steps=extra.get("steps"), checked=extra.get("checked"), reason=extra.get("reason"),
               trajectory=extra.get("trajectory", []))
    count = run["steps"] or run["checked"] or run["nodes"] or trace.visits
    run["sampled"] = count > trace.first
    return run, trace.events


def demo(name, method, recorded=False):
    inst = instance(name)
    _, reference = catalogue()[name]
    records = campaign()
    if recorded:
        run, events = records[name, method], []
        verify(inst, Result(run["selected"], run["size"], "optimal" if run["proved"] else "feasible"))
    else:
        run, events = local_run(inst, method)

    frames = build_frames(inst, run, events)
    indices = {j for frame in frames for j in frame["selected"]}
    plan, _, radius, fov = read_hall(name)
    rows = [{k: row[k] for k in ("method", "id", "size", "proved", "time", "shuffle")}
            for (hall, _), row in records.items() if hall == name]
    rows.sort(key=lambda r: (r["size"], not r["proved"], r["time"]))
    return dict(name=name, n=inst.n, m=inst.m, reference=reference.value, kind=reference.kind,
                hall=dict(plan, fov=fov, radius=radius), results=rows, frames=frames,
                cameras={j: camera(name, j) for j in indices}, run=run,
                archived=(name, method) in records)
