"""Tests of campaign/run.py.

Runs use tiny instances and small values of the delays of the protocol, so that a stopped
run costs about 1 s instead of 60 s. The defaults are checked separately. Faults come from
methods replaced in the run process through a file named by CAMPAIGN_TEST_METHODS.
"""

import csv
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from campaign import run as campaign
from campaign.run import CampaignStop, PlanRow, Settings
from setcover.generator import generate
from setcover.instance import make_instance, shuffle_instance
from setcover.io import write_orlib
from setcover.registry import METHODS
from setcover.results import (FEATURE_COLUMNS, check_covers, check_solutions, read_features, read_manifest,
                              read_runs, read_solutions)
from setcover.runner import run_instance

ROOT = Path(__file__).resolve().parents[1]
PLAN_HEADER = "experiment,method,instance,shuffle,seed,time_limit\n"
MANIFEST_HEADER = "instance,file,family,group,block,n,m,p,seed,density\n"


def write_instances(folder: Path, specs) -> Path:
    """specs: (instance, family, group). Returns the path of a manifest of these instances."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = [MANIFEST_HEADER]
    for inst, family, group in specs:
        path = folder / f"{inst.name}.txt"
        write_orlib(inst, path)
        generated = family == "generated"
        p = inst.name.split("_p")[1].split("_")[0] if generated else ""
        seed = inst.name.split("_s")[-1] if generated else ""
        block = f"{group}_n{inst.n}_m{inst.m}_p{p}" if generated else family
        lines.append(f"{inst.name},{path},{family},{group},{block},{inst.n},{inst.m},{p},{seed},{inst.density}\n")
    manifest = folder / "manifest.csv"
    manifest.write_text("".join(lines))
    return manifest


SMALL = generate(n=12, m=24, p=0.25, seed=1)
OTHER = generate(n=12, m=24, p=0.25, seed=2)
TOY = make_instance("toy", 4, [[0, 1], [1, 2], [2, 3], [3]])


@pytest.fixture
def world(tmp_path):
    """A manifest of tiny instances, and settings that run fast."""
    manifest = write_instances(tmp_path / "instances", [(SMALL, "generated", "q1a"),
                                                         (OTHER, "generated", "q1a"),
                                                         (TOY, "e", "benchmark")])
    settings = Settings(output=tmp_path / "out", pilot=True, manifest=manifest, kill_margin=1.0,
                        start_timeout=30.0, calibration_runs=(("greedy", SMALL.name),),
                        calibration_repeats=1, calibration_budget=1.0, calibration_threshold=1000.0,
                        log_echo=False)
    return tmp_path, settings


def write_plan(path: Path, rows) -> Path:
    """rows: (experiment, method, instance, shuffle, time_limit)."""
    path.write_text(PLAN_HEADER + "".join(f"{e},{m},{i},{k},{1000 + k},{t}\n" for e, m, i, k, t in rows))
    return path


def write_fakes(folder: Path, body: str) -> Path:
    path = folder / "fakes.py"
    path.write_text("import os, time\nfrom setcover.result import Result\n" + textwrap.dedent(body))
    return path


def rows_of(settings: Settings, name: str) -> list[dict]:
    path = settings.output / f"{name}.csv"
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def events(settings: Settings, kind: str) -> list[dict]:
    return [e for e in campaign.read_log(settings.output) if e["event"] == kind]


def read_back(settings: Settings, manifest_path: Path) -> list[dict]:
    """Every file of the folder through the shared reader, as an analysis script would."""
    runs = read_runs(sorted(settings.output.glob("*.csv")))
    solutions = read_solutions(sorted(settings.output.glob("*-solutions.jsonl")))
    check_solutions(runs, solutions)
    manifest = read_manifest(manifest_path)
    check_covers(runs, solutions, {k: v["file"] for k, v in manifest.items()})
    return runs


# Values of the protocol

def test_defaults_follow_the_protocol():
    settings = Settings(output=Path("unused"))
    assert settings.kill_margin == 60.0
    assert settings.start_timeout == 120.0
    assert settings.calibration_every == 100
    assert settings.calibration_repeats == 3
    assert settings.calibration_threshold == 0.10
    assert settings.calibration_runs == (("greedy", "scpcyc11"), ("branch_and_bound_v2", "scpe1"))
    assert json.loads((ROOT / "campaign/budgets.json").read_text())["calibration"] == 60
    assert campaign.MB == 2 ** 20


def test_output_names():
    assert campaign.output_name("Q1-A") == "q1a"
    assert campaign.output_name("Q3-C") == "q3c"
    assert campaign.output_name("reference") == "reference"
    assert campaign.plan_prefix(Path("q4-extra.csv")) == "q4extra"


# Plans (R1, R4)

def test_run_ids_of_the_committed_plans_are_unique_and_stable():
    manifest = read_manifest(ROOT / "data/instances/manifest.csv")
    paths = sorted((ROOT / "campaign/plans").glob("*.csv"))
    first = [r.run_id for p in paths for r in campaign.load_plan(p, manifest)]
    again = [r.run_id for p in paths for r in campaign.load_plan(p, manifest)]
    assert first == again
    assert len(first) == len(set(first)) == 6205
    assert campaign.load_plan(ROOT / "campaign/plans/q1a.csv", manifest)[41].run_id == "q1a-00042"


@pytest.mark.parametrize("bad, message", [
    ("Q1-A,does_not_exist,{i},0,1000,30\n", "unknown method"),
    ("Q1-A,greedy,{i},1,1000,30\n", "seed"),
    ("Q1-A,greedy,{i},-1,999,30\n", "seed"),
    ("Q1-A,greedy,nowhere,0,1000,30\n", "not in the manifest"),
    ("Q2,greedy,{i},0,1000,30\n", "one experiment"),
    ("Q1-A,greedy,{i},0,1000,0\n", "not positive"),
])
def test_wrong_plans_are_refused_before_any_run(world, bad, message):
    tmp_path, settings = world
    path = tmp_path / "q1a.csv"
    path.write_text(PLAN_HEADER + f"Q1-A,greedy,{SMALL.name},0,1000,30\n" + bad.format(i=SMALL.name))
    with pytest.raises(CampaignStop, match=message):
        campaign.load_plan(path, read_manifest(settings.manifest))


def test_a_plan_of_calibration_or_other_columns_is_refused(world):
    tmp_path, settings = world
    manifest = read_manifest(settings.manifest)
    path = tmp_path / "x.csv"
    path.write_text(PLAN_HEADER + f"calibration,greedy,{SMALL.name},0,1000,30\n")
    with pytest.raises(CampaignStop, match="unknown experiment"):
        campaign.load_plan(path, manifest)
    path.write_text("experiment,method,instance,seed,shuffle,time_limit\n")
    with pytest.raises(CampaignStop, match="columns"):
        campaign.load_plan(path, manifest)


# Runs end to end (R2, R3, R5, R6, R11 to R14, R22, R23, R26, R27, R29)

def test_every_method_end_to_end(world):
    tmp_path, settings = world
    big = generate(n=24, m=48, p=0.2, seed=3)
    manifest = write_instances(tmp_path / "instances2", [(SMALL, "generated", "q1a"), (big, "generated", "q1a"),
                                                         (TOY, "e", "benchmark")])
    settings.manifest = manifest
    rows = [("Q2", method, SMALL.name, 0, 1) for method in sorted(METHODS)]
    rows += [("Q2", "dp_bottom_up", big.name, 0, 1), ("Q2", "brute_force", TOY.name, 2, 1)]
    first = write_plan(tmp_path / "q2.csv", rows[:7])
    second = write_plan(tmp_path / "q2-extra.csv", rows[7:])
    campaign.run_plans([first, second], settings, "abc1234")

    runs = read_back(settings, manifest)
    q2 = [r for r in runs if r["experiment"] == "Q2"]
    assert [r["run_id"] for r in q2] == [f"q2-{i:05d}" for i in range(1, 8)] + \
        [f"q2extra-{i:05d}" for i in range(1, len(rows) - 6)]
    assert not (settings.output / "q2extra.csv").exists()
    for run, (experiment, method, instance, shuffle, budget) in zip(q2, rows):
        assert (run["experiment"], run["method"], run["instance"], run["shuffle"], run["seed"], run["time_limit"]) \
            == (experiment, method, instance, shuffle, 1000 + shuffle, budget)
        assert run["run_status"] == "ok" and run["valid"] and run["commit"] == "abc1234"
        assert run["setup_time"] >= 0 and run["peak_memory_mb"] >= run["base_memory_mb"] > 0
    by_method = {r["method"]: r for r in q2 if r["instance"] == SMALL.name}
    assert by_method["greedy"]["family"] == "generated" and by_method["greedy"]["p"] == 0.25
    assert by_method["branch_and_bound"]["lp_time"] is not None
    assert by_method["branch_and_bound_v2"]["lp_time"] is not None
    assert by_method["brute_force"]["nodes"] is not None
    assert by_method["rwls"]["best_time"] is not None
    too_large = [r for r in q2 if r["method"] == "dp_bottom_up" and r["instance"] == big.name][0]
    assert too_large["status"] == "none" and too_large["size"] is None and too_large["stop_reason"] == "too_large"
    toy = [r for r in q2 if r["instance"] == TOY.name][0]
    assert toy["family"] == "e" and toy["p"] is None and toy["shuffle"] == 2
    solutions = read_solutions([settings.output / "q2-solutions.jsonl"])
    assert solutions[too_large["run_id"]] == {"selected": [], "trajectory": None}
    assert solutions[by_method["rwls"]["run_id"]]["trajectory"]


def test_a_shuffled_run_is_written_in_the_file_order(world):
    tmp_path, settings = world
    plan = write_plan(tmp_path / "q2.csv", [("Q2", "greedy", SMALL.name, 3, 1)])
    campaign.run_plans([plan], settings, "abc1234")
    shuffled, perm = shuffle_instance(SMALL, 3)
    expected = [perm[j] for j in run_instance("greedy", shuffled, 1003, 1.0)["selected"]]
    assert read_solutions([settings.output / "q2-solutions.jsonl"])["q2-00001"]["selected"] == expected


def test_each_run_has_its_own_process_and_the_same_seed_gives_the_same_cover(world):
    tmp_path, settings = world
    pids = tmp_path / "pids.txt"
    settings.test_methods = write_fakes(tmp_path, f"""
        import numpy as np
        from setcover.methods import greedy
        def recorded(inst, time_limit, rng):
            with open({str(pids)!r}, "a") as f:
                f.write(f"{{os.getpid()}}\\n")
            return greedy.solve(inst, time_limit, rng, random_ties=True)
        METHODS = {{"greedy_random": recorded}}
        """)
    plan = write_plan(tmp_path / "q2.csv", [("Q2", "greedy_random", SMALL.name, 4, 1)] * 2)
    campaign.run_plans([plan], settings, "abc1234")
    seen = pids.read_text().split()
    assert len(seen) == 2 and len(set(seen)) == 2 and str(os.getpid()) not in seen
    solutions = read_solutions([settings.output / "q2-solutions.jsonl"])
    assert solutions["q2-00001"]["selected"] == solutions["q2-00002"]["selected"]


def test_time_is_the_time_of_the_method_only(world):
    tmp_path, settings = world
    settings.test_methods = write_fakes(tmp_path, """
        import setcover.io
        real = setcover.io.read_instance
        def slow_read(path):
            time.sleep(0.4)
            return real(path)
        setcover.io.read_instance = slow_read
        def sleeper(inst, time_limit, rng):
            time.sleep(0.3)
            return Result(selected=list(range(inst.m)), size=inst.m, status="feasible")
        METHODS = {"trivial": sleeper}
        """)
    plan = write_plan(tmp_path / "q2.csv", [("Q2", "trivial", SMALL.name, 0, 1)])
    campaign.run_plans([plan], settings, "abc1234")
    row = rows_of(settings, "q2")[0]
    assert 0.3 <= float(row["time"]) < 0.5
    assert 0.4 <= float(row["setup_time"]) < 0.6


# Faults (R15 to R17, R24, R25)

def test_a_run_past_its_budget_is_killed_and_not_repeated(world):
    tmp_path, settings = world
    settings.test_methods = write_fakes(tmp_path, """
        def stuck(inst, time_limit, rng):
            time.sleep(1000)
        METHODS = {"trivial": stuck}
        """)
    plan = write_plan(tmp_path / "q2.csv", [("Q2", "trivial", SMALL.name, 0, 0.2)])
    started = time.monotonic()
    campaign.run_plans([plan], settings, "abc1234")
    assert time.monotonic() - started < 20
    row = rows_of(settings, "q2")[0]
    assert row["run_status"] == "killed"
    assert 1.2 <= float(row["time"]) < 3.0
    assert row["setup_time"] and row["base_memory_mb"] and not row["peak_memory_mb"]
    assert "1 s after the end of its budget" in row["error"]
    assert [e["number"] for e in events(settings, "attempt")] == [1]
    read_back(settings, settings.manifest)


def test_a_setup_that_hangs_is_a_crash_repeated_once(world):
    tmp_path, settings = world
    settings.start_timeout = 2.0
    settings.test_methods = write_fakes(tmp_path, f"""
        import setcover.io
        real = setcover.io.read_instance
        def hang_on_toy(path):
            if str(path).endswith("{TOY.name}.txt"):
                time.sleep(1000)
            return real(path)
        setcover.io.read_instance = hang_on_toy
        METHODS = {{}}
        """)
    plan = write_plan(tmp_path / "q2.csv", [("Q2", "greedy", TOY.name, 0, 1)])
    campaign.run_plans([plan], settings, "abc1234")
    (row,) = rows_of(settings, "q2")
    assert row["run_status"] == "crash" and row["time"] == "0.0"
    assert not row["setup_time"] and not row["base_memory_mb"] and not row["peak_memory_mb"]
    assert "no start message within 2 s" in row["error"]
    assert [e["number"] for e in events(settings, "attempt")] == [1, 2]
    read_back(settings, settings.manifest)


def test_a_crash_is_repeated_once_then_recorded(world):
    tmp_path, settings = world
    settings.test_methods = write_fakes(tmp_path, """
        def broken(inst, time_limit, rng):
            time.sleep(0.05)
            raise RuntimeError("broken on purpose")
        def gone(inst, time_limit, rng):
            os._exit(3)
        METHODS = {"trivial": broken, "greedy_clean": gone}
        """)
    plan = write_plan(tmp_path / "q2.csv", [("Q2", "trivial", SMALL.name, 0, 1),
                                            ("Q2", "greedy_clean", SMALL.name, 0, 1)])
    campaign.run_plans([plan], settings, "abc1234")
    raised, exited = rows_of(settings, "q2")
    assert raised["run_status"] == "crash" and "broken on purpose" in raised["error"]
    assert float(raised["time"]) >= 0.05 and raised["setup_time"] and raised["peak_memory_mb"]
    assert exited["run_status"] == "crash" and "exit code 3" in exited["error"]
    assert exited["setup_time"] and not exited["peak_memory_mb"]
    attempts = [(e["run_id"], e["number"], e["run_status"]) for e in events(settings, "attempt")]
    assert attempts == [("q2-00001", 1, "crash"), ("q2-00001", 2, "crash"),
                        ("q2-00002", 1, "crash"), ("q2-00002", 2, "crash")]
    read_back(settings, settings.manifest)


def test_a_crash_then_a_success_gives_one_row_for_the_success(world):
    tmp_path, settings = world
    marker = tmp_path / "crashed-once"
    settings.test_methods = write_fakes(tmp_path, f"""
        from setcover.methods import greedy
        def flaky(inst, time_limit, rng):
            if not os.path.exists({str(marker)!r}):
                open({str(marker)!r}, "w").close()
                raise RuntimeError("first attempt")
            return greedy.solve(inst, time_limit, rng)
        METHODS = {{"trivial": flaky}}
        """)
    plan = write_plan(tmp_path / "q2.csv", [("Q2", "trivial", SMALL.name, 0, 1)])
    campaign.run_plans([plan], settings, "abc1234")
    (row,) = rows_of(settings, "q2")
    assert row["run_status"] == "ok" and row["valid"] == "1" and not row["error"]
    attempts = [(e["number"], e["run_status"]) for e in events(settings, "attempt") if e["run_id"] == "q2-00001"]
    assert attempts == [(1, "crash"), (2, "ok")]


def test_an_invalid_cover_is_written_then_stops_the_campaign(world):
    tmp_path, settings = world
    settings.test_methods = write_fakes(tmp_path, """
        def wrong(inst, time_limit, rng):
            return Result(selected=[0], size=1, status="feasible")
        METHODS = {"trivial": wrong}
        """)
    plan = write_plan(tmp_path / "q2.csv", [("Q2", "trivial", SMALL.name, 0, 1),
                                            ("Q2", "greedy", SMALL.name, 0, 1)])
    with pytest.raises(CampaignStop, match="invalid result"):
        campaign.run_plans([plan], settings, "abc1234")
    (row,) = rows_of(settings, "q2")
    assert row["run_status"] == "ok" and row["valid"] == "0" and "not covered" in row["error"]
    with pytest.raises(CampaignStop, match="is invalid"):
        campaign.run_plans([plan], settings, "abc1234")
    settings.test_methods = None
    campaign.invalidate(["q2-00001"], "fake method fixed", settings)
    campaign.run_plans([plan], settings, "abc1234")
    assert [r["valid"] for r in rows_of(settings, "q2")] == ["1", "1"]
    (moved,) = list(csv.DictReader((settings.output / "invalidated/q2.csv").open()))
    assert moved["run_id"] == "q2-00001" and moved["invalidated_reason"] == "fake method fixed"


def test_a_file_that_does_not_match_the_manifest_stops_the_campaign(world):
    tmp_path, settings = world
    lines = settings.manifest.read_text().splitlines()
    fields = lines[1].split(",")
    fields[5] = "13"
    settings.manifest.write_text("\n".join([lines[0], ",".join(fields)] + lines[2:]) + "\n")
    settings.calibration_runs = (("greedy", TOY.name),)
    plan = write_plan(tmp_path / "q2.csv", [("Q2", "greedy", SMALL.name, 0, 1)])
    with pytest.raises(CampaignStop, match="the manifest gives"):
        campaign.run_plans([plan], settings, "abc1234")
    assert not (settings.output / "q2.csv").exists()


# Memory (R20, R21)

def test_peak_memory_is_the_run_process_and_not_inherited(world):
    tmp_path, settings = world
    settings.test_methods = write_fakes(tmp_path, """
        import numpy as np
        def hungry(inst, time_limit, rng):
            block = np.ones(200 * 2 ** 20 // 8)
            block[::512] += 1
            return Result(selected=list(range(inst.m)), size=inst.m, status="feasible")
        METHODS = {"trivial": hungry}
        """)
    ballast = bytearray(600 * 2 ** 20)
    ballast[::4096] = b"x" * len(ballast[::4096])
    plan = write_plan(tmp_path / "q2.csv", [("Q2", "trivial", SMALL.name, 0, 5)])
    campaign.run_plans([plan], settings, "abc1234")
    row = rows_of(settings, "q2")[0]
    base, peak = float(row["base_memory_mb"]), float(row["peak_memory_mb"])
    assert base < 300, "the run process reports the memory of this test process"
    assert 180 < peak - base < 260
    del ballast


# Restart (R18, R28)

def test_restart_after_a_cut_write(world):
    tmp_path, settings = world
    rows = [("Q2", "greedy", SMALL.name, 0, 1), ("Q2", "greedy", OTHER.name, 0, 1),
            ("Q2", "greedy_clean", SMALL.name, 0, 1), ("Q2", "greedy_clean", OTHER.name, 0, 1)]
    campaign.run_plans([write_plan(tmp_path / "q2.csv", rows[:2])], settings, "abc1234")
    with (settings.output / "q2-solutions.jsonl").open("a") as stream:
        stream.write('{"run_id": "q2-00003", "selected": [1, 2]}\n{"run_id": "q2-0000')
    with (settings.output / "q2.csv").open("a") as stream:
        stream.write("q2-00003,Q2,greedy_clean,")
    campaign.run_plans([write_plan(tmp_path / "q2.csv", rows)], settings, "abc1234")
    runs = read_back(settings, settings.manifest)
    assert [r["run_id"] for r in runs if r["experiment"] == "Q2"] == ["q2-00001", "q2-00002", "q2-00003", "q2-00004"]
    assert [e["number"] for e in events(settings, "attempt")] == [1] * 4
    assert len(events(settings, "repair")) == 3


def test_a_row_without_its_solution_line_stops_the_restart(world):
    tmp_path, settings = world
    plan = write_plan(tmp_path / "q2.csv", [("Q2", "greedy", SMALL.name, 0, 1)])
    campaign.run_plans([plan], settings, "abc1234")
    (settings.output / "q2-solutions.jsonl").write_text("")
    with pytest.raises(CampaignStop, match="no solution line"):
        campaign.run_plans([plan], settings, "abc1234")


def test_killing_the_script_stops_its_run_and_a_restart_makes_it_again(world):
    tmp_path, settings = world
    settings.test_methods = write_fakes(tmp_path, """
        def slow(inst, time_limit, rng):
            time.sleep(1000)
        METHODS = {"trivial": slow}
        """)
    plan = write_plan(tmp_path / "q2.csv", [("Q2", "trivial", SMALL.name, 0, 900)])
    script = textwrap.dedent(f"""
        from pathlib import Path
        from campaign.run import Settings, run_plans
        settings = Settings(output=Path({str(settings.output)!r}), pilot=True, manifest=Path({str(settings.manifest)!r}),
                            calibration_runs=(("greedy", {SMALL.name!r}),), calibration_repeats=1,
                            calibration_budget=1.0, calibration_threshold=1000.0, log_echo=False,
                            test_methods=Path({str(settings.test_methods)!r}))
        run_plans([Path({str(plan)!r})], settings, "abc1234")
        """)
    script_process = subprocess.Popen([sys.executable, "-c", script], cwd=ROOT)
    pid_file = settings.output / "running.pid"
    deadline = time.monotonic() + 60
    while not (pid_file.exists() and events(settings, "calibration")):
        assert time.monotonic() < deadline, "the run of the plan did not start"
        time.sleep(0.05)
    time.sleep(1.5)
    group = int(pid_file.read_text())
    script_process.send_signal(signal.SIGKILL)
    script_process.wait()
    deadline = time.monotonic() + 10
    while live_members(group):
        if time.monotonic() > deadline:
            campaign.kill_group(group)
            pytest.fail(f"the run process outlived the campaign script: {live_members(group)}")
        time.sleep(0.05)
    assert not (settings.output / "q2.csv").exists()
    settings.test_methods = None
    campaign.run_plans([plan], settings, "abc1234")
    assert [r["run_status"] for r in rows_of(settings, "q2")] == ["ok"]
    assert not pid_file.exists()


def live_members(group: int) -> list[str]:
    """Processes of a group that are still running. A zombie is dead: it only waits to be
    collected by its parent. os.killpg(group, 0) cannot tell them apart on macOS, where it
    fails with EPERM while zombies remain, so the test asks ps for the state of each process."""
    listing = subprocess.run(["ps", "-A", "-o", "pid=,pgid=,stat="], capture_output=True, text=True).stdout
    return [line for line in listing.splitlines()
            if line.split()[1] == str(group) and not line.split()[2].startswith("Z")]


def test_a_leftover_run_process_is_stopped_at_the_start(world):
    tmp_path, settings = world
    settings.output.mkdir(parents=True)
    leftover = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1000)", campaign.LAUNCHER_MARK],
                                start_new_session=True)
    (settings.output / "running.pid").write_text(f"{leftover.pid}\n")
    campaign.stop_leftover(settings)
    assert leftover.wait(timeout=10) == -signal.SIGKILL
    assert not (settings.output / "running.pid").exists()
    assert events(settings, "leftover")


def test_a_pid_file_of_another_program_is_left_alone(world):
    tmp_path, settings = world
    settings.output.mkdir(parents=True)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1000)"], start_new_session=True)
    try:
        (settings.output / "running.pid").write_text(f"{other.pid}\n")
        campaign.stop_leftover(settings)
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


# Rule for skipping larger sizes (R30)

def fake_row(status="ok", proved=True, time_=1.0, limit=30.0):
    return {"run_status": status, "status": ("optimal" if proved else "feasible") if status == "ok" else None,
            "time": None if status == "not_run" else time_, "time_limit": limit}


def test_skip_decision():
    assert not campaign.should_skip([])
    five = [fake_row(proved=False)] * 5 + [fake_row()] * 5
    assert not campaign.should_skip(five), "exactly half is not more than half"
    six = [fake_row(proved=False)] * 4 + [fake_row(status="killed")] + [fake_row(status="crash")] + [fake_row()] * 4
    assert campaign.should_skip(six)
    overrun = [fake_row(time_=31.5)] * 6 + [fake_row()] * 4
    assert campaign.should_skip(overrun), "an overrun is a failure"
    assert campaign.should_skip([fake_row(status="not_run")] * 10), "a skipped size skips the next one"


def test_skip_rule_in_a_plan(world):
    tmp_path, settings = world
    sizes = (4, 6, 8, 10)
    instances = [generate(n=n, m=2 * n, p=0.3, seed=10 * n + s) for n in sizes for s in (1, 2)]
    settings.manifest = write_instances(tmp_path / "grid", [(i, "generated", "q1a") for i in instances]
                                        + [(SMALL, "generated", "q1a")])
    settings.test_methods = write_fakes(tmp_path, """
        from setcover.methods import brute_force
        def weak(inst, time_limit, rng):
            if inst.n <= 4:
                return brute_force.solve(inst, time_limit, rng)
            return Result(selected=list(range(inst.m)), size=inst.m, status="feasible", timed_out=True)
        METHODS = {"brute_force": weak}
        """)
    rows = [("Q1-A", "brute_force", i.name, 0, 30) for i in instances]
    rows += [("Q1-A", "greedy", i.name, 0, 5) for i in instances if i.n == 10]
    plan = write_plan(tmp_path / "q1a.csv", rows)
    campaign.run_plans([plan], settings, "abc1234")
    status = {(r["instance"], r["method"]): r["run_status"] for r in rows_of(settings, "q1a")}
    for inst in instances:
        expected = "not_run" if inst.n >= 8 else "ok"
        assert status[(inst.name, "brute_force")] == expected, inst.name
        if inst.n == 10:
            assert status[(inst.name, "greedy")] == "ok", "greedy is not concerned by the rule"
    read_back(settings, settings.manifest)

    # A run of the size that decided is moved: the sizes it skipped are decided again.
    settings.test_methods = None
    decider = next(r["run_id"] for r in rows_of(settings, "q1a") if r["instance"] == instances[2].name)
    campaign.invalidate([decider], "test", settings)
    assert sum(r["run_status"] == "not_run" for r in rows_of(settings, "q1a")) == 0
    campaign.run_plans([plan], settings, "abc1234")
    assert all(r["run_status"] == "ok" for r in rows_of(settings, "q1a")), "the real brute force proves them all"


def test_the_rule_does_not_cross_plans():
    manifest = {name: {"n": n, "m": 2 * n, "p": 0.2} for name, n in (("a", 10), ("b", 20))}
    first = [PlanRow("q1a-00001", "Q1-A", "brute_force", "a", 0, 1000, 30.0)]
    second = [PlanRow("q1aextra-00001", "Q1-A", "brute_force", "b", 0, 1000, 30.0)]
    state = campaign.State(rows={"q1a-00001": {**fake_row(status="killed"), "run_id": "q1a-00001"}})
    assert campaign.previous_size_rows(second, manifest, state, second[0]) == []
    assert campaign.previous_size_rows(first + second, manifest, state, second[0])[0]["run_status"] == "killed"


# Calibration (R31)

def test_calibration_value_is_the_median_of_the_summed_times():
    settings = Settings(output=Path("unused"))
    times = [1.0, 2.0, 1.1, 2.1, 5.0, 5.0]
    rows = [{"time": str(t)} for t in times]
    assert campaign.calibration_values(rows, settings) == [pytest.approx(3.2)]


def test_every_calibration_is_compared_with_the_first_one():
    assert campaign.drift([], 1.0) == (1.0, 0.0)
    first, ratio = campaign.drift([1.0, 1.05, 1.10], 1.15)
    assert first == 1.0 and ratio == pytest.approx(0.15), "+5 % at each calibration adds up to +15 %"


def test_calibration_schedule_and_stop(world):
    tmp_path, settings = world
    delay = tmp_path / "delay.txt"
    delay.write_text("0.1")
    settings.test_methods = write_fakes(tmp_path, f"""
        from setcover.methods import greedy
        def timed(inst, time_limit, rng):
            time.sleep(float(open({str(delay)!r}).read()))
            return greedy.solve(inst, time_limit, rng)
        METHODS = {{"greedy_clean": timed}}
        """)
    settings.calibration_runs = (("greedy_clean", SMALL.name),)
    settings.calibration_every = 3
    settings.calibration_threshold = 0.10
    plan = write_plan(tmp_path / "q2.csv", [("Q2", "greedy", SMALL.name, 0, 1)] * 4)
    campaign.run_plans([plan], settings, "abc1234")
    whens = [e["when"] for e in events(settings, "calibration")]
    assert whens == ["start", "after 3 runs", "end of q2.csv"]
    assert [e["last_run"] for e in events(settings, "calibration")] == [None, "q2-00003", "q2-00004"]
    assert all(e["ok"] for e in events(settings, "calibration"))

    more = write_plan(tmp_path / "q2.csv", [("Q2", "greedy", SMALL.name, 0, 1)] * 6)
    real_attempt = campaign.attempt
    calls = []

    def slower_after_two_runs(settings_, plan_row, entry):
        if plan_row.experiment != "calibration":
            calls.append(plan_row.run_id)
            if len(calls) == 2:
                delay.write_text("0.3")
        return real_attempt(settings_, plan_row, entry)

    campaign.attempt = slower_after_two_runs
    try:
        with pytest.raises(CampaignStop, match="compared with the first one"):
            campaign.run_plans([more], settings, "abc1234")
    finally:
        campaign.attempt = real_attempt
    assert [r["run_id"] for r in rows_of(settings, "q2")] == ["q2-00001", "q2-00002", "q2-00003", "q2-00004"]
    moved = [r["run_id"] for r in csv.DictReader((settings.output / "invalidated/q2.csv").open())]
    assert moved == ["q2-00005", "q2-00006"]
    assert events(settings, "stop")

    delay.write_text("0.1")
    campaign.run_plans([more], settings, "abc1234")
    assert [r["run_id"] for r in rows_of(settings, "q2")] == [f"q2-{i:05d}" for i in range(1, 7)]
    read_back(settings, settings.manifest)


def test_an_interrupted_calibration_is_moved_and_numbering_goes_on(world):
    tmp_path, settings = world
    settings.calibration_repeats = 2
    plan = write_plan(tmp_path / "q2.csv", [("Q2", "greedy", SMALL.name, 0, 1)])
    campaign.run_plans([plan], settings, "abc1234")
    path = settings.output / "calibration.csv"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n")
    solutions = settings.output / "calibration-solutions.jsonl"
    solutions.write_text("".join(line + "\n" for line in solutions.read_text().splitlines()[:-1]))
    plan = write_plan(tmp_path / "q2.csv", [("Q2", "greedy", SMALL.name, 0, 1)] * 2)
    campaign.run_plans([plan], settings, "abc1234")
    ids = [r["run_id"] for r in rows_of(settings, "calibration")]
    assert ids == ["calibration-00001", "calibration-00002", "calibration-00004", "calibration-00005",
                   "calibration-00006", "calibration-00007"]
    moved = [r["run_id"] for r in csv.DictReader((settings.output / "invalidated/calibration.csv").open())]
    assert moved == ["calibration-00003"]
    read_back(settings, settings.manifest)


# Reference first (R32)

def test_reference_runs_come_first(world):
    tmp_path, settings = world
    settings.pilot = False
    settings.reference_plan = write_plan(tmp_path / "reference.csv", [("reference", "highs", TOY.name, 0, 5),
                                                                      ("reference", "rwls", SMALL.name, 11, 1)])
    other = write_plan(tmp_path / "q2.csv", [("Q2", "greedy", SMALL.name, 0, 1)])
    with pytest.raises(CampaignStop, match="reference run"):
        campaign.run_plans([other], settings, "abc1234")
    assert not (settings.output / "q2.csv").exists()
    partial = write_plan(tmp_path / "reference.csv", [("reference", "highs", TOY.name, 0, 5)])
    settings.reference_plan = partial
    campaign.run_plans([partial, other], settings, "abc1234")
    assert rows_of(settings, "q2")[0]["run_status"] == "ok"


# Commit, machine and versions (R7 to R9)

def git(folder, *args):
    subprocess.run(["git", *args], cwd=folder, check=True, capture_output=True)


def test_frozen_commit(tmp_path):
    for name, text in (("src/a.py", "x = 1\n"), ("campaign/run.py", "y = 1\n"), ("pyproject.toml", "[x]\n"),
                       ("data/reference.csv", "a\n"), ("campaign/plans/q1a.csv", "b\n")):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    git(tmp_path, "init", "-q")
    git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "add", ".")
    git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "code")
    with pytest.raises(CampaignStop, match="does not exist"):
        campaign.frozen_commit(tmp_path, pilot=False)
    git(tmp_path, "tag", campaign.TAG)
    tagged = campaign.frozen_commit(tmp_path, pilot=False)
    assert len(tagged) >= 7
    (tmp_path / "data/reference.csv").write_text("changed\n")
    git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "data")
    assert campaign.frozen_commit(tmp_path, pilot=False) == tagged, "data may change after the tag"
    assert campaign.frozen_commit(tmp_path, pilot=True) != tagged, "the pilot uses the current commit"
    (tmp_path / "src/a.py").write_text("x = 2\n")
    with pytest.raises(CampaignStop, match="src/a.py"):
        campaign.frozen_commit(tmp_path, pilot=False)
    with pytest.raises(CampaignStop, match="src/a.py"):
        campaign.frozen_commit(tmp_path, pilot=True)
    (tmp_path / "src/a.py").write_text("x = 1\n")
    (tmp_path / "src/new.py").write_text("z = 1\n")
    with pytest.raises(CampaignStop, match="src/new.py"):
        campaign.frozen_commit(tmp_path, pilot=False)
    (tmp_path / "src/new.py").unlink()
    (tmp_path / "campaign/plans/q1a.csv").write_text("changed\n")
    assert campaign.frozen_commit(tmp_path, pilot=False) == tagged
    (tmp_path / "campaign/make_extra.py").write_text("tool = 1\n")
    assert campaign.frozen_commit(tmp_path, pilot=False) == tagged, "a tool of phase 2 may come after the tag"
    (tmp_path / "campaign/run.py").write_text("y = 2\n")
    with pytest.raises(CampaignStop, match="campaign/run.py"):
        campaign.frozen_commit(tmp_path, pilot=False)


def test_environment_is_written_once_then_compared(tmp_path):
    current = campaign.environment()
    assert set(current) == {"processor", "machine", "system", "python", "numpy", "scipy"}
    campaign.check_environment(tmp_path, current)
    campaign.check_environment(tmp_path, current)
    with pytest.raises(CampaignStop, match="numpy"):
        campaign.check_environment(tmp_path, {**current, "numpy": "0.0"})
    with pytest.raises(CampaignStop, match="processor"):
        campaign.check_environment(tmp_path, {**current, "processor": "another"})


def test_pins(tmp_path):
    path = tmp_path / "pyproject.toml"
    path.write_text('dependencies = ["numpy==2.5.4", "scipy>=1.13"]\n')
    assert campaign.pinned_versions(path) == {"numpy": "2.5.4", "scipy": None}
    with pytest.raises(CampaignStop, match="scipy is not pinned"):
        campaign.check_pins({"numpy": "2.5.4", "scipy": None}, {"numpy": "2.5.4", "scipy": "1.18.1"}, pilot=False)
    campaign.check_pins({"numpy": "2.5.4", "scipy": None}, {"numpy": "2.5.4", "scipy": "1.18.1"}, pilot=True)
    with pytest.raises(CampaignStop, match="numpy 2.5.3 is installed"):
        campaign.check_pins({"numpy": "2.5.4", "scipy": None}, {"numpy": "2.5.3", "scipy": "1.18.1"}, pilot=True)
    assert campaign.pinned_versions(ROOT / "pyproject.toml") == {"numpy": "2.5.4", "scipy": "1.18.1"}


def test_the_command_line_refuses_the_test_variable_and_misplaced_plans(monkeypatch):
    monkeypatch.setenv(campaign.TEST_METHODS_VARIABLE, "x.py")
    with pytest.raises(SystemExit):
        campaign.main(["campaign/plans/q1a.csv"])
    monkeypatch.delenv(campaign.TEST_METHODS_VARIABLE)
    with pytest.raises(SystemExit):
        campaign.main(["--pilot", str(ROOT / "campaign/plans/q1a.csv")])


# Features (R33)

def test_features_counted_by_hand(world):
    tmp_path, settings = world
    plan = write_plan(tmp_path / "q4.csv", [("Q4", "rwls", TOY.name, 0, 10), ("Q4", "branch_and_bound_v2", TOY.name, 0, 10)])
    campaign.run_features([plan], settings, "abc1234")
    features = read_features(settings.output / "features.csv")
    toy = features["toy"]
    # Subsets {0,1} {1,2} {2,3} {3}: sizes 2, 2, 2, 1; elements covered 1, 2, 2, 2 times.
    assert (toy["n"], toy["m"], toy["m_over_n"]) == (4, 4, 1.0)
    assert (toy["size_min"], toy["size_mean"], toy["size_max"]) == (1, 1.75, 2)
    assert toy["size_std"] == pytest.approx(0.1875 ** 0.5)
    assert (toy["freq_min"], toy["freq_mean"], toy["freq_max"]) == (1, 1.75, 2)
    assert toy["freq_std"] == pytest.approx(0.1875 ** 0.5)
    assert toy["unique_elements"] == 1 and toy["counting_bound"] == 2
    assert (toy["greedy_size"], toy["greedy_ratio"]) == (2, 1.0)
    assert toy["probe_status"] == "presolved"
    assert 0 < toy["feature_time"] < 1
    with (settings.output / "features.csv").open() as stream:
        assert tuple(next(csv.reader(stream))) == FEATURE_COLUMNS
    campaign.run_features([plan], settings, "abc1234")
    assert len(events(settings, "features")) == 1, "a restart does not compute them again"


def test_a_failed_calibration_run_never_becomes_the_first_calibration(world):
    tmp_path, settings = world
    settings.calibration_repeats = 2
    settings.test_methods = write_fakes(tmp_path, """
        def broken(inst, time_limit, rng):
            raise RuntimeError("calibration broken")
        METHODS = {"greedy_clean": broken}
        """)
    settings.calibration_runs = (("greedy", SMALL.name), ("greedy_clean", SMALL.name))
    plan = write_plan(tmp_path / "q2.csv", [("Q2", "greedy", SMALL.name, 0, 1)])
    with pytest.raises(CampaignStop, match="did not end normally"):
        campaign.run_plans([plan], settings, "abc1234")
    assert not rows_of(settings, "calibration")
    moved = [r["run_id"] for r in csv.DictReader((settings.output / "invalidated/calibration.csv").open())]
    assert moved == ["calibration-00001", "calibration-00002"]
    settings.test_methods = None
    campaign.run_plans([plan], settings, "abc1234")
    assert [r["run_id"] for r in rows_of(settings, "calibration")][:4] == [
        "calibration-00003", "calibration-00004", "calibration-00005", "calibration-00006"]


def test_one_campaign_script_per_folder(world):
    tmp_path, settings = world
    held = campaign.lock(settings.output)
    try:
        plan = write_plan(tmp_path / "q2.csv", [("Q2", "greedy", SMALL.name, 0, 1)])
        with pytest.raises(CampaignStop, match="another campaign script"):
            campaign.run_plans([plan], settings, "abc1234")
        with pytest.raises(CampaignStop, match="another campaign script"):
            campaign.invalidate(["q2-00001"], "test", settings)
    finally:
        held.close()
    assert not (settings.output / "q2.csv").exists()


def test_the_probe_is_a_run_of_branch_and_bound_v2_of_0_1_s(world):
    tmp_path, settings = world
    seen = tmp_path / "probe.txt"
    settings.test_methods = write_fakes(tmp_path, f"""
        from setcover.methods import branch_and_bound_v2
        def probe(inst, time_limit, rng):
            open({str(seen)!r}, "w").write(repr(time_limit))
            return branch_and_bound_v2.solve(inst, time_limit, rng)
        METHODS = {{"branch_and_bound_v2": probe}}
        """)
    plan = write_plan(tmp_path / "q4.csv", [("Q4", "rwls", SMALL.name, 0, 10)])
    campaign.run_features([plan], settings, "abc1234")
    assert seen.read_text() == "0.1"


def test_invalidate_after_a_cut_write(world):
    tmp_path, settings = world
    plan = write_plan(tmp_path / "q2.csv", [("Q2", "greedy", SMALL.name, 0, 1), ("Q2", "greedy", OTHER.name, 0, 1)])
    campaign.run_plans([plan], settings, "abc1234")
    with (settings.output / "q2.csv").open("a") as stream:
        stream.write("q2-00003,Q2,gre")
    campaign.invalidate(["q2-00001"], "test", settings)
    assert [r["run_id"] for r in rows_of(settings, "q2")] == ["q2-00002"]
    assert events(settings, "repair")
    campaign.run_plans([plan], settings, "abc1234")
    read_back(settings, settings.manifest)
