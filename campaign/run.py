"""Execute the plans of the campaign, one run at a time, each in a new Python process.

Usage, from the root of the repository:
    python -m campaign.run campaign/plans/reference.csv campaign/plans/q1a.csv ...
    python -m campaign.run --pilot campaign/plans/pilot/q1a.csv ...
    python -m campaign.run --features campaign/plans/q4.csv
    python -m campaign.run --invalidate q1a-00042 q1a-00043 --reason "bug in ..."

Runs of the campaign go to results/raw/, runs of the pilot to results/pilot/. Each folder
holds one CSV and one solutions file per experiment, environment.json, calibration.csv and
campaign.log, which lists every attempt, row, calibration and stop as JSON lines.

The rules come from the protocol (doc/protocol/m3-protocol.tex) and the data contract
(doc/data-contract.md):
- one frozen commit, tagged m3-campaign; the pilot uses the current commit, with no
  uncommitted change in the code;
- one machine: environment.json is written at the first start, then compared;
- each run in a new process, started by a small launcher process, so that the peak memory
  the system reports is not inherited from this script (on Linux, a child reports the
  peak of the process that started it);
- a run still running 60 s after its budget is stopped (killed); a crash is repeated once;
- an invalid cover stops the campaign, after its row is written;
- the rule for skipping larger sizes, within each plan of Q1-A and Q1-B, for exact methods;
- calibration at each start of this script, every 100 runs counted across all plans, and at
  the end of each plan, as the median of three repetitions; a calibration more than 10 %
  slower than the first one stops the campaign, and the runs made since the last good
  calibration are moved to the folder invalidated/;
- the runs of the plan reference on the benchmarks and halls come before any other run;
- a restart skips the runs that already have a row.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import queue
import re
import resource
import signal
import statistics
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAG = "m3-campaign"
# The code that runs during a run. The other tools of campaign/ write plans, instances and
# reference values, which are data checked by their hashes and by --check, so they may be
# added after the tag (the tools of phase 2).
CODE_PATHS = ("src", "campaign/run.py", "pyproject.toml")
PLAN_COLUMNS = ("experiment", "method", "instance", "shuffle", "seed", "time_limit")
TEST_METHODS_VARIABLE = "CAMPAIGN_TEST_METHODS"
MB = 2 ** 20

# A small process that starts the run process and waits for it. It imports nothing but the
# standard library, so the run process inherits a small peak memory. If this script dies,
# the launcher sees the end of its standard input and stops its whole process group.
# It reads the raw descriptor and leaves with os._exit: a daemon thread blocked on the
# buffered sys.stdin makes Python abort at exit (SIGABRT), which hides the exit code.
LAUNCHER = r"""
import os, signal, subprocess, sys, threading
fd, stderr_path, command = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
with open(stderr_path, "wb") as stderr:
    child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=stderr, pass_fds=(fd,))
os.close(fd)
def watch():
    while os.read(0, 4096):
        pass
    os.killpg(0, signal.SIGKILL)
threading.Thread(target=watch, daemon=True).start()
code = child.wait()
os._exit(code if code >= 0 else 128 - code)
"""
LAUNCHER_MARK = "campaign.run --child"


class CampaignStop(Exception):
    """The campaign must stop: the message says why and what to do."""


@dataclass
class Settings:
    output: Path
    pilot: bool = False
    root: Path = ROOT
    manifest: Path = ROOT / "data/instances/manifest.csv"
    reference_plan: Path = ROOT / "campaign/plans/reference.csv"
    kill_margin: float = 60.0
    start_timeout: float = 120.0
    calibration_every: int = 100
    calibration_repeats: int = 3
    calibration_threshold: float = 0.10
    calibration_runs: tuple = (("greedy", "scpcyc11"), ("branch_and_bound_v2", "scpe1"))
    calibration_budget: float | None = None
    test_methods: Path | None = None
    log_echo: bool = True


@dataclass
class PlanRow:
    run_id: str
    experiment: str
    method: str
    instance: str
    shuffle: int
    seed: int
    time_limit: float


@dataclass
class Outcome:
    run_status: str
    time: float | None = None
    setup_time: float | None = None
    base_memory_mb: float | None = None
    peak_memory_mb: float | None = None
    error: str | None = None
    result: dict | None = None
    n: int | None = None
    m: int | None = None


@dataclass
class State:
    """What the output folder holds, read at the start and kept up to date."""
    rows: dict = field(default_factory=dict)          # run_id -> parsed row, every experiment
    made: int = 0                                     # runs made (ok, killed, crash), calibration excluded
    since_calibration: int = 0
    last_run: str | None = None                       # last row written outside calibration


# Plans and manifest

def output_name(experiment: str) -> str:
    """Q1-A gives q1a: the name of the CSV of an experiment."""
    return experiment.lower().replace("-", "")


def plan_prefix(path: Path) -> str:
    stem = Path(path).stem
    if not re.fullmatch(r"[a-z0-9-]+", stem):
        raise CampaignStop(f"{path}: a plan name uses lower case letters, digits and dashes only")
    return stem.replace("-", "")


def load_plan(path: Path, manifest: dict) -> list[PlanRow]:
    """Read a plan and check every row before any run (rules R1, R2, R4)."""
    from setcover.registry import METHODS
    from setcover.results import EXPERIMENTS

    path = Path(path)
    prefix = plan_prefix(path)
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != PLAN_COLUMNS:
            raise CampaignStop(f"{path}: columns {reader.fieldnames}, expected {list(PLAN_COLUMNS)}")
        raw = list(reader)
    if not raw:
        raise CampaignStop(f"{path}: the plan is empty")
    rows = []
    for number, cell in enumerate(raw, start=1):
        where = f"{path.name}, row {number}"
        if cell["experiment"] not in EXPERIMENTS or cell["experiment"] == "calibration":
            raise CampaignStop(f"{where}: unknown experiment {cell['experiment']!r}")
        if cell["experiment"] != raw[0]["experiment"]:
            raise CampaignStop(f"{where}: a plan holds one experiment, found {cell['experiment']!r} "
                               f"after {raw[0]['experiment']!r}")
        if cell["method"] not in METHODS:
            raise CampaignStop(f"{where}: unknown method {cell['method']!r}")
        if cell["instance"] not in manifest:
            raise CampaignStop(f"{where}: instance {cell['instance']!r} is not in the manifest")
        try:
            shuffle, seed, budget = int(cell["shuffle"]), int(cell["seed"]), float(cell["time_limit"])
        except ValueError:
            raise CampaignStop(f"{where}: shuffle, seed and time_limit must be numbers") from None
        if shuffle < 0 or seed != 1000 + shuffle:
            raise CampaignStop(f"{where}: shuffle {shuffle} and seed {seed}, expected seed = 1000 + shuffle")
        if not budget > 0:
            raise CampaignStop(f"{where}: time_limit {budget} is not positive")
        rows.append(PlanRow(f"{prefix}-{number:05d}", cell["experiment"], cell["method"],
                            cell["instance"], shuffle, seed, budget))
    return rows


def instance_file(settings: Settings, entry: dict) -> Path:
    return Path(settings.root) / entry["file"]


# Commit, machine and versions

def git(root: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    if done.returncode != 0:
        raise CampaignStop(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def code_changes(root: Path, against: str) -> list[str]:
    """Files of the code that differ from a commit, or are not tracked yet."""
    changed = git(root, "diff", "--name-only", against, "--", *CODE_PATHS).splitlines()
    untracked = git(root, "ls-files", "--others", "--exclude-standard", "--", *CODE_PATHS).splitlines()
    return sorted(set(changed + untracked))


def frozen_commit(root: Path, pilot: bool) -> str:
    """Short hash of the commit the runs use (rule R7).

    The campaign uses the tag m3-campaign, and the code that runs during a run (src/,
    campaign/run.py, pyproject.toml) must not differ from it. Data and results may change during the
    campaign. The pilot runs before the tag exists: it uses the current commit, with
    no uncommitted change in the code.
    """
    against = "HEAD" if pilot else TAG
    if not pilot and not git(root, "tag", "--list", TAG):
        raise CampaignStop(f"the tag {TAG} does not exist: freeze the code before the campaign")
    changes = code_changes(root, against)
    if changes:
        raise CampaignStop(f"the code differs from {against}: {', '.join(changes)}")
    return git(root, "rev-parse", "--short", f"{against}^{{commit}}")


def pinned_versions(pyproject: Path) -> dict[str, str | None]:
    """Exact versions of NumPy and SciPy pinned in pyproject.toml, None if not pinned."""
    text = Path(pyproject).read_text(encoding="utf-8")
    pins = {}
    for package in ("numpy", "scipy"):
        found = re.search(rf'"{package}\s*==\s*([^"\s;]+)"', text)
        pins[package] = found.group(1) if found else None
    return pins


def check_pins(pins: dict, installed: dict, pilot: bool) -> None:
    """Rule R9: the campaign needs exact pins that match the installed versions."""
    for package, pin in pins.items():
        if pin is None:
            if not pilot:
                raise CampaignStop(f"{package} is not pinned with == in pyproject.toml")
        elif pin != installed[package]:
            raise CampaignStop(f"{package} {installed[package]} is installed, {pin} is pinned")


def processor() -> str:
    if sys.platform == "darwin":
        done = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        if done.returncode == 0 and done.stdout.strip():
            return done.stdout.strip()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def environment() -> dict:
    import numpy
    import scipy

    return {"processor": processor(), "machine": platform.machine(), "system": platform.platform(),
            "python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__}


def check_environment(output: Path, current: dict) -> None:
    """Rule R8: written at the first start of the folder, then compared at every start."""
    path = output / "environment.json"
    if not path.exists():
        path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
        return
    recorded = json.loads(path.read_text(encoding="utf-8"))
    differ = [f"{k}: {recorded.get(k)!r} then, {current.get(k)!r} now"
              for k in sorted(set(recorded) | set(current)) if recorded.get(k) != current.get(k)]
    if differ:
        raise CampaignStop("another machine or other versions than at the first start: " + "; ".join(differ))


# Files of the output folder

def cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def write_line(path: Path, text: str) -> None:
    """Append one line and push it to the disk before going on."""
    with path.open("a", encoding="utf-8", newline="") as stream:
        stream.write(text + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def csv_line(values) -> str:
    from io import StringIO

    buffer = StringIO()
    csv.writer(buffer, lineterminator="\n").writerow(values)
    return buffer.getvalue().rstrip("\n")


def append_row(path: Path, row: dict, columns) -> None:
    if not path.exists() or path.stat().st_size == 0:
        write_line(path, csv_line(columns))
    write_line(path, csv_line(row[c] for c in columns))


def cut_partial_line(path: Path) -> bool:
    """Remove a last line cut by an interruption during a write (rule R28)."""
    if not path.exists():
        return False
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return False
    path.write_bytes(data[:data.rfind(b"\n") + 1])
    return True


def lock(output: Path):
    """Only one campaign script per output folder. The system releases the lock if the script dies."""
    import fcntl

    output.mkdir(parents=True, exist_ok=True)
    handle = (output / "campaign.lock").open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise CampaignStop(f"another campaign script is working on {output}") from None
    return handle


def log(settings: Settings, event: str, **values) -> None:
    entry = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": event, **values}
    write_line(settings.output / "campaign.log", json.dumps(entry))
    if settings.log_echo and event not in ("row", "attempt"):
        print(f"[{event}] " + ", ".join(f"{k}={v}" for k, v in values.items()), flush=True)


def read_log(output: Path) -> list[dict]:
    path = output / "campaign.log"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def experiment_files(output: Path) -> list[Path]:
    return sorted(p for p in output.glob("*.csv") if p.name not in ("calibration.csv", "features.csv"))


def load_state(settings: Settings) -> State:
    """Read what is already done, after repairing an interrupted write (rule R28)."""
    from setcover.results import ContractError, RUN_COLUMNS, parse_run

    output = settings.output
    state = State()
    for path in sorted(output.glob("*.csv")) + sorted(output.glob("*-solutions.jsonl")):
        if cut_partial_line(path):
            log(settings, "repair", file=path.name, detail="removed a last line cut during a write")
    for path in experiment_files(output) + [output / "calibration.csv"]:
        if not path.exists():
            continue
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) != RUN_COLUMNS:
                raise CampaignStop(f"{path}: the columns are not those of the data contract")
            for raw in reader:
                try:
                    row = parse_run(raw, allow_invalid=True)
                except ContractError as e:
                    raise CampaignStop(f"{path.name}: {e}") from None
                if row["run_id"] in state.rows:
                    raise CampaignStop(f"run {row['run_id']} has two rows")
                if row["run_status"] == "ok" and not row["valid"]:
                    raise CampaignStop(f"run {row['run_id']} is invalid ({row['error']}). Fix the bug, then move "
                                       f"the affected runs with --invalidate")
                state.rows[row["run_id"]] = row
                if path.name != "calibration.csv" and row["run_status"] != "not_run":
                    state.made += 1
    for path in output.glob("*-solutions.jsonl"):
        lines = path.read_text(encoding="utf-8").splitlines()
        kept = [line for line in lines if line.strip() and json.loads(line)["run_id"] in state.rows]
        if len(kept) != len(lines):
            path.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
            log(settings, "repair", file=path.name, detail=f"removed {len(lines) - len(kept)} solution "
                                                         f"line(s) of runs without a row")
        solved = {json.loads(line)["run_id"] for line in kept}
        stem = path.name[:-len("-solutions.jsonl")]
        for rid, row in state.rows.items():
            if row["run_status"] == "ok" and output_name(row["experiment"]) == stem and rid not in solved:
                raise CampaignStop(f"run {rid} has a row but no solution line")
    return state


# One run in a new process

def child_command(job: dict) -> list[str]:
    return [sys.executable, "-m", "campaign.run", "--child", json.dumps(job)]


def launch(settings: Settings, job: dict, budget: float) -> tuple[dict | None, dict | None, float | None, str]:
    """Start a run process and wait for its messages.

    Returns the start message, the last message, the time since the start message
    when the process ended or was stopped, and a description of how it ended.
    """
    read_fd, write_fd = os.pipe()
    stderr_path = settings.output / "running.stderr"
    env = dict(os.environ)
    env.pop(TEST_METHODS_VARIABLE, None)
    env["CAMPAIGN_FD"] = str(write_fd)
    if settings.test_methods is not None:
        env[TEST_METHODS_VARIABLE] = str(settings.test_methods)
    launcher = subprocess.Popen(
        [sys.executable, "-I", "-S", "-c", LAUNCHER, str(write_fd), str(stderr_path), *child_command(job)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        pass_fds=(write_fd,), start_new_session=True, cwd=settings.root, env=env)
    os.close(write_fd)
    (settings.output / "running.pid").write_text(f"{launcher.pid}\n", encoding="utf-8")
    messages = queue.Queue()

    def read():
        with os.fdopen(read_fd, "rb") as stream:
            for line in stream:
                messages.put(line)
        messages.put(None)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    started, last, ended = None, None, "ended"
    start_clock = None
    deadline = time.monotonic() + settings.start_timeout
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                stop_group(launcher)
                ended = "killed" if started else "no start"
                break
            try:
                line = messages.get(timeout=left)
            except queue.Empty:
                continue
            if line is None:
                break
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                last = {"error": f"unreadable message from the run process: {line[:200]!r}"}
                continue
            if "start" in message:
                started = message["start"]
                start_clock = time.monotonic()
                deadline = start_clock + budget + settings.kill_margin
            else:
                last = message
        elapsed = None if start_clock is None else time.monotonic() - start_clock
        try:
            launcher.wait(timeout=30)
        except subprocess.TimeoutExpired:
            stop_group(launcher)
        if ended == "ended":
            ended = f"exit code {launcher.returncode}"
        return started, last, elapsed, ended
    finally:
        if launcher.poll() is None:
            stop_group(launcher)
        launcher.stdin.close()
        reader.join(timeout=5)
        (settings.output / "running.pid").unlink(missing_ok=True)


def kill_group(group: int) -> None:
    """Send SIGKILL to a process group that may already be gone.

    Linux answers ESRCH for a group that no longer exists. macOS also answers EPERM when
    every process left in the group is a zombie, that is, already dead and waiting to be
    collected by its parent. In both cases nothing is left to stop.
    """
    try:
        os.killpg(group, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def stop_group(launcher: subprocess.Popen) -> None:
    kill_group(launcher.pid)
    launcher.wait()


def stop_leftover(settings: Settings) -> None:
    """Rule R18: a run process left by a script that was killed is stopped at the next start."""
    path = settings.output / "running.pid"
    if not path.exists():
        return
    pid = int(path.read_text().strip())
    done = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True)
    if LAUNCHER_MARK in done.stdout:
        kill_group(pid)
        log(settings, "leftover", detail=f"stopped the process group {pid} of an earlier run")
    path.unlink()


def stderr_tail(settings: Settings) -> str:
    path = settings.output / "running.stderr"
    try:
        lines = [line for line in path.read_text(errors="replace").splitlines() if line.strip()]
    except OSError:
        return ""
    return lines[-1][:300] if lines else ""


def one_line(text: str) -> str:
    return " | ".join(part.strip() for part in str(text).splitlines() if part.strip())


def attempt(settings: Settings, plan_row: PlanRow, entry: dict) -> Outcome:
    """One attempt of one run (rules R11 to R16, R20, R21)."""
    budget = plan_row.time_limit
    job = {"method": plan_row.method, "file": str(instance_file(settings, entry)), "instance": plan_row.instance,
           "n": entry["n"], "m": entry["m"], "shuffle": plan_row.shuffle, "seed": plan_row.seed,
           "time_limit": budget}
    try:
        started, last, elapsed, ended = launch(settings, job, budget)
        detail = stderr_tail(settings)
    finally:
        (settings.output / "running.stderr").unlink(missing_ok=True)
    if last is not None and "fatal" in last:
        raise CampaignStop(f"{plan_row.run_id}: {last['fatal']}")
    setup = base = None
    if started:
        setup, base = started["setup_time"], started["base_memory_mb"]
    if ended == "killed":
        return Outcome("killed", time=elapsed, setup_time=setup, base_memory_mb=base,
                       error=f"stopped {settings.kill_margin:g} s after the end of its budget of {budget:g} s")
    if ended == "no start":
        return Outcome("crash", time=0.0, error=f"no start message within {settings.start_timeout:g} s")
    if last is not None and "end" in last:
        end = last["end"]
        return Outcome("ok", time=end["time"], setup_time=setup, base_memory_mb=base,
                       peak_memory_mb=end["peak_memory_mb"], result=end, n=end["n"], m=end["m"])
    if last is not None and "error" in last:
        if started is None:
            return Outcome("crash", time=0.0, peak_memory_mb=last.get("peak_memory_mb"),
                           error="before the method started: " + one_line(last["error"]))
        return Outcome("crash", time=last.get("time", elapsed), setup_time=setup, base_memory_mb=base,
                       peak_memory_mb=last.get("peak_memory_mb"), error=one_line(last["error"]))
    return Outcome("crash", time=elapsed if started else 0.0, setup_time=setup, base_memory_mb=base,
                   error=one_line(f"the run process ended without a result ({ended})"
                                  + (f": {detail}" if detail else "")))


def peak_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / MB if sys.platform == "darwin" else peak * 1024 / MB


def load_test_methods() -> None:
    """Tests only: replace methods of the registry in this run process (rule R34)."""
    from setcover.registry import METHODS

    test_methods = os.environ.get(TEST_METHODS_VARIABLE)
    if test_methods:
        namespace = {"__name__": "campaign_test_methods"}
        exec(compile(Path(test_methods).read_text(), test_methods, "exec"), namespace)
        METHODS.update(namespace.get("METHODS", {}))


def run_child(job: dict, channel) -> None:
    from setcover import instance as instance_module
    from setcover import io as instance_io
    from setcover.result import Result, verify
    from setcover.results import TRAJECTORY_METHODS
    from setcover.runner import run_instance

    def send(message):
        channel.write(json.dumps(message) + "\n")
        channel.flush()

    load_test_methods()
    try:
        setup_start = time.perf_counter()
        inst = instance_io.read_instance(job["file"])
        if (inst.name, inst.n, inst.m) != (job["instance"], job["n"], job["m"]):
            send({"fatal": f"the file gives {inst.name} with n = {inst.n}, m = {inst.m}; the manifest gives "
                           f"{job['instance']} with n = {job['n']}, m = {job['m']}"})
            return
        shuffled, perm = instance_module.shuffle_instance(inst, job["shuffle"])
        _ = shuffled.masks
        setup_time = time.perf_counter() - setup_start
    except Exception:
        send({"error": traceback.format_exc(limit=3), "peak_memory_mb": peak_mb()})
        return
    send({"start": {"setup_time": setup_time, "base_memory_mb": peak_mb()}})
    method_start = time.perf_counter()
    try:
        record = run_instance(job["method"], shuffled, job["seed"], job["time_limit"])
    except Exception:
        send({"error": traceback.format_exc(limit=3), "time": time.perf_counter() - method_start,
              "peak_memory_mb": peak_mb()})
        return
    peak = peak_mb()
    extra = record["extra"] or {}
    valid, error = record["valid"], record["error"]
    selected = record["selected"]
    try:
        selected = [perm[j] for j in selected]
    except (IndexError, TypeError):
        if valid:
            valid, error = False, "a selected index cannot be written in the file order"
    if valid:
        try:
            verify(inst, Result(selected=selected, size=len(selected), status=record["status"]))
        except ValueError as e:
            valid, error = False, f"in the file order: {e}"
    nodes = extra.get("nodes") if job["method"] == "brute_force" else record["nodes"]
    trajectory = None
    if job["method"] in TRAJECTORY_METHODS:
        trajectory = extra.get("trajectory", [])
    send({"end": {
        "n": inst.n, "m": inst.m, "size": record["size"], "status": record["status"],
        "timed_out": bool(record["timed_out"]), "stop_reason": extra.get("reason"),
        "lower_bound": record["lower_bound"], "nodes": nodes, "best_time": extra.get("best_time"),
        "lp_time": extra.get("lp_time"), "time": record["time"], "valid": bool(valid), "error": error,
        "peak_memory_mb": peak, "selected": [int(j) for j in selected],
        "trajectory": trajectory}})


# Rows

def make_row(plan_row: PlanRow, entry: dict, outcome: Outcome, commit: str) -> dict:
    """A row of the data contract, section 1 (rules R2, R3, R22, R23, R26)."""
    row = {
        "run_id": plan_row.run_id, "experiment": plan_row.experiment, "method": plan_row.method,
        "instance": plan_row.instance, "family": entry["family"],
        "n": outcome.n if outcome.n is not None else entry["n"],
        "m": outcome.m if outcome.m is not None else entry["m"],
        "p": entry["p"], "density": entry["density"], "shuffle": plan_row.shuffle, "seed": plan_row.seed,
        "time_limit": plan_row.time_limit, "run_status": outcome.run_status, "time": outcome.time,
        "setup_time": outcome.setup_time, "base_memory_mb": outcome.base_memory_mb,
        "peak_memory_mb": outcome.peak_memory_mb, "error": outcome.error, "commit": commit,
        "size": None, "status": None, "timed_out": None, "stop_reason": None, "lower_bound": None,
        "nodes": None, "best_time": None, "lp_time": None, "valid": None,
    }
    if outcome.run_status == "ok":
        end = outcome.result
        row.update(size=None if end["status"] == "none" else end["size"], status=end["status"],
                   timed_out=end["timed_out"], stop_reason=end["stop_reason"],
                   lower_bound=end["lower_bound"], nodes=end["nodes"], best_time=end["best_time"],
                   lp_time=end["lp_time"], valid=end["valid"], error=None if end["valid"] else end["error"])
    return {k: cell(v) for k, v in row.items()}


def record(settings: Settings, state: State, plan_row: PlanRow, entry: dict, outcome: Outcome,
           commit: str) -> dict:
    """Check the row and its solution line, then write the solution line before the row."""
    from setcover.results import ContractError, RUN_COLUMNS, check_solutions, parse_run

    row = make_row(plan_row, entry, outcome, commit)
    try:
        parsed = parse_run(row, allow_invalid=True)
    except ContractError as e:
        raise CampaignStop(f"{plan_row.run_id}: the row breaks the data contract: {e}") from None
    name = output_name(plan_row.experiment)
    if outcome.run_status == "ok":
        end = outcome.result
        solution = {"run_id": plan_row.run_id, "selected": end["selected"]}
        if end["trajectory"] is not None:
            solution["trajectory"] = end["trajectory"]
        if parsed["valid"]:
            try:
                check_solutions([parsed], {plan_row.run_id: {"selected": solution["selected"],
                                                              "trajectory": solution.get("trajectory")}})
            except ContractError as e:
                raise CampaignStop(f"{plan_row.run_id}: the solution breaks the data contract: {e}") from None
        write_line(settings.output / f"{name}-solutions.jsonl", json.dumps(solution))
    append_row(settings.output / f"{name}.csv", row, RUN_COLUMNS)
    state.rows[plan_row.run_id] = parsed
    if plan_row.experiment != "calibration":
        state.last_run = plan_row.run_id
    log(settings, "row", run_id=plan_row.run_id, experiment=plan_row.experiment, run_status=outcome.run_status)
    if outcome.run_status == "ok" and not parsed["valid"]:
        log(settings, "stop", reason=f"invalid result of {plan_row.run_id}: {parsed['error']}")
        raise CampaignStop(f"{plan_row.run_id} returned an invalid result ({parsed['error']}). Its row is "
                           f"written. Fix the bug, move the affected runs with --invalidate, then restart.")
    return parsed


def run_with_retry(settings: Settings, plan_row: PlanRow, entry: dict) -> Outcome:
    """Rule R17: a crash is repeated once; every attempt is in the log."""
    outcome = attempt(settings, plan_row, entry)
    log(settings, "attempt", run_id=plan_row.run_id, number=1, run_status=outcome.run_status, error=outcome.error)
    if outcome.run_status == "crash":
        outcome = attempt(settings, plan_row, entry)
        log(settings, "attempt", run_id=plan_row.run_id, number=2, run_status=outcome.run_status,
            error=outcome.error)
    return outcome


# Rule for skipping larger sizes (R30)

def skip_key(plan_row: PlanRow, entry: dict):
    """(method, p, m/n) for the exact methods of Q1-A and Q1-B, None for the other runs."""
    from setcover.results import method_kind

    if plan_row.experiment not in ("Q1-A", "Q1-B") or method_kind(plan_row.method) != "exact":
        return None
    return plan_row.method, entry["p"], entry["m"] / entry["n"]


def should_skip(previous: list[dict]) -> bool:
    """Decide before a size starts, from the rows of the previous size of the same key.

    previous is empty for the smallest size. A not_run row means that the previous size
    was already skipped, so this one is skipped too. Otherwise the size is skipped when
    more than half of the previous size failed.
    """
    from setcover.results import is_failure

    if not previous:
        return False
    if any(r["run_status"] == "not_run" for r in previous):
        return True
    return 2 * sum(is_failure(r) for r in previous) > len(previous)


def previous_size_rows(plan: list[PlanRow], manifest: dict, state: State, plan_row: PlanRow) -> list[dict]:
    key = skip_key(plan_row, manifest[plan_row.instance])
    size = manifest[plan_row.instance]["n"]
    same = [r for r in plan if skip_key(r, manifest[r.instance]) == key]
    smaller = [manifest[r.instance]["n"] for r in same if manifest[r.instance]["n"] < size]
    if not smaller:
        return []
    below = max(smaller)
    rows = []
    for r in same:
        if manifest[r.instance]["n"] == below:
            if r.run_id not in state.rows:
                raise CampaignStop(f"{plan_row.run_id}: run {r.run_id} of the previous size has no row; "
                                   f"the plan is not sorted by size")
            rows.append(state.rows[r.run_id])
    return rows


# Calibration (R31)

def calibration_rows(output: Path) -> list[dict]:
    from setcover.results import RUN_COLUMNS

    path = output / "calibration.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != RUN_COLUMNS:
            raise CampaignStop(f"{path}: the columns are not those of the data contract")
        return list(reader)


def calibrate(settings: Settings, state: State, manifest: dict, commit: str, when: str) -> None:
    budget = settings.calibration_budget
    if budget is None:
        budget = json.loads((settings.root / "campaign/budgets.json").read_text())["calibration"]
    rows = calibration_rows(settings.output)
    per_repeat = len(settings.calibration_runs)
    per_point = per_repeat * settings.calibration_repeats
    if len(rows) % per_point:
        keep = len(rows) - len(rows) % per_point
        partial = [r["run_id"] for r in rows[keep:]]
        move_rows(settings, partial, "calibration interrupted before its end")
        for rid in partial:
            state.rows.pop(rid, None)
        rows = rows[:keep]
    numbers = [int(r["run_id"].split("-")[1]) for r in rows] + invalidated_calibration_numbers(settings)
    number = max(numbers, default=0)
    sums, written = [], []
    for _ in range(settings.calibration_repeats):
        total = 0.0
        for method, name in settings.calibration_runs:
            number += 1
            plan_row = PlanRow(f"calibration-{number:05d}", "calibration", method, name, 0, 1000, float(budget))
            outcome = attempt(settings, plan_row, manifest[name])
            record(settings, state, plan_row, manifest[name], outcome, commit)
            written.append(plan_row.run_id)
            if outcome.run_status != "ok":
                # Its time is not a time of the calibration: the whole calibration leaves calibration.csv,
                # so that it can never become the first calibration, which every later one is compared with.
                move_rows(settings, written, f"calibration run ended with {outcome.run_status}")
                for rid in written:
                    state.rows.pop(rid, None)
                log(settings, "stop", reason=f"calibration run {plan_row.run_id} ended with "
                                             f"{outcome.run_status}: {outcome.error}")
                raise CampaignStop(f"the calibration run {plan_row.run_id} did not end normally: {outcome.error}")
            total += outcome.time
        sums.append(total)
    value = statistics.median(sums)
    previous = calibration_values(calibration_rows(settings.output)[:-per_point], settings)
    first, ratio = drift(previous, value)
    good = ratio <= settings.calibration_threshold
    log(settings, "calibration", when=when, last_run=state.last_run, value=round(value, 6),
        first=round(first, 6), ratio=round(ratio, 4), ok=good)
    state.since_calibration = 0
    if not good:
        moved = runs_since_good_calibration(settings)
        move_with_dependents(settings, state, manifest, moved,
                             f"calibration {100 * ratio:+.1f} % slower than the first one")
        log(settings, "stop", reason=f"calibration {100 * ratio:+.1f} % slower than the first one; "
                                     f"{len(moved)} run(s) moved to invalidated/")
        raise CampaignStop(f"the calibration took {value:.3f} s, {100 * ratio:+.1f} % compared with the first "
                           f"one ({first:.3f} s). Check the machine. The {len(moved)} run(s) made since the last "
                           f"good calibration were moved to invalidated/ and will be made again.")


def drift(previous: list[float], value: float) -> tuple[float, float]:
    """The first calibration and the relative change of value against it.

    Every calibration is compared with the first one, never with the one before:
    a slow drift of a few per cent at each calibration must add up.
    """
    first = previous[0] if previous else value
    return first, value / first - 1


def calibration_values(rows: list[dict], settings: Settings) -> list[float]:
    per_repeat = len(settings.calibration_runs)
    per_point = per_repeat * settings.calibration_repeats
    values = []
    for start in range(0, len(rows) - len(rows) % per_point, per_point):
        chunk = rows[start:start + per_point]
        sums = [sum(float(r["time"]) for r in chunk[i:i + per_repeat]) for i in range(0, per_point, per_repeat)]
        values.append(statistics.median(sums))
    return values


def runs_since_good_calibration(settings: Settings) -> list[str]:
    """Rows written since the last good calibration, from the log."""
    since = []
    for entry in read_log(settings.output):
        if entry["event"] == "calibration" and entry["ok"]:
            since = []
        elif entry["event"] == "row" and entry["experiment"] != "calibration":
            since.append(entry["run_id"])
        elif entry["event"] == "invalidate":
            gone = set(entry["run_ids"])
            since = [rid for rid in since if rid not in gone]
    return since


# Moving runs to invalidated/ (decision D10)

def invalidated_calibration_numbers(settings: Settings) -> list[int]:
    path = settings.output / "invalidated" / "calibration.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return [int(r["run_id"].split("-")[1]) for r in csv.DictReader(stream)]


def move_rows(settings: Settings, run_ids: list[str], reason: str) -> None:
    """Move rows and their solution lines to invalidated/, with the reason."""
    from setcover.results import RUN_COLUMNS

    wanted = set(run_ids)
    if not wanted:
        return
    folder = settings.output / "invalidated"
    folder.mkdir(exist_ok=True)
    found = set()
    for path in experiment_files(settings.output) + [settings.output / "calibration.csv"]:
        if not path.exists():
            continue
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        leaving = [r for r in rows if r["run_id"] in wanted]
        if not leaving:
            continue
        for r in leaving:
            append_row(folder / path.name, {**r, "invalidated_reason": reason}, RUN_COLUMNS + ("invalidated_reason",))
        staying = [r for r in rows if r["run_id"] not in wanted]
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=RUN_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(staying)
        os.replace(temporary, path)
        found.update(r["run_id"] for r in leaving)
        solutions = path.with_name(path.stem + "-solutions.jsonl")
        if solutions.exists():
            lines = [line for line in solutions.read_text(encoding="utf-8").splitlines() if line.strip()]
            for line in lines:
                if json.loads(line)["run_id"] in wanted:
                    write_line(folder / solutions.name, line)
            temporary = solutions.with_suffix(".tmp")
            temporary.write_text("".join(line + "\n" for line in lines
                                         if json.loads(line)["run_id"] not in wanted), encoding="utf-8")
            os.replace(temporary, solutions)
    missing = wanted - found
    if missing:
        raise CampaignStop(f"no row for {sorted(missing)}")
    log(settings, "invalidate", run_ids=sorted(wanted), reason=reason)


def dependent_not_run(state: State, manifest: dict, run_ids: list[str]) -> list[str]:
    """not_run rows decided from a moved run: same plan, method, p and m/n, larger size."""
    extra = []
    for rid in run_ids:
        row = state.rows.get(rid)
        if row is None or row["experiment"] not in ("Q1-A", "Q1-B"):
            continue
        prefix = rid.split("-")[0]
        entry = manifest[row["instance"]]
        key = (row["method"], entry["p"], entry["m"] / entry["n"])
        for other_id, other in state.rows.items():
            if other["run_status"] != "not_run" or other_id.split("-")[0] != prefix or other_id in run_ids:
                continue
            other_entry = manifest[other["instance"]]
            if (other["method"], other_entry["p"], other_entry["m"] / other_entry["n"]) == key \
                    and other_entry["n"] > entry["n"]:
                extra.append(other_id)
    return sorted(set(extra))


def move_with_dependents(settings: Settings, state: State, manifest: dict, run_ids: list[str], reason: str) -> None:
    dependents = dependent_not_run(state, manifest, run_ids)
    move_rows(settings, list(run_ids) + dependents, reason)
    for rid in list(run_ids) + dependents:
        state.rows.pop(rid, None)


# Features of Q4 (R33)

def features_child(job: dict, channel) -> None:
    """Compute the features of section 6 of the contract on the file order.

    feature_time starts after reading the file and building the masks, like the time of
    a run. The probe is a run of branch and bound v2 with a budget of 0.1 s (decision D9).
    """
    import numpy as np

    from setcover import io as instance_io
    from setcover.bounds import counting_bound
    from setcover.registry import METHODS
    from setcover.result import verify

    def send(message):
        channel.write(json.dumps(message) + "\n")
        channel.flush()

    load_test_methods()
    try:
        inst = instance_io.read_instance(job["file"])
        if (inst.name, inst.n, inst.m) != (job["instance"], job["n"], job["m"]):
            send({"fatal": f"the file gives {inst.name} with n = {inst.n}, m = {inst.m}; the manifest gives "
                           f"{job['instance']} with n = {job['n']}, m = {job['m']}"})
            return
        _ = inst.masks
        send({"start": {"setup_time": 0.0, "base_memory_mb": peak_mb()}})
        start = time.perf_counter()
        sizes = np.array([len(s) for s in inst.sets], dtype=float)
        freqs = np.array([len(c) for c in inst.covering], dtype=float)
        unique = int(np.sum(freqs == 1))
        bound = counting_bound(inst)
        greedy = METHODS["greedy"](inst, job["time_limit"], np.random.default_rng(1000))
        probe = METHODS["branch_and_bound_v2"](inst, job["probe_budget"], np.random.default_rng(1000))
        feature_time = time.perf_counter() - start
        verify(inst, greedy)
        verify(inst, probe)
    except Exception:
        send({"error": traceback.format_exc(limit=3)})
        return
    if greedy.status == "none":
        send({"fatal": f"greedy finds no cover of {inst.name}"})
        return
    send({"features": {
        "instance": inst.name, "n": inst.n, "m": inst.m, "m_over_n": inst.m / inst.n,
        "size_min": float(sizes.min()), "size_mean": float(sizes.mean()), "size_max": float(sizes.max()),
        "size_std": float(sizes.std()), "freq_min": float(freqs.min()), "freq_mean": float(freqs.mean()),
        "freq_max": float(freqs.max()), "freq_std": float(freqs.std()), "unique_elements": unique,
        "counting_bound": bound, "greedy_size": greedy.size, "greedy_ratio": greedy.size / bound,
        "probe_nodes": probe.nodes or 0, "probe_status": "presolved" if probe.status == "optimal" else "ok",
        "feature_time": feature_time}})


def run_features(plan_paths: list[Path], settings: Settings, commit: str, probe_budget: float = 0.1) -> None:
    """One row of results/<folder>/features.csv per instance of the plans, each in a new process."""
    held = lock(settings.output)
    try:
        _run_features(plan_paths, settings, commit, probe_budget)
    finally:
        held.close()


def _run_features(plan_paths: list[Path], settings: Settings, commit: str, probe_budget: float) -> None:
    from setcover.results import FEATURE_COLUMNS, read_features, read_manifest

    check_environment(settings.output, environment())
    stop_leftover(settings)
    manifest = read_manifest(settings.manifest)
    names = []
    for path in plan_paths:
        for plan_row in load_plan(path, manifest):
            if plan_row.instance not in names:
                names.append(plan_row.instance)
    path = settings.output / "features.csv"
    cut_partial_line(path)
    done = read_features(path) if path.exists() and path.stat().st_size else {}
    log(settings, "start", features=len(names), done=len(done), commit=commit)
    for name in names:
        if name in done:
            continue
        entry = manifest[name]
        job = {"features": True, "file": str(instance_file(settings, entry)), "instance": name,
               "n": entry["n"], "m": entry["m"], "time_limit": 10.0, "probe_budget": probe_budget}
        try:
            started, last, _, ended = launch(settings, job, probe_budget)
        finally:
            (settings.output / "running.stderr").unlink(missing_ok=True)
        if last is None or "features" not in last:
            reason = (last or {}).get("fatal") or (last or {}).get("error") or ended
            log(settings, "stop", reason=f"features of {name}: {one_line(reason)}")
            raise CampaignStop(f"the features of {name} could not be computed: {one_line(reason)}")
        values = {**last["features"], "density": entry["density"], "commit": commit}
        append_row(path, {k: cell(v) for k, v in values.items()}, FEATURE_COLUMNS)
        log(settings, "features", instance=name)
    read_features(path)
    log(settings, "end", detail="every instance of the plans has its features")


# The campaign

def check_reference_first(settings: Settings, state: State, manifest: dict) -> None:
    """Rule R32: the reference runs on the benchmarks and halls have a row before any other run."""
    plan = load_plan(settings.reference_plan, manifest)
    missing = [r.run_id for r in plan
               if manifest[r.instance]["group"] in ("benchmark", "camera") and r.run_id not in state.rows]
    if missing:
        raise CampaignStop(f"{len(missing)} reference run(s) on the benchmarks and halls have no row yet, "
                           f"e.g. {missing[0]}: run campaign/plans/reference.csv first")


def run_plans(plan_paths: list[Path], settings: Settings, commit: str) -> None:
    held = lock(settings.output)
    try:
        _run_plans(plan_paths, settings, commit)
    finally:
        held.close()


def _run_plans(plan_paths: list[Path], settings: Settings, commit: str) -> None:
    from setcover.io import read_instance
    from setcover.results import read_manifest

    check_environment(settings.output, environment())
    stop_leftover(settings)
    manifest = read_manifest(settings.manifest)
    plans = [(Path(p), load_plan(p, manifest)) for p in plan_paths]
    state = load_state(settings)
    log(settings, "start", plans=[str(p) for p, _ in plans], commit=commit, rows=len(state.rows))
    remaining = [(p, plan) for p, plan in plans if any(r.run_id not in state.rows for r in plan)]
    if not remaining:
        log(settings, "end", detail="nothing left to run")
        return
    calibrate(settings, state, manifest, commit, "start")
    for path, plan in remaining:
        if not settings.pilot and path.resolve() != settings.reference_plan.resolve():
            check_reference_first(settings, state, manifest)
        for plan_row in plan:
            if plan_row.run_id in state.rows:
                continue
            entry = manifest[plan_row.instance]
            if skip_key(plan_row, entry) is not None and should_skip(
                    previous_size_rows(plan, manifest, state, plan_row)):
                inst = read_instance(instance_file(settings, entry))
                if (inst.name, inst.n, inst.m) != (plan_row.instance, entry["n"], entry["m"]):
                    raise CampaignStop(f"{plan_row.run_id}: the file of {plan_row.instance} does not match "
                                       f"the manifest")
                record(settings, state, plan_row, entry, Outcome("not_run", n=inst.n, m=inst.m), commit)
                continue
            outcome = run_with_retry(settings, plan_row, entry)
            record(settings, state, plan_row, entry, outcome, commit)
            state.made += 1
            state.since_calibration += 1
            if state.made % settings.calibration_every == 0:
                calibrate(settings, state, manifest, commit, f"after {state.made} runs")
        if state.since_calibration:
            calibrate(settings, state, manifest, commit, f"end of {path.name}")
    log(settings, "end", detail="every run of the plans has a row")


def invalidate(run_ids: list[str], reason: str, settings: Settings) -> None:
    """Move runs to invalidated/ by hand, for example after a bug found by an invalid result."""
    from setcover.results import parse_run, read_manifest

    held = lock(settings.output)
    try:
        manifest = read_manifest(settings.manifest)
        for path in sorted(settings.output.glob("*.csv")) + sorted(settings.output.glob("*-solutions.jsonl")):
            if cut_partial_line(path):
                log(settings, "repair", file=path.name, detail="removed a last line cut during a write")
        state = State()
        for path in experiment_files(settings.output):
            with path.open(encoding="utf-8", newline="") as stream:
                for raw in csv.DictReader(stream):
                    state.rows[raw["run_id"]] = parse_run(raw, allow_invalid=True)
        move_with_dependents(settings, state, manifest, run_ids, reason)
    finally:
        held.close()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Execute the plans of the campaign")
    parser.add_argument("plans", nargs="*", type=Path, help="plan files, run in the order given")
    parser.add_argument("--pilot", action="store_true", help="pilot: results go to results/pilot/")
    parser.add_argument("--features", action="store_true", help="compute the features of the instances of the plans")
    parser.add_argument("--invalidate", nargs="+", metavar="RUN_ID", help="move runs to invalidated/")
    parser.add_argument("--reason", help="why the runs are moved (with --invalidate)")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.child is not None:
        job = json.loads(args.child)
        with os.fdopen(int(os.environ["CAMPAIGN_FD"]), "w") as channel:
            (features_child if job.get("features") else run_child)(job, channel)
        return
    if os.environ.get(TEST_METHODS_VARIABLE):
        parser.error(f"{TEST_METHODS_VARIABLE} is set: it is for the tests only")
    settings = Settings(output=ROOT / ("results/pilot" if args.pilot else "results/raw"), pilot=args.pilot)
    try:
        if args.invalidate:
            if not args.reason:
                parser.error("--invalidate needs --reason")
            invalidate(args.invalidate, args.reason, settings)
            return
        if not args.plans:
            parser.error("give at least one plan")
        for path in args.plans:
            in_pilot = path.resolve().parent == (ROOT / "campaign/plans/pilot").resolve()
            if in_pilot != args.pilot:
                parser.error(f"{path}: plans of campaign/plans/pilot/ run with --pilot, and only they do")
        import numpy
        import scipy
        check_pins(pinned_versions(ROOT / "pyproject.toml"),
                   {"numpy": numpy.__version__, "scipy": scipy.__version__}, args.pilot)
        commit = frozen_commit(ROOT, args.pilot)
        if args.features:
            run_features(args.plans, settings, commit)
        else:
            run_plans(args.plans, settings, commit)
    except CampaignStop as stop:
        print(f"Campaign stopped: {stop}", file=sys.stderr)
        raise SystemExit(1)
    except KeyboardInterrupt:
        print("Interrupted. The run in progress was stopped and has no row; "
              "the same command resumes the campaign.", file=sys.stderr)
        raise SystemExit(130)


if __name__ == "__main__":
    main()
