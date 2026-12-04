"""Read the files of the data contract and compute the values of its section 7.

The data contract (doc/data-contract.md) fixes the format of the files written
by the campaign and the definitions of the values computed from them. Every
analysis script uses this module instead of its own copy of these rules, so
that all sections of the report give the same numbers.

Two principles:
- every rule of the contract is checked when a file is read;
- a case that the contract does not settle raises ContractError instead of
  guessing a value. The contract is then completed, not this module.

The module only reads and derives values. Statistical tests are in
setcover.stats, figures in analysis/plotting.py, and the rules of one
hypothesis stay in the script of its question.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from setcover.registry import METHODS


class ContractError(ValueError):
    """A file or a value that does not follow the data contract."""


# ----------------------------------------------------------------------------
# Values allowed by the contract
# ----------------------------------------------------------------------------

EXPERIMENTS = ("Q1-A", "Q1-B", "Q1-C", "Q2", "Q3-B", "Q3-C", "Q4", "Q5", "reference", "calibration")
FAMILIES = ("e", "clr", "cyc", "sts", "generated", "camera")
GROUPS = ("q1a", "q1b", "q3c", "q4-extra", "benchmark", "camera")
GENERATED_GROUPS = ("q1a", "q1b", "q3c", "q4-extra")
Q4_GROUPS = ("q1a", "q1b", "q4-extra")
RUN_STATUSES = ("ok", "killed", "crash", "not_run")
STATUSES = ("optimal", "feasible", "none")
STOP_REASONS = ("infeasible", "memory_limit", "too_large")
REFERENCE_TYPES = ("optimal", "best_known", "lp_bound")
PROBE_STATUSES = ("ok", "presolved")
N_FOLDS = 5

# Methods of each kind (decision B2). A method of the registry missing here is an error.
EXACT = ("brute_force", "dp_bottom_up", "dp_memoized", "branch_and_bound", "branch_and_bound_v2")
HEURISTIC = ("greedy", "greedy_random", "greedy_clean", "rwls", "simulated_annealing")
REFERENCE_METHODS = ("highs",)
OTHER = ("trivial",)
TRAJECTORY_METHODS = ("rwls", "simulated_annealing", "branch_and_bound_v2")

OVERRUN_MARGIN = 1.0      # seconds after the budget (contract, section 7)
TIME_TOLERANCE = 0.01     # seconds, between best_time and time, which are measured by two clocks
FLOAT_TOLERANCE = 1e-6    # last point of a trajectory and best_time come from the same value

RUN_COLUMNS = (
    "run_id", "experiment", "method", "instance", "family", "n", "m", "p", "density", "shuffle",
    "seed", "time_limit", "size", "status", "timed_out", "stop_reason", "run_status", "lower_bound",
    "nodes", "best_time", "lp_time", "time", "setup_time", "base_memory_mb", "peak_memory_mb",
    "valid", "error", "commit",
)
MANIFEST_COLUMNS = ("instance", "file", "family", "group", "block", "n", "m", "p", "seed", "density")
REFERENCE_COLUMNS = ("instance", "type", "value", "source")
FOLD_COLUMNS = ("instance", "fold")
FEATURE_COLUMNS = (
    "instance", "n", "m", "m_over_n", "density", "size_min", "size_mean", "size_max", "size_std",
    "freq_min", "freq_mean", "freq_max", "freq_std", "unique_elements", "counting_bound",
    "greedy_size", "greedy_ratio", "probe_nodes", "probe_status", "feature_time", "commit",
)

# Columns filled by the code of the method: empty unless run_status is ok.
_RESULT_COLUMNS = ("size", "status", "timed_out", "stop_reason", "lower_bound", "nodes",
                   "best_time", "lp_time", "valid")


def method_kind(method: str) -> str:
    """exact, heuristic, reference or other."""
    for kind, names in (("exact", EXACT), ("heuristic", HEURISTIC),
                        ("reference", REFERENCE_METHODS), ("other", OTHER)):
        if method in names:
            return kind
    raise ContractError(f"method {method!r} has no kind: add it to setcover.results")


# ----------------------------------------------------------------------------
# Reading cells
# ----------------------------------------------------------------------------

def _read_rows(path: Path, columns: Iterable[str]) -> list[dict]:
    path = Path(path)
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = [c for c in columns if c not in (reader.fieldnames or [])]
        if missing:
            raise ContractError(f"{path.name}: missing columns {missing}")
        return list(reader)


def _empty(cell) -> bool:
    return cell is None or cell == ""


def _int(cell, column: str, where: str, minimum: int | None = None) -> int:
    try:
        value = int(cell)
    except (TypeError, ValueError):
        raise ContractError(f"{where}: {column} is {cell!r}, not an integer") from None
    if minimum is not None and value < minimum:
        raise ContractError(f"{where}: {column} is {value}, below {minimum}")
    return value


def _float(cell, column: str, where: str, minimum: float | None = None, positive=False) -> float:
    try:
        value = float(cell)
    except (TypeError, ValueError):
        raise ContractError(f"{where}: {column} is {cell!r}, not a number") from None
    if not math.isfinite(value):
        raise ContractError(f"{where}: {column} is {cell!r}, not a finite number")
    if minimum is not None and value < minimum:
        raise ContractError(f"{where}: {column} is {value}, below {minimum}")
    if positive and value <= 0:
        raise ContractError(f"{where}: {column} is {value}, not positive")
    return value


def _bool(cell, column: str, where: str) -> bool:
    if cell not in ("0", "1"):
        raise ContractError(f"{where}: {column} is {cell!r}, not 0 or 1")
    return cell == "1"


def _choice(cell, column: str, where: str, allowed) -> str:
    if cell not in allowed:
        raise ContractError(f"{where}: {column} is {cell!r}, expected one of {list(allowed)}")
    return cell


def _need(row: dict, column: str, where: str, filled: bool, why: str) -> None:
    """A cell that must be filled (filled=True) or empty (filled=False)."""
    if filled and _empty(row[column]):
        raise ContractError(f"{where}: {column} is empty, but {why}")
    if not filled and not _empty(row[column]):
        raise ContractError(f"{where}: {column} is {row[column]!r}, but must be empty since {why}")


# ----------------------------------------------------------------------------
# Section 1: runs
# ----------------------------------------------------------------------------

def parse_run(row: dict, allow_invalid: bool = False) -> dict:
    """Check one row of results/raw/<experiment>.csv and return it with typed values.

    Empty cells become None. allow_invalid=False refuses a run whose cover
    failed the checker (valid = 0): the protocol stops the campaign on such a
    result, so it must never reach the analysis.
    """
    missing = [c for c in RUN_COLUMNS if c not in row]
    if missing:
        raise ContractError(f"run {row.get('run_id')!r}: missing columns {missing}")
    rid = row["run_id"]
    where = f"run {rid!r}"
    if _empty(rid):
        raise ContractError("a run has an empty run_id")
    for column in ("experiment", "method", "instance", "family", "n", "m", "density", "shuffle",
                   "seed", "time_limit", "run_status", "commit"):
        _need(row, column, where, True, "this column is never empty")

    out = {"run_id": rid, "instance": row["instance"], "commit": row["commit"]}
    out["experiment"] = _choice(row["experiment"], "experiment", where, EXPERIMENTS)
    out["method"] = _choice(row["method"], "method", where, tuple(METHODS))
    method_kind(out["method"])
    out["family"] = _choice(row["family"], "family", where, FAMILIES)
    out["n"] = _int(row["n"], "n", where, minimum=0)
    out["m"] = _int(row["m"], "m", where, minimum=0)
    generated = out["family"] == "generated"
    _need(row, "p", where, generated,
          "the instance is generated" if generated else "the instance is not generated")
    out["p"] = _float(row["p"], "p", where, minimum=0) if generated else None
    out["density"] = _float(row["density"], "density", where, minimum=0)
    out["shuffle"] = _int(row["shuffle"], "shuffle", where, minimum=0)
    out["seed"] = _int(row["seed"], "seed", where)
    if out["seed"] != 1000 + out["shuffle"]:
        raise ContractError(f"{where}: seed is {out['seed']}, expected 1000 + shuffle = {1000 + out['shuffle']}")
    out["time_limit"] = _float(row["time_limit"], "time_limit", where, positive=True)
    state = out["run_status"] = _choice(row["run_status"], "run_status", where, RUN_STATUSES)

    # Empty cells by run_status (contract, section 1)
    if state != "ok":
        for column in _RESULT_COLUMNS:
            _need(row, column, where, False, f"run_status is {state}")
    if state == "not_run":
        for column in ("time", "setup_time", "base_memory_mb", "peak_memory_mb", "error"):
            _need(row, column, where, False, "run_status is not_run")
    else:
        _need(row, "time", where, True, f"run_status is {state}")
    if state in ("ok", "killed"):
        for column in ("setup_time", "base_memory_mb"):
            _need(row, column, where, True, f"run_status is {state}")
    if state == "ok":
        _need(row, "peak_memory_mb", where, True, "run_status is ok")
    if state == "killed":
        _need(row, "peak_memory_mb", where, False, "run_status is killed")
    if state in ("killed", "crash"):
        _need(row, "error", where, True, f"run_status is {state}")

    def number(column, **bounds):
        return None if _empty(row[column]) else _float(row[column], column, where, **bounds)

    out["time"] = number("time", minimum=0)
    out["setup_time"] = number("setup_time", minimum=0)
    out["base_memory_mb"] = number("base_memory_mb", minimum=0)
    out["peak_memory_mb"] = number("peak_memory_mb", minimum=0)
    out["error"] = None if _empty(row["error"]) else row["error"]

    out.update(size=None, status=None, timed_out=None, stop_reason=None, lower_bound=None,
               nodes=None, best_time=None, lp_time=None, valid=None)
    if state == "ok":
        for column in ("status", "timed_out", "valid"):
            _need(row, column, where, True, "run_status is ok")
        status = out["status"] = _choice(row["status"], "status", where, STATUSES)
        out["timed_out"] = _bool(row["timed_out"], "timed_out", where)
        out["valid"] = _bool(row["valid"], "valid", where)
        _need(row, "size", where, status != "none",
              "the run returned a cover" if status != "none" else "status is none")
        if status != "none":
            out["size"] = _int(row["size"], "size", where, minimum=0)
            if out["size"] > out["m"]:
                raise ContractError(f"{where}: size {out['size']} is larger than m = {out['m']}")
        if not _empty(row["stop_reason"]):
            out["stop_reason"] = _choice(row["stop_reason"], "stop_reason", where, STOP_REASONS)
        if not _empty(row["lower_bound"]):
            out["lower_bound"] = _int(row["lower_bound"], "lower_bound", where, minimum=0)
            if out["size"] is not None and out["lower_bound"] > out["size"]:
                raise ContractError(f"{where}: lower_bound {out['lower_bound']} is above the size {out['size']}")
        if not _empty(row["nodes"]):
            out["nodes"] = _int(row["nodes"], "nodes", where, minimum=0)
        out["best_time"] = number("best_time", minimum=0)
        out["lp_time"] = number("lp_time", minimum=0)
        if out["best_time"] is not None:
            if out["size"] is None:
                raise ContractError(f"{where}: best_time is given but the run returned no cover")
            if out["best_time"] > out["time"] + TIME_TOLERANCE:
                raise ContractError(f"{where}: best_time {out['best_time']} is after the end of the run ({out['time']})")
        _need(row, "error", where, not out["valid"],
              "the run is invalid" if not out["valid"] else "the run is valid")
        if not out["valid"] and not allow_invalid:
            raise ContractError(f"{where}: invalid result ({row['error']}); the protocol stops the campaign on it")
    return out


def read_runs(paths: Iterable[str | Path], allow_invalid: bool = False) -> list[dict]:
    """Read and check one or more results/raw/<experiment>.csv, in the order given."""
    runs, seen = [], set()
    for path in paths:
        for row in _read_rows(Path(path), RUN_COLUMNS):
            run = parse_run(row, allow_invalid)
            if run["run_id"] in seen:
                raise ContractError(f"run {run['run_id']!r} appears twice")
            seen.add(run["run_id"])
            runs.append(run)
    return runs


# ----------------------------------------------------------------------------
# Section 2: solutions
# ----------------------------------------------------------------------------

def read_solutions(paths: Iterable[str | Path]) -> dict[str, dict]:
    """{run_id: {"selected": [...], "trajectory": [...] or None}} from the JSON Lines files."""
    out = {}
    for path in paths:
        path = Path(path)
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ContractError(f"{path.name}, line {number}: not JSON ({e})") from None
            rid = obj.get("run_id")
            if rid is None or "selected" not in obj:
                raise ContractError(f"{path.name}, line {number}: run_id and selected are required")
            if rid in out:
                raise ContractError(f"run {rid!r} has two solution lines")
            out[rid] = {"selected": obj["selected"], "trajectory": obj.get("trajectory")}
    return out


def check_solutions(runs: list[dict], solutions: dict[str, dict]) -> None:
    """One solution line for each run with run_status ok and none for the others (decision B5),
    and each line consistent with its run."""
    by_id = {r["run_id"]: r for r in runs}
    for rid in solutions:
        if rid not in by_id:
            raise ContractError(f"solution line for unknown run {rid!r}")
    for run in runs:
        rid, where = run["run_id"], f"run {run['run_id']!r}"
        if run["run_status"] != "ok":
            if rid in solutions:
                raise ContractError(f"{where}: run_status is {run['run_status']}, but it has a solution line")
            continue
        if rid not in solutions:
            raise ContractError(f"{where}: no solution line")
        sol = solutions[rid]
        selected = sol["selected"]
        if not isinstance(selected, list) or not all(isinstance(j, int) for j in selected):
            raise ContractError(f"{where}: selected must be a list of integers")
        if run["size"] is None:
            if selected:
                raise ContractError(f"{where}: no cover, but selected is not empty")
        else:
            if len(selected) != run["size"]:
                raise ContractError(f"{where}: {len(selected)} selected subsets, but size is {run['size']}")
            if len(set(selected)) != len(selected):
                raise ContractError(f"{where}: a subset is selected twice")
            if selected and (min(selected) < 0 or max(selected) >= run["m"]):
                raise ContractError(f"{where}: a selected index is outside 0..{run['m'] - 1}")
        _check_trajectory(run, sol.get("trajectory"), where)


def _check_trajectory(run: dict, traj, where: str) -> None:
    has_one = run["method"] in TRAJECTORY_METHODS
    if not has_one:
        if traj:
            raise ContractError(f"{where}: {run['method']} records no trajectory, but one is given")
        return
    if run["size"] is None:
        if traj:
            raise ContractError(f"{where}: no cover, but the trajectory is not empty")
        return
    if not traj:
        raise ContractError(f"{where}: {run['method']} must give a trajectory")
    previous_time, previous_size = -math.inf, math.inf
    for point in traj:
        if not (isinstance(point, list) and len(point) == 2):
            raise ContractError(f"{where}: a point of the trajectory is not [time, size]")
        t, s = point
        if t < previous_time:
            raise ContractError(f"{where}: the times of the trajectory decrease")
        if s >= previous_size:
            raise ContractError(f"{where}: the sizes of the trajectory do not strictly decrease")
        previous_time, previous_size = t, s
    if traj[0][0] < 0:
        raise ContractError(f"{where}: a time of the trajectory is negative")
    last_time, last_size = traj[-1]
    if last_size != run["size"] or (run["best_time"] is not None
                                    and abs(last_time - run["best_time"]) > FLOAT_TOLERANCE):
        raise ContractError(f"{where}: the last point {traj[-1]} is not (best_time, size) = "
                            f"({run['best_time']}, {run['size']})")
    if last_time > run["time"] + TIME_TOLERANCE:
        raise ContractError(f"{where}: the trajectory ends after the run ({last_time} > {run['time']})")


def check_covers(runs: list[dict], solutions: dict[str, dict], instance_files: dict[str, str | Path]) -> None:
    """Check that every selected cover covers its instance, read from its file."""
    from setcover.io import read_instance
    cache = {}
    for run in runs:
        if run["run_status"] != "ok" or run["size"] is None:
            continue
        name = run["instance"]
        if name not in cache:
            if name not in instance_files:
                raise ContractError(f"no file for instance {name!r}")
            cache[name] = read_instance(instance_files[name])
        inst = cache[name]
        covered = set()
        for j in solutions[run["run_id"]]["selected"]:
            covered.update(inst.sets[j])
        if len(covered) != inst.n:
            raise ContractError(f"run {run['run_id']!r}: {inst.n - len(covered)} element(s) not covered")


# ----------------------------------------------------------------------------
# Section 5: reference values
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Reference:
    value: int | None          # z_ref: the optimal value, otherwise the best known value
    kind: str | None           # "optimal", "best_known", or None if there is neither
    lb: int                    # LP bound, ceil(z_LP)


def read_references(path: str | Path) -> dict[str, Reference]:
    found = defaultdict(dict)
    for row in _read_rows(Path(path), REFERENCE_COLUMNS):
        instance = row["instance"]
        where = f"reference of {instance!r}"
        if _empty(instance):
            raise ContractError("a reference has an empty instance")
        kind = _choice(row["type"], "type", where, REFERENCE_TYPES)
        value = _int(row["value"], "value", where, minimum=1)
        if _empty(row["source"]):
            raise ContractError(f"{where}: source is empty")
        if kind in found[instance]:
            raise ContractError(f"{where}: type {kind} given twice")
        found[instance][kind] = value
    refs = {}
    for instance, values in found.items():
        where = f"reference of {instance!r}"
        if "optimal" in values and "best_known" in values:
            raise ContractError(f"{where}: both an optimal and a best known value")
        if "lp_bound" not in values:
            raise ContractError(f"{where}: no lp_bound, which exists for every instance")
        kind = "optimal" if "optimal" in values else ("best_known" if "best_known" in values else None)
        value = values.get(kind) if kind else None
        if value is not None and values["lp_bound"] > value:
            raise ContractError(f"{where}: lp_bound {values['lp_bound']} is above the reference value {value}")
        refs[instance] = Reference(value, kind, values["lp_bound"])
    return refs


def z_ref(refs: dict[str, Reference], instance: str, allow_missing: bool = False) -> int | None:
    """The reference value: optimal, otherwise best known, never the LP bound.

    An instance without one raises an error, unless allow_missing (decision B4,
    for the pilot only)."""
    if instance not in refs:
        if allow_missing:
            return None
        raise ContractError(f"instance {instance!r} is unknown in the reference values")
    value = refs[instance].value
    if value is None and not allow_missing:
        raise ContractError(f"instance {instance!r} has no reference value (only an LP bound)")
    return value


# ----------------------------------------------------------------------------
# Sections 3, 4 and 6: manifest, folds, features
# ----------------------------------------------------------------------------

def read_manifest(path: str | Path) -> dict[str, dict]:
    out = {}
    q1_blocks = {}
    for row in _read_rows(Path(path), MANIFEST_COLUMNS):
        name = row["instance"]
        where = f"manifest, {name!r}"
        for column in ("instance", "file", "family", "group", "block", "n", "m", "density"):
            _need(row, column, where, True, "this column is never empty")
        if name in out:
            raise ContractError(f"{where}: instance listed twice")
        family = _choice(row["family"], "family", where, FAMILIES)
        group = _choice(row["group"], "group", where, GROUPS)
        generated = family == "generated"
        if generated != (group in GENERATED_GROUPS):
            raise ContractError(f"{where}: family {family} does not match group {group}")
        for column in ("p", "seed"):
            _need(row, column, where, generated,
                  "the instance is generated" if generated else "the instance is not generated")
        entry = {"instance": name, "file": row["file"], "family": family, "group": group,
                 "block": row["block"], "n": _int(row["n"], "n", where, minimum=0),
                 "m": _int(row["m"], "m", where, minimum=0),
                 "p": _float(row["p"], "p", where, minimum=0) if generated else None,
                 "seed": _int(row["seed"], "seed", where) if generated else None,
                 "density": _float(row["density"], "density", where, minimum=0)}
        if group in ("q1a", "q1b"):
            setting = (entry["n"], entry["m"], entry["p"])
            block = q1_blocks.setdefault(setting, entry["block"])
            if block != entry["block"]:
                raise ContractError(f"{where}: block {entry['block']!r}, but the same setting "
                                    f"of Q1 is in block {block!r}")
        out[name] = entry
    return out


def read_folds(path: str | Path, manifest: dict[str, dict]) -> dict[str, int]:
    folds, block_fold = {}, {}
    for row in _read_rows(Path(path), FOLD_COLUMNS):
        name = row["instance"]
        where = f"folds, {name!r}"
        if name not in manifest or manifest[name]["group"] not in Q4_GROUPS:
            raise ContractError(f"{where}: not a generated instance of Q4")
        if name in folds:
            raise ContractError(f"{where}: instance listed twice")
        fold = _int(row["fold"], "fold", where)
        if not 1 <= fold <= N_FOLDS:
            raise ContractError(f"{where}: fold {fold} is not between 1 and {N_FOLDS}")
        block = manifest[name]["block"]
        if block_fold.setdefault(block, fold) != fold:
            raise ContractError(f"{where}: block {block!r} is split between folds")
        folds[name] = fold
    missing = [n for n, e in manifest.items() if e["group"] in Q4_GROUPS and n not in folds]
    if missing:
        raise ContractError(f"folds: {len(missing)} instance(s) of Q4 missing, e.g. {missing[:3]}")
    return folds


def read_features(path: str | Path) -> dict[str, dict]:
    out = {}
    for row in _read_rows(Path(path), FEATURE_COLUMNS):
        name = row["instance"]
        where = f"features, {name!r}"
        for column in FEATURE_COLUMNS:
            _need(row, column, where, True, "this column is never empty")
        if name in out:
            raise ContractError(f"{where}: instance listed twice")
        entry = {"instance": name, "commit": row["commit"],
                 "probe_status": _choice(row["probe_status"], "probe_status", where, PROBE_STATUSES)}
        for column in FEATURE_COLUMNS:
            if column not in entry:
                entry[column] = _float(row[column], column, where, minimum=0)
        out[name] = entry
    return out


# ----------------------------------------------------------------------------
# Section 7: values computed by the analysis
# ----------------------------------------------------------------------------

def gap(size: int | None, reference: int | None) -> float | None:
    """g = (size - z_ref) / z_ref. Negative when the cover beats a best known value."""
    if size is None or reference is None:
        return None
    return (size - reference) / reference


def gap_lb(size: int | None, lb: int | None) -> float | None:
    """g_LB = (size - LB) / LB."""
    if size is None or lb is None:
        return None
    return (size - lb) / lb


def is_overrun(run: dict) -> bool:
    """time > time_limit + 1. A run without time (not_run) is not an overrun."""
    return run["time"] is not None and run["time"] > run["time_limit"] + OVERRUN_MARGIN


def is_success(run: dict) -> bool:
    """run_status ok, status optimal and no overrun."""
    return run["run_status"] == "ok" and run["status"] == "optimal" and not is_overrun(run)


def is_failure(run: dict) -> bool:
    """A run that ended (ok, killed or crash) without success. not_run is neither."""
    return run["run_status"] in ("ok", "killed", "crash") and not is_success(run)


def counts_in_success_rate(run: dict) -> bool:
    return run["run_status"] != "not_run"


def usable_cover(run: dict) -> bool:
    """The cover of the run can be used in sizes and gaps.

    It needs run_status ok, a cover and valid = 1. The cover of a heuristic with
    an overrun is not used (contract, section 7); for an exact method, an
    overrun only means that the run is not a success."""
    if run["run_status"] != "ok" or run["size"] is None or not run["valid"]:
        return False
    return not (method_kind(run["method"]) == "heuristic" and is_overrun(run))


def reaches_reference(run: dict, reference: int) -> bool:
    return usable_cover(run) and run["size"] <= reference


def time_to_reference(run: dict, solution: dict | None, reference: int) -> float | None:
    """First time at which the best cover has at most z_ref subsets, read from the
    trajectory. For a method without trajectory, the time of the run (decision B1).
    None if the run does not reach the reference."""
    if not reaches_reference(run, reference):
        return None
    if run["method"] not in TRAJECTORY_METHODS:
        return run["time"]
    traj = (solution or {}).get("trajectory")
    if not traj:
        raise ContractError(f"run {run['run_id']!r}: the trajectory is needed to time the reference")
    for t, s in traj:
        if s <= reference:
            return t
    raise ContractError(f"run {run['run_id']!r}: the trajectory never reaches the size {run['size']}")


def memory_used(run: dict) -> float | None:
    if run["peak_memory_mb"] is None or run["base_memory_mb"] is None:
        return None
    return run["peak_memory_mb"] - run["base_memory_mb"]


@dataclass(frozen=True)
class InstanceValue:
    mean: float | None   # mean over the runs with a usable cover, None if there is none
    n_used: int          # runs with a usable cover
    n_runs: int          # all the runs of the group
    n_overruns: int

    @property
    def flagged(self) -> bool:
        """Some runs of the group have no usable cover (decision B3)."""
        return self.n_used < self.n_runs


def per_instance(runs: Iterable[dict], value: Callable[[dict], float]) -> dict[tuple, InstanceValue]:
    """Mean of value(run) per (experiment, method, instance), over the runs with a
    usable cover: the unit of the tests is the instance.

    The runs of an exact method on two orders are never averaged (decision B7),
    the file order is never averaged with the shuffles, and runs with different
    budgets are never mixed."""
    groups = defaultdict(list)
    for run in runs:
        groups[run["experiment"], run["method"], run["instance"]].append(run)
    out = {}
    for key, group in groups.items():
        budgets = {r["time_limit"] for r in group}
        if len(budgets) > 1:
            raise ContractError(f"{key}: runs with different budgets {sorted(budgets)}")
        shuffles = {r["shuffle"] for r in group}
        if method_kind(key[1]) == "exact" and len(shuffles) > 1:
            raise ContractError(f"{key}: an exact method on several orders; choose one order "
                                "before averaging")
        if 0 in shuffles and len(shuffles) > 1:
            raise ContractError(f"{key}: the file order mixed with shuffles; the run on the file "
                                "order measures the effect of the order and is never averaged")
        used = [r for r in group if usable_cover(r)]
        values = [value(r) for r in used]
        out[key] = InstanceValue(
            mean=sum(values) / len(values) if values else None,
            n_used=len(used), n_runs=len(group), n_overruns=sum(is_overrun(r) for r in group))
    return out


# ----------------------------------------------------------------------------
# Q4: the selector, simulated from the runs of 10 s
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class SelectorOutcome:
    proved: bool
    size: int | None     # cover at the reduced budget, None if there is none (decision B6)


def selector_outcome(run: dict, solution: dict | None, feature_time: float, probe_status: str,
                     budget: float = 10.0) -> SelectorOutcome:
    """What the chosen method would give with the budget minus the time of the features."""
    if probe_status == "presolved":
        return SelectorOutcome(True, None)
    if probe_status != "ok":
        raise ContractError(f"probe_status is {probe_status!r}")
    available = budget - feature_time
    if run["run_status"] == "ok" and run["status"] == "optimal" and run["time"] <= available:
        return SelectorOutcome(True, run["size"])
    if run["method"] not in TRAJECTORY_METHODS:
        raise ContractError(f"run {run['run_id']!r}: the selector needs a trajectory, "
                            f"{run['method']} records none")
    traj = (solution or {}).get("trajectory") or []
    sizes = [s for t, s in traj if t <= available]
    return SelectorOutcome(False, sizes[-1] if sizes else None)


def selector_score(outcome: SelectorOutcome, reference: int) -> float | None:
    """s = 1 if proved, -g otherwise; None without a cover (the rule 'No cover' applies)."""
    if outcome.proved:
        return 1.0
    if outcome.size is None:
        return None
    return -gap(outcome.size, reference)


def lp_check(run: dict, feature_time: float, budget: float = 10.0, share: float = 0.2) -> bool:
    """True if the LP relaxation of branch and bound v2 ended before share * (budget - t_f),
    so that reading the run of 10 s at budget - t_f is exact."""
    if run["lp_time"] is None:
        raise ContractError(f"run {run['run_id']!r}: lp_time is needed for the check of the selector")
    return run["lp_time"] < share * (budget - feature_time)