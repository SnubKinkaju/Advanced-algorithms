"""End-to-end trial of the campaign tools on real plans, before the pilot.

Usage, from the root of the repository:
    python -m campaign.trial

The trial checks that the tools work together: the plans, run.py, the files of the data
contract, make_references.py, the readers of results.py and the analysis scripts. It does
not check that the campaign holds over hours with the real budgets: that is the pilot.
The cases inside each tool (crash, killed run, restart...) are covered by the tests.

Rows of the trial, taken from the committed plans of phase 1:
- reference: every run on a benchmark or a camera hall, HiGHS capped at 10 s and RWLS at
  5 s, so that the four ways make_references.py sets a value all occur, and one run of
  z_best on Q3-C (shuffle 11);
- Q1-A, Q1-B, Q1-C, Q2, Q3-C, Q4: one row per method on the smallest instance; in Q2, one
  more row on shuffle 1;
- Q1-A also gets a chain of brute force runs (p = 0.1, n = 10 to 25, two instances per
  size, budget 0.01 s), so that the rule for skipping larger sizes writes not_run rows;
- Q5: one row per method on camera_small, and the exact methods that the plan runs on
  camera_fov_small (both versions of branch and bound), which stop on their budget;
- the features of the instances of the plan Q4 of the trial.
Every budget is capped at 2 s, except the reference runs above.

Everything goes to results/scratch/trial/, which git ignores, and is deleted at the start.
The analysis scripts of the team are only run and observed: their result is reported, not
judged. The summary is printed and written to results/scratch/trial/summary.txt.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import time
from pathlib import Path

from campaign.run import CampaignStop, PLAN_COLUMNS, Settings, frozen_commit, run_features, run_plans

ROOT = Path(__file__).resolve().parent.parent
PLANS = ROOT / "campaign/plans"
OUTPUT = ROOT / "results/scratch/trial"
CAP = 2.0
REFERENCE_CAPS = {"highs": 10.0, "rwls": 5.0}
EXACT = ("brute_force", "dp_bottom_up", "dp_memoized", "branch_and_bound", "branch_and_bound_v2")
CHAIN = {"method": "brute_force", "p": 0.1, "sizes": (10, 15, 20, 25), "per_size": 2, "budget": 0.01}
EXPERIMENT_PLANS = ("q1a", "q1b", "q1c", "q2", "q3c", "q4", "q5")


def read_plan(name: str, plans: Path = PLANS) -> list[dict]:
    with (plans / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def capped(row: dict, budget: float) -> dict:
    return {**row, "time_limit": repr(min(float(row["time_limit"]), budget))}


def smallest(rows: list[dict], manifest: dict, method: str, instance: str | None = None,
             shuffle: int | None = None) -> dict | None:
    """The row of a method on its smallest instance (n times m), lowest shuffle first, then plan order."""
    found = [(manifest[r["instance"]]["n"] * manifest[r["instance"]]["m"], int(r["shuffle"]), number, r)
             for number, r in enumerate(rows) if r["method"] == method
             and (instance is None or r["instance"] == instance)
             and (shuffle is None or int(r["shuffle"]) == shuffle)]
    return min(found, key=lambda f: f[:3])[3] if found else None


def one_per_method(rows: list[dict], manifest: dict, instance: str | None = None) -> list[dict]:
    methods = sorted({r["method"] for r in rows})
    picked = [smallest(rows, manifest, m, instance) for m in methods]
    return [capped(r, CAP) for r in picked if r is not None]


def reference_rows(rows: list[dict], manifest: dict) -> list[dict]:
    chosen = [capped(r, REFERENCE_CAPS[r["method"]]) for r in rows
              if manifest[r["instance"]]["group"] in ("benchmark", "camera")]
    z_best = [r for r in rows if manifest[r["instance"]]["group"] == "q3c"]
    if z_best:
        chosen.append(capped(z_best[0], REFERENCE_CAPS["rwls"]))
    return chosen


def chain_rows(rows: list[dict], manifest: dict) -> list[dict]:
    chain = []
    for size in CHAIN["sizes"]:
        same = [r for r in rows if r["method"] == CHAIN["method"] and int(r["shuffle"]) == 0
                and manifest[r["instance"]]["n"] == size and manifest[r["instance"]]["p"] == CHAIN["p"]]
        chain += [capped(r, CHAIN["budget"]) for r in same[:CHAIN["per_size"]]]
    return chain


def by_size(rows: list[dict], manifest: dict) -> list[dict]:
    """Sorted by n, as the plans of Q1 are, so that the rule for larger sizes can decide."""
    return sorted(rows, key=lambda r: manifest[r["instance"]]["n"])


def unique(rows: list[dict]) -> list[dict]:
    """One row per (method, instance, shuffle); the first one wins."""
    seen, out = set(), []
    for r in rows:
        key = (r["method"], r["instance"], r["shuffle"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def trial_plans(manifest: dict, plans: Path = PLANS) -> dict[str, list[dict]]:
    """Rows of each plan of the trial, by plan name."""
    out = {"reference": reference_rows(read_plan("reference", plans), manifest)}
    for name in EXPERIMENT_PLANS:
        rows = read_plan(name, plans)
        if name == "q5":
            fov = [capped(r, CAP) for m in EXACT
                   if (r := smallest(rows, manifest, m, instance="camera_fov_small")) is not None]
            chosen = one_per_method(rows, manifest, instance="camera_small") + fov
        else:
            chosen = one_per_method(rows, manifest)
        if name == "q1a":
            chosen = by_size(unique(chain_rows(rows, manifest) + chosen), manifest)
        if name in ("q1b", "q1c"):
            chosen = by_size(chosen, manifest)
        if name == "q2":
            extra = smallest(rows, manifest, "greedy", shuffle=1)
            if extra is not None:
                chosen.append(capped(extra, CAP))
        out[name] = unique(chosen)
    return out


def write_plans(plans: dict[str, list[dict]], folder: Path) -> dict[str, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, rows in plans.items():
        path = folder / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=PLAN_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows({c: r[c] for c in PLAN_COLUMNS} for r in rows)
        paths[name] = path
    return paths


class Summary:
    def __init__(self):
        self.lines, self.failed = [], False

    def step(self, name: str, ok: bool, detail: str = "", judged: bool = True) -> None:
        mark = "OK  " if ok else ("FAIL" if judged else "SEEN")
        self.lines.append(f"[{mark}] {name}" + (f": {detail}" if detail else ""))
        print(self.lines[-1], flush=True)
        if judged and not ok:
            self.failed = True


def check_files(raw: Path, reference: Path, manifest: dict, summary: Summary) -> None:
    """The readers of results.py on every file, and the cases the trial is meant to produce."""
    from setcover.results import (check_covers, check_solutions, per_instance, read_features, read_references,
                                  read_runs, read_solutions)

    # features.csv sits in the same folder but holds instances, not runs: read the run files by name.
    runs = read_runs(sorted(p for p in raw.glob("*.csv") if p.name != "features.csv"))
    solutions = read_solutions(sorted(raw.glob("*-solutions.jsonl")))
    check_solutions(runs, solutions)
    check_covers(runs, solutions, {n: ROOT / e["file"] for n, e in manifest.items()})
    summary.step("results.py reads every run and checks every cover", True,
                 f"{len(runs)} rows, {len(solutions)} solutions")
    refs = read_references(reference)
    summary.step("results.py reads the reference values", True, f"{len(refs)} instances")
    features = read_features(raw / "features.csv")
    summary.step("results.py reads the features", True, f"{len(features)} instances")
    for experiment in sorted({r["experiment"] for r in runs}):
        group = [r for r in runs if r["experiment"] == experiment]
        for part in ([r for r in group if r["shuffle"] == 0], [r for r in group if r["shuffle"] > 0]):
            per_instance(part, lambda r: r["size"])
    summary.step("per_instance on each experiment, file order and shuffles apart", True)
    statuses = {(r["run_status"], r["status"]) for r in runs}
    expected = {
        "a not_run row from the rule for larger sizes": any(r["run_status"] == "not_run" for r in runs),
        "a run with status none": ("ok", "none") in statuses,
        "a run stopped by its budget": any(r["timed_out"] for r in runs if r["run_status"] == "ok"),
        "a run on a shuffle other than 0 and 11": any(0 < r["shuffle"] != 11 for r in runs),
        "a run of z_best on shuffle 11": any(r["shuffle"] == 11 for r in runs),
    }
    for name, seen in expected.items():
        summary.step(f"the trial produced {name}", seen)
    kinds = {}
    for ref in refs.values():
        kinds[ref.kind] = kinds.get(ref.kind, 0) + 1
    summary.step("reference values of both types", {"optimal", "best_known"} <= set(kinds), str(kinds))


# How each analysis script runs today. cameras.py imports data.instances.camera, so it runs as a
# module from the root, and it asks how the selected indices of shuffled runs are written: run.py
# writes them in the file order, as the contract says.
ANALYSIS = {
    "heuristics": ["analysis/heuristics.py"],
    "cameras": ["-m", "analysis.cameras", "--indices", "original"],
}


def observe(name: str, raw: Path, reference: Path, summary: Summary) -> None:
    command = [sys.executable, *ANALYSIS[name], "--batch", str(raw), "--references", str(reference)]
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    last = (done.stderr.strip() or done.stdout.strip()).splitlines()[-1:] or [""]
    summary.step(f"analysis {name} on the trial (observed only)", done.returncode == 0,
                 f"exit code {done.returncode}: {last[0][:200]}", judged=False)
    (raw.parent / f"{name}.out").write_text(done.stdout + "\n" + done.stderr, encoding="utf-8")


def run_trial(output: Path, commit: str, settings_overrides: dict | None = None) -> Summary:
    from setcover.results import read_manifest

    summary = Summary()
    started = time.monotonic()
    manifest = read_manifest(ROOT / "data/instances/manifest.csv")
    plans = trial_plans(manifest)
    paths = write_plans(plans, output / "plans")
    summary.step("trial plans written", True, ", ".join(f"{n} {len(r)}" for n, r in plans.items()))
    raw = output / "raw"
    settings = Settings(output=raw, pilot=False, reference_plan=paths["reference"], **(settings_overrides or {}))
    try:
        run_plans([paths["reference"]] + [paths[n] for n in EXPERIMENT_PLANS], settings, commit)
        summary.step("run.py made every run of the trial plans", True)
        run_features([paths["q4"]], settings, commit)
        summary.step("run.py --features on the instances of Q4", True)
    except CampaignStop as stop:
        summary.step("run.py", False, str(stop))
        return summary
    reference = output / "reference.csv"
    done = subprocess.run([sys.executable, "-m", "campaign.make_references", "--runs", str(raw),
                           "--output", str(reference)], cwd=ROOT, capture_output=True, text=True)
    summary.step("make_references.py on the reference runs of the trial", done.returncode == 0,
                 (done.stdout.strip() or done.stderr.strip())[:300])
    if done.returncode != 0:
        return summary
    try:
        check_files(raw, reference, manifest, summary)
    except Exception as e:
        summary.step("results.py on the files of the trial", False, f"{type(e).__name__}: {e}")
        return summary
    for name in ANALYSIS:
        observe(name, raw, reference, summary)
    summary.step("trial finished", True, f"{time.monotonic() - started:.0f} s")
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    try:
        commit = frozen_commit(ROOT, pilot=True)
    except CampaignStop as stop:
        raise SystemExit(f"Trial not started: {stop}")
    shutil.rmtree(OUTPUT, ignore_errors=True)
    OUTPUT.mkdir(parents=True)
    summary = run_trial(OUTPUT, commit)
    (OUTPUT / "summary.txt").write_text("\n".join(summary.lines) + "\n", encoding="utf-8")
    print(f"Summary written to {OUTPUT / 'summary.txt'}")
    if summary.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
