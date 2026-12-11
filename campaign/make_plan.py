"""Write the plans of phase 1: one CSV per experiment in campaign/plans/.

Usage, from the root of the repository:
    python -m campaign.make_plan           write the plans
    python -m campaign.make_plan --check   rebuild them in memory and compare with the committed files

A plan lists the runs of one experiment, one per line, in the order of execution, with the
columns the data contract takes from the plan file. The campaign script only executes it.
Phase 1 holds every run that depends on no result. The runs that need results of phase 1
are planned by campaign/make_phase2.py: Q3-B, HiGHS and the RWLS runs for z_best on the instances
of Q1 without a proof, and the runs on the 300 additional instances of Q4. The features of Q4 are
computed by the campaign script, not planned here; so are the calibration runs.
The budgets are read from campaign/budgets.json, since the pilot may change them.
"""

import argparse
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np

from setcover.registry import METHODS
from setcover.results import read_manifest

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data/instances/manifest.csv"
BUDGETS = ROOT / "campaign/budgets.json"
PLANS = ROOT / "campaign/plans"
COLUMNS = ("experiment", "method", "instance", "shuffle", "seed", "time_limit")

EXACT = ("brute_force", "dp_bottom_up", "dp_memoized", "branch_and_bound", "branch_and_bound_v2")
HEURISTICS = ("greedy", "greedy_random", "greedy_clean", "rwls", "simulated_annealing")
SHUFFLES = range(1, 11)
DP_LIMIT = 20

BRUTE_FORCE_STS = ("sts9", "sts15", "sts27", "sts45")
BNB_BENCHMARKS = ("scpe1", "scpe2", "scpe3", "scpe4", "scpe5", "scpclr10", "scpclr11", "scpclr12",
                  "scpclr13", "scpcyc06", "scpcyc07", "scpcyc08", "sts9", "sts15", "sts27", "sts45",
                  "sts81", "sts135", "sts243")
DP_BENCHMARKS = ("sts9", "sts27")
LARGE_BENCHMARKS = ("scpcyc09", "scpcyc10", "scpcyc11", "sts405", "sts729", "sts1215", "sts2187")
SMALL_HALL = "camera_small"
Z_BEST_SHUFFLE = 11
HIGHS_BENCHMARKS = ("scpe1", "scpe2", "scpe3", "scpe4", "scpe5", "scpclr10", "scpcyc06", "sts45")

# Fixed seed that shuffles the order of the runs within each experiment (protocol, Code and machine).
ORDER_SEED = {"Q1-A": 11, "Q1-B": 12, "Q1-C": 13, "Q2": 2, "Q3-C": 3, "Q4": 4, "Q5": 5, "reference": 9}

EXPECTED = {"Q1-A": 1740, "Q1-B": 1080, "Q1-C": 88, "Q2": 1326, "Q3-C": 500, "Q4": 1072,
            "Q5": 281, "reference": 118}


def run(experiment: str, method: str, instance: str, shuffle: int, time_limit: float) -> dict:
    return {"experiment": experiment, "method": method, "instance": instance,
            "shuffle": shuffle, "seed": 1000 + shuffle, "time_limit": time_limit}


def by_group(manifest: dict, group: str) -> list[str]:
    return [name for name, e in manifest.items() if e["group"] == group]


def q1_generated(experiment: str, group: str, manifest: dict, budgets: dict) -> list[dict]:
    runs = []
    for name in by_group(manifest, group):
        n = manifest[name]["n"]
        for method in EXACT:
            if method == "dp_bottom_up" and n > DP_LIMIT:
                continue
            runs.append(run(experiment, method, name, 0, budgets["exact_generated"]))
        runs.append(run(experiment, "greedy", name, 0, budgets["heuristics_small_generated"]))
    return runs


def q1c(budgets: dict) -> list[dict]:
    runs = []
    for shuffle in (0, 1):
        runs += [run("Q1-C", "brute_force", i, shuffle, budgets["brute_force_sts"]) for i in BRUTE_FORCE_STS]
        for method in ("branch_and_bound", "branch_and_bound_v2"):
            runs += [run("Q1-C", method, i, shuffle, budgets["exact_benchmarks"]) for i in BNB_BENCHMARKS]
        runs += [run("Q1-C", "dp_bottom_up", i, shuffle, budgets["exact_benchmarks"]) for i in DP_BENCHMARKS]
    return runs


def q2(manifest: dict, budgets: dict) -> list[dict]:
    runs = []
    for name in by_group(manifest, "benchmark"):
        key = "heuristics_benchmarks_large" if name in LARGE_BENCHMARKS else "heuristics_benchmarks"
        runs.append(run("Q2", "greedy", name, 0, budgets[key]))
        runs += [run("Q2", method, name, k, budgets[key]) for method in HEURISTICS for k in SHUFFLES]
    return runs


def q3c(manifest: dict, budgets: dict) -> list[dict]:
    return [run("Q3-C", method, name, 0, budgets["heuristics_large_generated"])
            for name in by_group(manifest, "q3c") for method in HEURISTICS]


def q4(manifest: dict, budgets: dict) -> list[dict]:
    names = by_group(manifest, "q1a") + by_group(manifest, "q1b") + by_group(manifest, "benchmark")
    return [run("Q4", method, name, 0, budgets["q4"])
            for name in names for method in ("branch_and_bound_v2", "rwls")]


def q5(manifest: dict, budgets: dict) -> list[dict]:
    runs = []
    for name in by_group(manifest, "camera"):
        runs.append(run("Q5", "greedy", name, 0, budgets["heuristics_halls"]))
        runs += [run("Q5", method, name, k, budgets["heuristics_halls"]) for method in HEURISTICS for k in SHUFFLES]
        for shuffle in (0, 1):
            runs += [run("Q5", method, name, shuffle, budgets["bnb_halls"])
                     for method in ("branch_and_bound", "branch_and_bound_v2")]
            if name == SMALL_HALL:
                runs += [run("Q5", method, name, shuffle, budgets["exact_small_hall"])
                         for method in ("brute_force", "dp_bottom_up", "dp_memoized")]
    return runs


def reference(manifest: dict, budgets: dict) -> list[dict]:
    halls = by_group(manifest, "camera")
    runs = [run("reference", "highs", name, 0, budgets["highs_reference"]) for name in HIGHS_BENCHMARKS + tuple(halls)]
    runs += [run("reference", "rwls", name, Z_BEST_SHUFFLE, budgets["rwls_z_best"])
             for name in halls + by_group(manifest, "q3c")]
    return runs


def shuffled(runs: list[dict], seed: int, manifest: dict, by_size: bool) -> list[dict]:
    """Shuffle once with a fixed seed. With by_size, sizes stay in increasing order and the
    shuffle is done within each size, so that the rule for skipping larger sizes can apply."""
    order = np.random.default_rng(seed).permutation(len(runs))
    runs = [runs[i] for i in order]
    if by_size:
        runs.sort(key=lambda r: manifest[r["instance"]]["n"])
    return runs


def build(manifest: dict, budgets: dict) -> dict[str, list[dict]]:
    plans = {
        "Q1-A": q1_generated("Q1-A", "q1a", manifest, budgets),
        "Q1-B": q1_generated("Q1-B", "q1b", manifest, budgets),
        "Q1-C": q1c(budgets),
        "Q2": q2(manifest, budgets),
        "Q3-C": q3c(manifest, budgets),
        "Q4": q4(manifest, budgets),
        "Q5": q5(manifest, budgets),
        "reference": reference(manifest, budgets),
    }
    for experiment, runs in plans.items():
        check_plan(experiment, runs, manifest)
        plans[experiment] = shuffled(runs, ORDER_SEED[experiment], manifest,
                                     by_size=experiment in ("Q1-A", "Q1-B"))
    return plans


def check_plan(experiment: str, runs: list[dict], manifest: dict) -> None:
    if len(runs) != EXPECTED[experiment]:
        raise SystemExit(f"{experiment}: {len(runs)} runs, the protocol gives {EXPECTED[experiment]}")
    seen = set()
    for r in runs:
        key = (r["method"], r["instance"], r["shuffle"])
        if key in seen:
            raise SystemExit(f"{experiment}: run {key} listed twice")
        seen.add(key)
        if r["method"] not in METHODS:
            raise SystemExit(f"{experiment}: unknown method {r['method']}")
        if r["instance"] not in manifest:
            raise SystemExit(f"{experiment}: instance {r['instance']} is not in the manifest")
        if r["seed"] != 1000 + r["shuffle"]:
            raise SystemExit(f"{experiment}: seed {r['seed']} for shuffle {r['shuffle']}")
        if experiment == "reference":
            if r["method"] == "rwls" and r["shuffle"] != Z_BEST_SHUFFLE:
                raise SystemExit(f"reference: a run for z_best is not on shuffle {Z_BEST_SHUFFLE}")
        elif r["shuffle"] and manifest[r["instance"]]["family"] == "generated":
            raise SystemExit(f"{experiment}: a generated instance is shuffled")
        elif r["shuffle"] == Z_BEST_SHUFFLE:
            raise SystemExit(f"{experiment}: shuffle {Z_BEST_SHUFFLE} is kept for the runs for z_best")


def plan_name(experiment: str) -> str:
    return experiment.lower().replace("-", "") + ".csv"


def to_csv(runs: list[dict]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows({**r, "time_limit": f"{r['time_limit']:g}"} for r in runs)
    return out.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare with the committed plans, write nothing")
    args = parser.parse_args()
    manifest = read_manifest(MANIFEST)
    budgets = json.loads(BUDGETS.read_text())
    plans = build(manifest, budgets)
    texts = {plan_name(e): to_csv(runs) for e, runs in plans.items()}
    if args.check:
        differ = [name for name, text in texts.items()
                  if not (PLANS / name).exists() or (PLANS / name).read_text() != text]
        if differ:
            raise SystemExit(f"plans differ from a new build: {differ}")
        print(f"check passed: {len(texts)} plans identical to a new build")
        return
    PLANS.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (PLANS / name).write_text(text, newline="\n")
    for experiment, runs in plans.items():
        total = sum(r["time_limit"] for r in runs)
        print(f"{plan_name(experiment):14} {len(runs):5} runs, sum of budgets {total:8.0f} s")


if __name__ == "__main__":
    sys.exit(main())
