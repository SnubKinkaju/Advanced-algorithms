"""Write the plans of phase 2, in three stages, each from the results of the stage before.

Usage, from the root of the repository:
    python -m campaign.make_phase2 a    after phase 1, make_q4_instances.py and make_references.py
    python -m campaign.make_phase2 b    after the runs of stage a and make_references.py
    python -m campaign.make_phase2 c    after the runs of stage b and make_references.py

Each stage first checks that every run of the stages before has a row in results/raw and that
data/reference.csv is up to date with results/raw. The plans are written once, like those of
phase 1: a plan that already exists is never overwritten. A plan with no run is not written,
except q3b.csv and q4-extra.csv, which always have runs.

Stage a (protocol, sections Q3, Q4 and Reference values):
- q3b.csv: Q3-B, greedy with random tie-breaking, greedy with removal of redundant subsets, RWLS and
  simulated annealing, 5 s, one run per instance of Q1 (Q1-A and Q1-B) whose optimum is known;
- q4-extra.csv: Q4, branch and bound v2 and RWLS, 10 s, on the 300 additional instances;
- reference-q1.csv: HiGHS, 300 s, on the instances of Q1 without a known optimum.
Stage b:
- reference-q4.csv: HiGHS, 300 s, on the additional instances of Q4 that branch and bound v2 does not
  solve within 10 s;
- q3b-b.csv: Q3-B on the instances of Q1 whose optimum is known now and that q3b.csv does not hold,
  that is those solved by HiGHS in stage a.
Stage c:
- reference-zbest.csv: RWLS, 60 s, shuffle 11, on the generated instances of Q4 still without a known
  optimum, for z_best (the instances of Q3-C have theirs from phase 1).
The features of Q4 are computed by the campaign script from the plans q4.csv and q4-extra.csv.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from campaign.make_plan import Z_BEST_SHUFFLE, run, shuffled, to_csv
from campaign.make_references import check_up_to_date, run_files
from campaign.run import CampaignStop, load_plan
from setcover.registry import METHODS
from setcover.results import is_success, read_manifest, read_references, read_runs

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data/instances/manifest.csv"
REFERENCE = ROOT / "data/reference.csv"
BUDGETS = ROOT / "campaign/budgets.json"
PLANS = ROOT / "campaign/plans"
RAW = ROOT / "results/raw"

Q3B_METHODS = ("greedy_random", "greedy_clean", "rwls", "simulated_annealing")
Q4_METHODS = ("branch_and_bound_v2", "rwls")
Q1_GROUPS = ("q1a", "q1b")
EXTRA = "q4-extra"
EXTRA_COUNT = 300
STAGES = {"a": ("q3b", "q4-extra", "reference-q1"), "b": ("reference-q4", "q3b-b"), "c": ("reference-zbest",)}
REQUIRED = ("q3b", "q4-extra")
# Fixed seeds that shuffle the order of the runs of each plan, none used by phase 1 (ORDER_SEED).
SEEDS = {"q3b": 31, "q4-extra": 41, "reference-q1": 91, "reference-q4": 92, "q3b-b": 32, "reference-zbest": 93}


def fail(message: str) -> None:
    raise SystemExit(f"make_phase2: {message}")


def names(manifest: dict, groups: tuple) -> list[str]:
    return [n for n, e in manifest.items() if e["group"] in groups]


def optimal(refs: dict, name: str) -> bool:
    return name in refs and refs[name].kind == "optimal"


def read_plan_rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def stage_a(manifest: dict, refs: dict, rows: list[dict], budgets: dict) -> dict[str, list[dict]]:
    q1 = names(manifest, Q1_GROUPS)
    return {
        "q3b": [run("Q3-B", m, n, 0, budgets["heuristics_small_generated"])
                for n in q1 if optimal(refs, n) for m in Q3B_METHODS],
        "q4-extra": [run("Q4", m, n, 0, budgets["q4"]) for n in names(manifest, (EXTRA,)) for m in Q4_METHODS],
        "reference-q1": [run("reference", "highs", n, 0, budgets["highs_reference"])
                         for n in q1 if not optimal(refs, n)],
    }


def stage_b(manifest: dict, refs: dict, rows: list[dict], budgets: dict) -> dict[str, list[dict]]:
    extra = names(manifest, (EXTRA,))
    bnb = {}
    for r in rows:
        if r["experiment"] == "Q4" and r["method"] == "branch_and_bound_v2" and r["instance"] in extra:
            bnb.setdefault(r["instance"], []).append(r)
    for name in extra:
        if len(bnb.get(name, [])) != 1:
            fail(f"{name}: {len(bnb.get(name, []))} run(s) of branch_and_bound_v2 in Q4, expected 1")
    in_q3b = {r["instance"] for r in read_plan_rows(PLANS / "q3b.csv")}
    return {
        "reference-q4": [run("reference", "highs", n, 0, budgets["highs_reference"])
                         for n in extra if not is_success(bnb[n][0])],
        "q3b-b": [run("Q3-B", m, n, 0, budgets["heuristics_small_generated"])
                  for n in names(manifest, Q1_GROUPS) if optimal(refs, n) and n not in in_q3b
                  for m in Q3B_METHODS],
    }


def stage_c(manifest: dict, refs: dict, rows: list[dict], budgets: dict) -> dict[str, list[dict]]:
    return {"reference-zbest": [run("reference", "rwls", n, Z_BEST_SHUFFLE, budgets["rwls_z_best"])
                                for n in names(manifest, Q1_GROUPS + (EXTRA,)) if not optimal(refs, n)]}


BUILDERS = {"a": stage_a, "b": stage_b, "c": stage_c}


def check_previous_stages(stage: str, manifest: dict, rows: list[dict]) -> None:
    """Every run of the plans of the stages before has a row in results/raw."""
    done = {r["run_id"] for r in rows}
    for earlier in "abc"[:"abc".index(stage)]:
        for plan in STAGES[earlier]:
            path = PLANS / f"{plan}.csv"
            if not path.exists():
                if plan not in REQUIRED:
                    continue
                fail(f"stage {earlier} is not written: {path.name} is missing")
            try:
                missing = [r.run_id for r in load_plan(path, manifest) if r.run_id not in done]
            except CampaignStop as stop:
                fail(str(stop))
            if missing:
                fail(f"{len(missing)} run(s) of {path.name} have no row yet, e.g. {missing[0]}: "
                     f"run stage {earlier} to its end first")


def check_plan(plan: str, rows: list[dict], manifest: dict) -> None:
    seen = set()
    for r in rows:
        key = (r["experiment"], r["method"], r["instance"], r["shuffle"])
        if key in seen:
            fail(f"{plan}: run {key} listed twice")
        seen.add(key)
        if r["method"] not in METHODS or r["instance"] not in manifest:
            fail(f"{plan}: unknown method {r['method']} or instance {r['instance']}")
        if r["seed"] != 1000 + r["shuffle"]:
            fail(f"{plan}: seed {r['seed']} for shuffle {r['shuffle']}")
        z_best = r["experiment"] == "reference" and r["method"] == "rwls"
        if r["shuffle"] != (Z_BEST_SHUFFLE if z_best else 0):
            fail(f"{plan}: shuffle {r['shuffle']} for {r['method']} in {r['experiment']}")
    for path in sorted(PLANS.glob("*.csv")):
        for other in read_plan_rows(path):
            key = (other["experiment"], other["method"], other["instance"], int(other["shuffle"]))
            if key in seen:
                fail(f"{plan}: run {key} is already in {path.name}")


def write_stage(stage: str) -> None:
    manifest = read_manifest(MANIFEST)
    if len(names(manifest, (EXTRA,))) != EXTRA_COUNT:
        fail(f"{len(names(manifest, (EXTRA,)))} additional instances of Q4 in the manifest, "
             f"expected {EXTRA_COUNT}: run python -m campaign.make_q4_instances first")
    for plan in STAGES[stage]:
        if (PLANS / f"{plan}.csv").exists():
            fail(f"{plan}.csv already exists: the plans are written once")
    rows = read_runs([RAW / f"{name}.csv" for name in run_files(RAW)])
    check_previous_stages(stage, manifest, rows)
    check_up_to_date(REFERENCE, RAW)
    refs = read_references(REFERENCE)
    budgets = json.loads(BUDGETS.read_text())
    plans = BUILDERS[stage](manifest, refs, rows, budgets)
    for plan, planned in plans.items():
        check_plan(plan, planned, manifest)
    for plan, planned in plans.items():
        if not planned:
            if plan in REQUIRED:
                fail(f"{plan}: no run to plan")
            print(f"{plan + '.csv':20} no run, not written")
            continue
        planned = shuffled(planned, SEEDS[plan], manifest, by_size=False)
        (PLANS / f"{plan}.csv").write_text(to_csv(planned), newline="\n")
        load_plan(PLANS / f"{plan}.csv", manifest)
        total = sum(r["time_limit"] for r in planned)
        print(f"{plan + '.csv':20} {len(planned):5} runs, sum of budgets {total:8.0f} s")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=sorted(STAGES), help="stage to write")
    args = parser.parse_args(argv)
    write_stage(args.stage)


if __name__ == "__main__":
    sys.exit(main())
