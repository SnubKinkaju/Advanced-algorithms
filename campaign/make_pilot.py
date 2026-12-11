"""Write the plans of the pilot in campaign/plans/pilot/, from the plans of the campaign.

Usage, from the root of the repository:
    python -m campaign.make_pilot
    python -m campaign.make_pilot --check     compare the committed pilot plans with a new build

The pilot is a short run of the real campaign script, with the real budgets, on a small subset
of every experiment (protocol, section "Pilot run, then freezing"). Every row is a row of a
committed plan, unchanged. It checks that the campaign can be run, not what its results are:
a budget is never changed to make a hypothesis hold.

Its rows:
- Q1-A and Q1-B: runs of the exact methods whose time on a test machine was between 2 and
  25 s in an exploratory sample. The same runs on the campaign machine give the ratio between
  the two machines, used to estimate the duration of the campaign;
- Q1-C: brute force on STS27 (600 s, the longest run of the campaign, hypothesis H1b) and both
  branch-and-bound versions on CLR10 and CYC6;
- Q2: RWLS and simulated annealing on CYC11 (60 s), greedy on STS2187, the largest instance;
- Q3-C, Q4, Q5: a few runs of every method;
- reference: runs of RWLS for z_best on Q3-C (60 s each), so that the pilot keeps the machine
  busy for about one hour and the calibration shows whether it keeps its speed. They are split
  into plans reference-1 to reference-5 of 10 runs: the campaign script calibrates at the end of
  each plan, so the calibration is measured about every 10 minutes instead of once.

Run the plans in the order of ORDER, given by the command printed at the end.
"""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLANS = ROOT / "campaign/plans"
PILOT = PLANS / "pilot"
COLUMNS = ("experiment", "method", "instance", "shuffle", "seed", "time_limit")

# Time in seconds of each run on the test machine (Linux, exploratory sample, 7 December 2026).
EXPLORATORY = {
    ("q1a", "branch_and_bound", "rand_n70_m140_p0.1_s100248"): 16.78,
    ("q1a", "branch_and_bound", "rand_n80_m160_p0.2_s100282"): 21.75,
    ("q1a", "branch_and_bound", "rand_n100_m200_p0.3_s100324"): 3.51,
    ("q1a", "branch_and_bound_v2", "rand_n80_m160_p0.1_s100272"): 8.34,
    ("q1a", "branch_and_bound_v2", "rand_n100_m200_p0.2_s100314"): 20.06,
    ("q1a", "branch_and_bound_v2", "rand_n100_m200_p0.3_s100326"): 2.17,
    ("q1a", "brute_force", "rand_n20_m40_p0.1_s100070"): 10.54,
    ("q1a", "brute_force", "rand_n40_m80_p0.2_s100164"): 7.39,
    ("q1a", "brute_force", "rand_n100_m200_p0.3_s100323"): 18.78,
    ("q1a", "dp_memoized", "rand_n25_m50_p0.2_s100108"): 6.62,
    ("q1a", "dp_memoized", "rand_n30_m60_p0.3_s100142"): 10.09,
    ("q1b", "dp_bottom_up", "rand_n20_m160_p0.2_s200173"): 5.09,
    ("q1b", "dp_memoized", "rand_n20_m80_p0.2_s200170"): 3.49,
    ("q1b", "dp_memoized", "rand_n20_m160_p0.2_s200172"): 18.92,
}

# (plan, method, instance, shuffle) of the other rows.
CHOSEN = [
    ("q1c", "brute_force", "sts27", 0),
    ("q1c", "branch_and_bound", "scpclr10", 0),
    ("q1c", "branch_and_bound_v2", "scpclr10", 0),
    ("q1c", "branch_and_bound", "scpcyc06", 0),
    ("q1c", "branch_and_bound_v2", "scpcyc06", 0),
    ("q2", "rwls", "scpcyc11", 1),
    ("q2", "simulated_annealing", "scpcyc11", 1),
    ("q2", "greedy", "sts2187", 1),
    ("q5", "branch_and_bound", "camera_fov_large", 0),
    ("q5", "branch_and_bound_v2", "camera_fov_large", 0),
    ("q5", "rwls", "camera_fov_large", 1),
    ("q5", "simulated_annealing", "camera_fov_large", 1),
    ("q5", "brute_force", "camera_small", 0),
    ("q5", "dp_bottom_up", "camera_small", 0),
]
Q3C_ROWS_PER_METHOD = 1      # first row of each method in the plan of Q3-C
Q4_INSTANCES = 3             # first instances of the plan of Q4, every method on them
Z_BEST_ROWS = 50             # first runs of z_best on Q3-C in the plan reference
Z_BEST_PLANS = 5             # split into reference-1 to reference-5
ORDER = ("q1a", "q1b", "reference-1", "q1c", "reference-2", "q2", "reference-3", "q3c", "q4",
         "reference-4", "q5", "reference-5")


def read_plan(name: str, plans: Path = PLANS) -> list[dict]:
    with (plans / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def find(rows: list[dict], method: str, instance: str, shuffle: int | None) -> dict:
    found = [r for r in rows if r["method"] == method and r["instance"] == instance
             and (shuffle is None or int(r["shuffle"]) == shuffle)]
    if not found:
        raise SystemExit(f"no row {method} on {instance}, shuffle {shuffle}, in the plans")
    return found[0]


def pilot_plans(plans: Path = PLANS) -> dict[str, list[dict]]:
    out = {}
    for (name, method, instance) in EXPLORATORY:
        out.setdefault(name, []).append(find(read_plan(name, plans), method, instance, 0))
    for name, method, instance, shuffle in CHOSEN:
        out.setdefault(name, []).append(find(read_plan(name, plans), method, instance, shuffle))
    q3c = read_plan("q3c", plans)
    for method in sorted({r["method"] for r in q3c}):
        out.setdefault("q3c", []).extend([r for r in q3c if r["method"] == method][:Q3C_ROWS_PER_METHOD])
    q4 = read_plan("q4", plans)
    first = list(dict.fromkeys(r["instance"] for r in q4))[:Q4_INSTANCES]
    out["q4"] = [r for r in q4 if r["instance"] in first]
    reference = read_plan("reference", plans)
    z_best = [r for r in reference if r["method"] == "rwls" and r["instance"].startswith("rand_")][:Z_BEST_ROWS]
    size = Z_BEST_ROWS // Z_BEST_PLANS
    for k in range(Z_BEST_PLANS):
        out[f"reference-{k + 1}"] = z_best[k * size:(k + 1) * size]
    return {name: out[name] for name in ORDER}


def source_plan(name: str) -> str:
    """reference-3 comes from the plan reference."""
    return name.split("-")[0]


def write(plans: dict[str, list[dict]], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in plans.items():
        with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows({c: r[c] for c in COLUMNS} for r in rows)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare the committed pilot plans with a new build")
    args = parser.parse_args(argv)
    plans = pilot_plans()
    if args.check:
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            write(plans, Path(folder))
            differ = [n for n in plans if not (PILOT / f"{n}.csv").exists()
                      or (PILOT / f"{n}.csv").read_bytes() != (Path(folder) / f"{n}.csv").read_bytes()]
            differ += [p.name for p in PILOT.glob("*.csv") if p.stem not in plans]
        if differ:
            sys.exit(f"pilot plans differ from a new build: {differ}")
        print("pilot plans match a new build")
        return
    for old in PILOT.glob("*.csv"):
        if old.stem not in plans:
            old.unlink()
    write(plans, PILOT)
    total = sum(float(r["time_limit"]) for rows in plans.values() for r in rows)
    print(f"{sum(len(r) for r in plans.values())} rows written to {PILOT}, {total / 60:.0f} min of budgets")
    print("Run the pilot with:")
    print("python -m campaign.run --pilot " + " ".join(f"campaign/plans/pilot/{n}.csv" for n in ORDER))


if __name__ == "__main__":
    main()
