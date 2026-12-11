"""Draw the 300 additional instances of Q4 and write the folds of Q4.

Usage, from the root of the repository:
    python -m campaign.make_q4_instances           draw and write, once, after the runs of Q4 of phase 1
    python -m campaign.make_q4_instances --check   recompute everything in memory and compare with the committed files

Protocol, section Q4. The zone is made of the settings (n, p) of Q1-A where branch and bound v2
succeeds within 10 s on between 10% and 90% of the instances, counted on its runs of Q4
(results/raw/q4.csv). If no setting falls in this range, the zone takes, for each value of p, the two
consecutive sizes between which the success rate goes from at least 50% to less than 50%.
We then draw 30 blocks of 10 instances: n uniform among the integers of the range of the zone,
p uniform in its range, and m/n in {1, 2, 4}, each ratio given to 10 blocks (a balanced design).

Written:
- the instances, in data/instances/generated/, with their lines in SHA256SUMS;
- their rows in data/instances/manifest.csv (group q4-extra, blocks q4_b01 to q4_b30);
- data/instances/q4-zone.json: the success rate of every setting of Q1-A, the zone and the draw;
- data/instances/folds.csv: five folds grouped by block, over every generated instance of Q4
  (groups q1a, q1b and q4-extra), drawn with a fixed seed. Each block goes to the fold that holds
  the fewest instances so far, the blocks of Q1 first, then the additional blocks, each in a random order,
  so that the folds have the same size and each holds both kinds of instances.
The folds are kept with the instances, not in results/raw: the campaign script reads every CSV file
of results/raw as a run file, except calibration.csv and features.csv, and would stop on folds.csv.
Nothing is overwritten: the script stops if one of these already exists.
"""

import argparse
import csv
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from campaign.make_instances import GENERATED, MANIFEST, SUMS, sha256, write_generated
from setcover.results import (MANIFEST_COLUMNS, N_FOLDS, Q4_GROUPS, counts_in_success_rate, is_success,
                              read_folds, read_manifest, read_runs)

ROOT = Path(__file__).resolve().parent.parent
RAW = Path("results/raw")
ZONE = Path("data/instances/q4-zone.json")
FOLDS = Path("data/instances/folds.csv")
BUDGETS = Path("campaign/budgets.json")

GROUP = "q4-extra"
METHOD = "branch_and_bound_v2"
BLOCKS = 30
PER_BLOCK = 10
RATIOS = (1, 2, 4)
FIRST_SEED = 400001
DRAW_SEED = 4
FOLD_SEED = 5


def fail(message: str) -> None:
    raise SystemExit(f"make_q4_instances: {message}")


def success_rates(manifest: dict, runs: list[dict], budget: float) -> list[dict]:
    """Successes of branch and bound v2 in Q4 per setting (n, m, p) of Q1-A, from exactly one run per instance."""
    q1a = {n for n, e in manifest.items() if e["group"] == "q1a"}
    found = {}
    for run in runs:
        if run["experiment"] != "Q4" or run["method"] != METHOD or run["instance"] not in q1a:
            continue
        if run["instance"] in found:
            fail(f"two runs of {METHOD} in Q4 on {run['instance']}")
        if run["time_limit"] != budget:
            fail(f"run {run['run_id']} has the budget {run['time_limit']} s, the zone is read at {budget} s")
        if not counts_in_success_rate(run):
            fail(f"run {run['run_id']} is not_run: every instance of Q1-A runs in Q4")
        found[run["instance"]] = run
    missing = sorted(q1a - set(found))
    if missing:
        fail(f"{len(missing)} instance(s) of Q1-A without a run of {METHOD} in Q4, e.g. {missing[:3]}: "
             "run the plan Q4 of phase 1 first")
    settings = {}
    for name, run in found.items():
        e = manifest[name]
        cell = settings.setdefault((e["n"], e["m"], e["p"]), {"n": e["n"], "m": e["m"], "p": e["p"],
                                                              "runs": 0, "successes": 0})
        cell["runs"] += 1
        cell["successes"] += is_success(run)
    return [settings[k] for k in sorted(settings, key=lambda k: (k[2], k[0]))]


def in_range(cell: dict) -> bool:
    """10% <= rate <= 90%, in integers so that no rounding decides."""
    return cell["runs"] <= 10 * cell["successes"] <= 9 * cell["runs"]


def zone(settings: list[dict]) -> tuple[str, list[dict]]:
    chosen = [c for c in settings if in_range(c)]
    if chosen:
        return "rate", chosen
    for p in sorted({c["p"] for c in settings}):
        line = sorted((c for c in settings if c["p"] == p), key=lambda c: c["n"])
        for a, b in zip(line, line[1:]):
            if 2 * a["successes"] >= a["runs"] and 2 * b["successes"] < b["runs"]:
                chosen += [a, b]
                break
    if not chosen:
        fail("no setting of Q1-A in the zone, even with the rule of the 50% crossing")
    return "crossing", chosen


def draw_blocks(chosen: list[dict]) -> list[dict]:
    """(block, n, m, p, seed) of every additional instance."""
    n_lo, n_hi = min(c["n"] for c in chosen), max(c["n"] for c in chosen)
    p_lo, p_hi = min(c["p"] for c in chosen), max(c["p"] for c in chosen)
    rng = np.random.default_rng(DRAW_SEED)
    ratios = rng.permutation(np.repeat(RATIOS, BLOCKS // len(RATIOS)))
    rows, seed = [], FIRST_SEED
    for number, ratio in enumerate(ratios, start=1):
        n = int(rng.integers(n_lo, n_hi + 1))
        p = p_lo if p_lo == p_hi else round(float(rng.uniform(p_lo, p_hi)), 3)
        for _ in range(PER_BLOCK):
            rows.append({"group": GROUP, "block": f"q4_b{number:02d}", "n": n, "m": int(ratio) * n,
                         "p": p, "seed": seed})
            seed += 1
    return rows


def zone_record(rule: str, settings: list[dict], chosen: list[dict], budget: float) -> str:
    keys = {(c["n"], c["p"]) for c in chosen}
    record = {
        "rule": ("success rate of branch and bound v2 between 10% and 90%" if rule == "rate"
                 else "two consecutive sizes where the success rate crosses 50%, for each p"),
        "budget": budget,
        "settings": [{**c, "rate": round(c["successes"] / c["runs"], 4), "in_zone": (c["n"], c["p"]) in keys}
                     for c in settings],
        "n_range": [min(c["n"] for c in chosen), max(c["n"] for c in chosen)],
        "p_range": [min(c["p"] for c in chosen), max(c["p"] for c in chosen)],
        "ratios": list(RATIOS), "blocks": BLOCKS, "per_block": PER_BLOCK,
        "draw_seed": DRAW_SEED, "first_seed": FIRST_SEED, "fold_seed": FOLD_SEED,
    }
    return json.dumps(record, indent=2) + "\n"


def assign_folds(manifest: dict) -> dict[str, int]:
    blocks = {}
    for name, e in manifest.items():
        if e["group"] in Q4_GROUPS:
            blocks.setdefault(e["block"], []).append(name)
    extra = sorted(b for b in blocks if manifest[blocks[b][0]]["group"] == GROUP)
    q1 = sorted(b for b in blocks if b not in extra)
    rng = np.random.default_rng(FOLD_SEED)
    sizes, counts, folds = [0] * N_FOLDS, [0] * N_FOLDS, {}
    for kind in (q1, extra):
        for i in rng.permutation(len(kind)):
            block = kind[i]
            fold = min(range(N_FOLDS), key=lambda f: (sizes[f], counts[f], f))
            sizes[fold] += len(blocks[block])
            counts[fold] += 1
            for name in blocks[block]:
                folds[name] = fold + 1
    return {name: folds[name] for name in manifest if name in folds}


def folds_text(folds: dict[str, int]) -> str:
    return "instance,fold\n" + "".join(f"{name},{fold}\n" for name, fold in folds.items())


def manifest_text(rows: list[dict]) -> str:
    out = io.StringIO()
    csv.DictWriter(out, fieldnames=MANIFEST_COLUMNS, lineterminator="\n").writerows(rows)
    return out.getvalue()


def extra_lines(path: Path) -> str:
    """The rows of the additional instances in a manifest, as written."""
    lines = path.read_text().splitlines(keepends=True)
    return "".join(line for line, row in zip(lines[1:], csv.DictReader(lines)) if row["group"] == GROUP)


def build(root: Path) -> dict:
    """Everything this script writes, computed from the committed manifest and results/raw."""
    manifest = read_manifest(root / MANIFEST)
    budget = float(json.loads((root / BUDGETS).read_text())["q4"])
    settings = success_rates(manifest, read_runs([root / RAW / "q4.csv"]), budget)
    rule, chosen = zone(settings)
    return {"manifest": manifest, "rows": draw_blocks(chosen),
            "zone": zone_record(rule, settings, chosen, budget), "chosen": chosen}


def full_manifest(manifest_path: Path, new_rows: list[dict], tmp: Path) -> dict:
    path = tmp / "manifest.csv"
    path.write_text(manifest_path.read_text() + manifest_text(new_rows))
    return read_manifest(path)


def write(root: Path) -> None:
    manifest = read_manifest(root / MANIFEST)
    if any(e["group"] == GROUP for e in manifest.values()):
        fail("the manifest already holds the additional instances of Q4: they are drawn once. Use --check")
    for path in (root / ZONE, root / FOLDS):
        if path.exists():
            fail(f"{path.relative_to(root)} already exists: it is written once. Use --check")
    plan = build(root)
    with tempfile.TemporaryDirectory() as tmp:
        new_rows = write_generated(plan["rows"], Path(tmp) / GENERATED)
        names = [Path(r["file"]).name for r in new_rows]
        if len(set(names)) != len(names) or any((root / GENERATED / n).exists() for n in names):
            fail("an additional instance has the name of another instance")
        full = full_manifest(root / MANIFEST, new_rows, Path(tmp))
        folds = assign_folds(full)
        for name in names:
            (root / GENERATED / name).write_bytes((Path(tmp) / GENERATED / name).read_bytes())
    with (root / SUMS).open("a", newline="\n") as f:
        f.write("".join(f"{sha256(root / GENERATED / n)}  {n}\n" for n in names))
    with (root / MANIFEST).open("a", newline="\n") as f:
        f.write(manifest_text(new_rows))
    manifest = read_manifest(root / MANIFEST)
    (root / ZONE).write_text(plan["zone"], newline="\n")
    (root / FOLDS).parent.mkdir(parents=True, exist_ok=True)
    (root / FOLDS).write_text(folds_text(folds), newline="\n")
    read_folds(root / FOLDS, manifest)
    zone_cells = ", ".join(f"(n={c['n']}, p={c['p']:g}) {c['successes']}/{c['runs']}" for c in plan["chosen"])
    print(f"zone: {zone_cells}")
    print(f"{len(new_rows)} additional instances in {BLOCKS} blocks; {len(manifest)} instances in the manifest; "
          f"folds of {len(folds)} instances written to {FOLDS}")


def check(root: Path) -> None:
    plan = build(root)
    with tempfile.TemporaryDirectory() as tmp:
        new_rows = write_generated(plan["rows"], Path(tmp) / GENERATED)
        names = [Path(r["file"]).name for r in new_rows]
        fresh = {n: sha256(Path(tmp) / GENERATED / n) for n in names}
        base = Path(tmp) / "base.csv"
        lines = (root / MANIFEST).read_text().splitlines(keepends=True)
        base.write_text("".join([lines[0]] + [line for line, row in zip(lines[1:], csv.DictReader(lines))
                                              if row["group"] != GROUP]))
        folds = assign_folds(full_manifest(base, new_rows, Path(tmp)))
    if extra_lines(root / MANIFEST) != manifest_text(new_rows):
        fail("the rows q4-extra of the manifest differ from a new draw")
    committed = dict(reversed(line.split("  ")) for line in (root / SUMS).read_text().splitlines())
    differ = [n for n in names if committed.get(n) != fresh[n] or sha256(root / GENERATED / n) != fresh[n]]
    if differ:
        fail(f"{len(differ)} additional instance(s) differ from a new draw or from SHA256SUMS, e.g. {differ[:3]}")
    if (root / ZONE).read_text() != plan["zone"]:
        fail(f"{ZONE} differs from the zone computed from results/raw/q4.csv")
    if (root / FOLDS).read_text() != folds_text(folds):
        fail(f"{FOLDS} differs from a new assignment")
    read_folds(root / FOLDS, read_manifest(root / MANIFEST))
    print(f"check passed: {len(names)} additional instances, the zone and the folds match a new build")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="recompute and compare, write nothing")
    args = parser.parse_args(argv)
    check(ROOT) if args.check else write(ROOT)


if __name__ == "__main__":
    sys.exit(main())
