"""Write data/reference.csv: the reference values of the benchmarks, the camera halls and the generated instances.

Usage, from the root of the repository:
    python -m campaign.make_references                  from the runs of the campaign, in results/raw
    python -m campaign.make_references --benchmarks-only --output PATH
                                                        benchmarks only, to check them before the runs
    python -m campaign.make_references --runs DIR --output PATH
                                                        runs of another folder (trial, pilot)

Inputs:
- data/benchmarks/literature.csv: the published value of each benchmark, its type and its source;
- data/benchmarks/certificates.jsonl: a cover of that size for each benchmark, checked here on our file;
- every run file of the folder (results/raw/<experiment>.csv and its solutions), checked against the
  data contract and against the instance files.

Rules (protocol, section Reference values). The value of an instance is the first that applies:
1. a proof by HiGHS (status optimal): optimal;
2. a published proof (benchmarks only): optimal;
3. a proof by one of our exact methods (status optimal, an overrun included): optimal;
4. a cover of the size of the LP bound: optimal;
5. a published value without a proof (benchmarks only): best known;
6. the smallest cover of any run (z_best): best known. On a tie, a run of the experiment reference
   (the separate RWLS run of 60 s, shuffle 11) comes first, then the lowest run_id.
Every benchmark value must be reached by its certificate, so no value is taken on trust, and a
source that is a reference key must exist in the bibliography of the protocol.
Then every value is checked against every run: all proofs give the same size, no cover is smaller
than the value, and no cover is smaller than the LP bound. A failure stops the script: it means
an error in a method, a file or a published value, which must be looked at before any analysis.

The benchmarks and the halls are written before any other run of the campaign; the generated
instances once they have runs (after Q1, Q3-C and Q4). When writing data/reference.csv, every
instance of Q1 and Q3-C must have a value; an additional instance of Q4 without a run yet is left out
and counted. With --runs, generated instances without a run are left out (the trial runs a few).
"""

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

from setcover.bounds import lp_bound, regular_lp_value
from setcover.io import read_instance
from setcover.results import (EXPERIMENTS, GENERATED_GROUPS, REFERENCE_COLUMNS, check_covers,
                              check_solutions, method_kind, read_manifest, read_references, read_runs,
                              read_solutions)

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data/instances/manifest.csv"
LITERATURE = ROOT / "data/benchmarks/literature.csv"
CERTIFICATES = ROOT / "data/benchmarks/certificates.jsonl"
PROTOCOL = ROOT / "doc/protocol/m3-protocol.tex"
RAW = ROOT / "results/raw"
OUTPUT = ROOT / "data/reference.csv"
FIXED_GROUPS = ("benchmark", "camera")
COMPLETE_GROUPS = ("q1a", "q1b", "q3c")


def fail(message: str) -> None:
    raise SystemExit(f"make_references: {message}")


def bibliography_keys() -> set[str]:
    return set(re.findall(r"\\bibitem\{([^}]+)\}", PROTOCOL.read_text(encoding="utf-8")))


def read_literature(benchmarks: set[str]) -> dict[str, dict]:
    keys = bibliography_keys()
    out = {}
    with LITERATURE.open(newline="") as f:
        for row in csv.DictReader(f):
            name = row["instance"]
            if name in out:
                fail(f"{name} is listed twice in {LITERATURE.name}")
            if name not in benchmarks:
                fail(f"{name} in {LITERATURE.name} is not a benchmark of the manifest")
            if row["type"] not in ("optimal", "best_known"):
                fail(f"{name}: type {row['type']!r} in {LITERATURE.name}")
            if row["source"] not in keys:
                fail(f"{name}: source {row['source']!r} is not in the bibliography of the protocol")
            out[name] = {"type": row["type"], "value": int(row["value"]), "source": row["source"]}
    missing = sorted(benchmarks - set(out))
    if missing:
        fail(f"no published value for {missing}")
    return out


def is_cover(inst, selected: list[int]) -> bool:
    chosen = set(selected)
    if len(chosen) != len(selected) or any(not 0 <= j < inst.m for j in chosen):
        return False
    return all(chosen.intersection(c) for c in inst.covering)


def check_certificates(literature: dict[str, dict], instances: dict) -> None:
    seen = set()
    for number, line in enumerate(CERTIFICATES.read_text(encoding="utf-8").splitlines(), start=1):
        cert = json.loads(line)
        name = cert["instance"]
        if name in seen or name not in literature:
            fail(f"{CERTIFICATES.name}, line {number}: {name} listed twice or not a benchmark")
        seen.add(name)
        if len(cert["selected"]) != literature[name]["value"]:
            fail(f"{name}: the certificate has size {len(cert['selected'])}, "
                 f"the published value is {literature[name]['value']}")
        if not is_cover(instances[name], cert["selected"]):
            fail(f"{name}: the certificate does not cover the instance")
    missing = sorted(set(literature) - seen)
    if missing:
        fail(f"no certificate for {missing}")


def lp_row(inst) -> dict:
    source = "regular_lp_value" if regular_lp_value(inst) is not None else "highs"
    value = lp_bound(inst)
    if value is None:
        fail(f"{inst.name}: the linear relaxation was not solved")
    return {"instance": inst.name, "type": "lp_bound", "value": value, "source": source}


def run_files(folder: Path) -> list[str]:
    """Names of the run files of the folder, one per experiment (calibration excluded)."""
    names = [e.lower().replace("-", "") for e in EXPERIMENTS if e != "calibration"]
    return [name for name in names if (folder / f"{name}.csv").exists()]


def campaign_runs(manifest: dict, folder: Path = RAW) -> dict[str, list[dict]]:
    """Runs of every experiment of the folder with a cover, by instance, after the checks of the contract."""
    names = run_files(folder)
    if not names:
        return {}
    runs = read_runs([folder / f"{name}.csv" for name in names])
    solutions = read_solutions([folder / f"{name}-solutions.jsonl" for name in names])
    unknown = sorted({r["instance"] for r in runs} - set(manifest))
    if unknown:
        fail(f"runs on instances that are not in the manifest: {unknown[:3]}")
    check_solutions(runs, solutions)
    check_covers(runs, solutions, {n: ROOT / e["file"] for n, e in manifest.items()})
    by_instance = {}
    for run in runs:
        if run["run_status"] == "ok" and run["size"] is not None:
            by_instance.setdefault(run["instance"], []).append(run)
    return by_instance


def is_proof(run: dict) -> bool:
    return run["status"] == "optimal" and method_kind(run["method"]) in ("exact", "reference")


def first(runs: list[dict]) -> dict:
    """The run kept as source among runs of the same size: the experiment reference first, then the lowest run_id."""
    return min(runs, key=lambda r: (r["experiment"] != "reference", r["run_id"]))


def value_row(name: str, published: dict | None, runs: list[dict], lp: int) -> dict | None:
    """The reference value of one instance, by the rules of the docstring, or None without any run."""
    proofs = [r for r in runs if is_proof(r)]
    sizes = sorted({r["size"] for r in proofs})
    if len(sizes) > 1:
        examples = [first([r for r in proofs if r["size"] == s])["run_id"] for s in sizes]
        fail(f"{name}: runs prove different sizes {sizes} ({', '.join(examples)})")
    if published and published["type"] == "optimal" and sizes and sizes[0] != published["value"]:
        fail(f"{name}: a run proves {sizes[0]}, the published optimum is {published['value']}")
    if published and sizes and sizes[0] > published["value"]:
        fail(f"{name}: a run proves {sizes[0]}, but a certificate of size {published['value']} exists")
    highs = [r for r in proofs if r["method"] == "highs"]
    at_lp = [r for r in runs if r["size"] == lp]
    if highs:
        return {"instance": name, "type": "optimal", "value": highs[0]["size"], "source": first(highs)["run_id"]}
    if published and published["type"] == "optimal":
        return {"instance": name, **published}
    if proofs:
        return {"instance": name, "type": "optimal", "value": sizes[0], "source": first(proofs)["run_id"]}
    if at_lp:
        return {"instance": name, "type": "optimal", "value": lp, "source": first(at_lp)["run_id"]}
    if published:
        return {"instance": name, **published}
    if not runs:
        return None
    size = min(r["size"] for r in runs)
    return {"instance": name, "type": "best_known", "value": size,
            "source": first([r for r in runs if r["size"] == size])["run_id"]}


def check_row(row: dict, lp: int, runs: list[dict]) -> None:
    """The value against the LP bound and every cover of the campaign."""
    name, value = row["instance"], row["value"]
    if lp > value:
        fail(f"{name}: LP bound {lp} above the value {value}")
    if runs:
        best = first([r for r in runs if r["size"] == min(r["size"] for r in runs)])
        if best["size"] < value:
            kind = "optimum" if row["type"] == "optimal" else "best known value"
            fail(f"{name}: run {best['run_id']} has a cover of size {best['size']}, below the {kind} {value}")


def build(folder: Path = RAW, benchmarks_only: bool = False, complete: bool = True) -> tuple[list[dict], dict]:
    """Rows of the reference file, in the order of the manifest, and the number of instances left out by group."""
    manifest = read_manifest(MANIFEST)
    groups = ("benchmark",) if benchmarks_only else FIXED_GROUPS + GENERATED_GROUPS
    targets = [n for n, e in manifest.items() if e["group"] in groups]
    fixed = {n: read_instance(ROOT / manifest[n]["file"]) for n in targets if manifest[n]["group"] in FIXED_GROUPS}
    benchmarks = {n for n in targets if manifest[n]["group"] == "benchmark"}
    literature = read_literature(benchmarks)
    check_certificates(literature, fixed)
    runs = {} if benchmarks_only else campaign_runs(manifest, folder)

    rows, missing, left_out = [], [], {}
    for name in targets:
        group = manifest[name]["group"]
        if group in GENERATED_GROUPS and not runs.get(name):
            left_out[group] = left_out.get(group, 0) + 1
            continue
        inst = fixed[name] if name in fixed else read_instance(ROOT / manifest[name]["file"])
        lp = lp_row(inst)
        row = value_row(name, literature.get(name), runs.get(name, []), lp["value"])
        if row is None:
            missing.append(name)
            continue
        check_row(row, lp["value"], runs.get(name, []))
        rows += [row, lp]
    if missing:
        fail(f"no reference value for {missing}: run the plan of the experiment reference first")
    incomplete = {g: k for g, k in left_out.items() if g in COMPLETE_GROUPS}
    if complete and incomplete:
        fail(f"instances without any run: {incomplete}. Every instance of Q1 and Q3-C has runs in phase 1")
    return rows, left_out


def check_up_to_date(path: Path = OUTPUT, folder: Path = RAW) -> dict[str, list[dict]]:
    """Stop if the reference file is not the one this script would write now from the runs of the folder.

    The LP bounds are taken from the file, so the check takes seconds. Returns the runs by instance."""
    stale = f"{path.name} is out of date with the runs of {folder.name}: run python -m campaign.make_references"
    stored = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            stored.setdefault(row["instance"], {})[row["type"]] = {**row, "value": int(row["value"])}
    manifest = read_manifest(MANIFEST)
    runs = campaign_runs(manifest, folder)
    literature = read_literature({n for n, e in manifest.items() if e["group"] == "benchmark"})
    unknown = sorted(set(stored) - set(manifest))
    if unknown:
        fail(f"{stale} ({unknown[0]} is not in the manifest)")
    for name, entry in manifest.items():
        if entry["group"] in GENERATED_GROUPS and not runs.get(name):
            if name in stored:
                fail(f"{stale} ({name} has a value but no run)")
            continue
        if "lp_bound" not in stored.get(name, {}):
            fail(f"{stale} ({name} is missing)")
        row = value_row(name, literature.get(name), runs.get(name, []), stored[name]["lp_bound"]["value"])
        if row is None or set(stored[name]) != {row["type"], "lp_bound"} or stored[name][row["type"]] != row:
            fail(f"{stale} ({name} changed)")
    return runs


def to_csv(rows: list[dict]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=REFERENCE_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--benchmarks-only", action="store_true",
                        help="write the benchmarks only, without the runs")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--runs", type=Path, default=RAW, help="folder of the run files (default results/raw)")
    args = parser.parse_args(argv)
    campaign = args.output.resolve() == OUTPUT.resolve()
    if args.benchmarks_only and campaign:
        fail("--benchmarks-only must not write data/reference.csv, which needs the camera halls")
    if args.runs.resolve() != RAW.resolve() and campaign:
        fail("data/reference.csv is written from the runs of the campaign only, in results/raw")

    rows, left_out = build(args.runs, args.benchmarks_only, complete=args.runs.resolve() == RAW.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(to_csv(rows), encoding="utf-8", newline="\n")
    refs = read_references(args.output)
    kinds = [r.kind for r in refs.values()]
    print(f"{len(refs)} instances written to {args.output}: "
          f"{kinds.count('optimal')} optimal, {kinds.count('best_known')} best known")
    if left_out:
        print("generated instances without any run, left out: "
              + ", ".join(f"{g} {k}" for g, k in sorted(left_out.items())))


if __name__ == "__main__":
    sys.exit(main())
