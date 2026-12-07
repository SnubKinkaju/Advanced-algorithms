"""Write data/reference.csv for the benchmarks and the camera halls.

Usage, from the root of the repository:
    python -m campaign.make_references                  needs the reference runs of the campaign
    python -m campaign.make_references --benchmarks-only --output PATH
                                                        benchmarks only, to check them before the runs
    python -m campaign.make_references --runs DIR --output PATH
                                                        reference runs of another folder (trial, pilot)

Inputs:
- data/benchmarks/literature.csv: the published value of each benchmark, its type and its source;
- data/benchmarks/certificates.jsonl: a cover of that size for each benchmark, checked here on our file;
- results/raw/reference.csv and reference-solutions.jsonl: the runs of the experiment `reference`
  (HiGHS with 300 s, RWLS with 60 s), written by the campaign script.

Rules (protocol, section Reference values):
- a value is optimal only if HiGHS proves it, if a cover reaches the LP bound, or if the source is a
  published proof; otherwise it is best known;
- every benchmark value must be reached by its certificate, so no value is taken on trust;
- a source that is a reference key must exist in the bibliography of the protocol.
The generated instances are added after Q1, Q3-C and Q4, not by this script.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from setcover.bounds import lp_bound, regular_lp_value
from setcover.io import read_instance
from setcover.results import (REFERENCE_COLUMNS, check_covers, check_solutions, read_manifest,
                              read_references, read_runs, read_solutions)

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data/instances/manifest.csv"
LITERATURE = ROOT / "data/benchmarks/literature.csv"
CERTIFICATES = ROOT / "data/benchmarks/certificates.jsonl"
PROTOCOL = ROOT / "doc/protocol/m3-protocol.tex"
RAW = ROOT / "results/raw"
OUTPUT = ROOT / "data/reference.csv"
TARGET_GROUPS = ("benchmark", "camera")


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


def reference_runs(manifest: dict, folder: Path = RAW) -> dict[str, list[dict]]:
    """Valid runs of the experiment reference with a cover, by instance."""
    path = folder / "reference.csv"
    if not path.exists():
        return {}
    runs = [r for r in read_runs([path]) if r["experiment"] == "reference"]
    solutions = read_solutions([folder / "reference-solutions.jsonl"])
    check_solutions(runs, solutions)
    check_covers(runs, solutions, {n: ROOT / e["file"] for n, e in manifest.items()})
    by_instance = {}
    for run in runs:
        if run["run_status"] == "ok" and run["size"] is not None:
            by_instance.setdefault(run["instance"], []).append(run)
    return by_instance


def value_row(name: str, published: dict | None, runs: list[dict], lp: int) -> dict | None:
    proofs = [r for r in runs if r["method"] == "highs" and r["status"] == "optimal"]
    if proofs:
        proof = min(proofs, key=lambda r: r["size"])
        if published and proof["size"] > published["value"]:
            fail(f"{name}: HiGHS proves {proof['size']}, but a certificate of size {published['value']} exists")
        return {"instance": name, "type": "optimal", "value": proof["size"], "source": proof["run_id"]}
    if published:
        return {"instance": name, **published}
    if not runs:
        return None
    best = min(runs, key=lambda r: (r["size"], r["run_id"]))
    kind = "optimal" if best["size"] == lp else "best_known"
    return {"instance": name, "type": kind, "value": best["size"], "source": best["run_id"]}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--benchmarks-only", action="store_true",
                        help="write the benchmarks only, without the reference runs")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--runs", type=Path, default=RAW, help="folder of reference.csv (default results/raw)")
    args = parser.parse_args(argv)
    if args.benchmarks_only and args.output.resolve() == OUTPUT.resolve():
        fail("--benchmarks-only must not write data/reference.csv, which needs the camera halls")
    if args.runs.resolve() != RAW.resolve() and args.output.resolve() == OUTPUT.resolve():
        fail("data/reference.csv is written from the runs of the campaign only, in results/raw")

    manifest = read_manifest(MANIFEST)
    targets = [n for n, e in manifest.items() if e["group"] in TARGET_GROUPS]
    if args.benchmarks_only:
        targets = [n for n in targets if manifest[n]["group"] == "benchmark"]
    instances = {n: read_instance(ROOT / manifest[n]["file"]) for n in targets}
    benchmarks = {n for n in targets if manifest[n]["group"] == "benchmark"}
    literature = read_literature(benchmarks)
    check_certificates(literature, instances)
    runs = {} if args.benchmarks_only else reference_runs(manifest, args.runs)

    rows, missing = [], []
    for name in targets:
        lp = lp_row(instances[name])
        row = value_row(name, literature.get(name), runs.get(name, []), lp["value"])
        if row is None:
            missing.append(name)
            continue
        if lp["value"] > row["value"]:
            fail(f"{name}: LP bound {lp['value']} above the value {row['value']}")
        rows += [row, lp]
    if missing:
        fail(f"no reference value for {missing}: run the plan of the experiment reference first")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REFERENCE_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    refs = read_references(args.output)
    kinds = [r.kind for r in refs.values()]
    print(f"{len(refs)} instances written to {args.output}: "
          f"{kinds.count('optimal')} optimal, {kinds.count('best_known')} best known")


if __name__ == "__main__":
    sys.exit(main())
