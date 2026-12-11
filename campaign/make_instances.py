"""Write the generated instances of the protocol and the manifest of every instance.

Usage, from the root of the repository:
    python -m campaign.make_instances           write the instances, the manifest and SHA256SUMS
    python -m campaign.make_instances --check   regenerate in a temporary folder and compare

The instances are written once and committed. Nobody regenerates them on their own machine
(protocol, section Instances). The check only proves that the committed files come from this script.
The 300 additional instances of Q4 are drawn after the runs of Q4 on the instances of Q1,
by campaign/make_q4_instances.py, which adds them to the manifest and to SHA256SUMS; they are not
written here, and the check leaves their rows and files to that script.
"""

import argparse
import csv
import hashlib
import re
import sys
import tempfile
from pathlib import Path

from setcover.generator import generate
from setcover.io import read_instance, write_orlib
from setcover.results import MANIFEST_COLUMNS, read_manifest

ROOT = Path(__file__).resolve().parent.parent
GENERATED = Path("data/instances/generated")
MANIFEST = Path("data/instances/manifest.csv")
SUMS = GENERATED / "SHA256SUMS"
BENCHMARKS = Path("data/benchmarks")
CAMERA = Path("data/instances/camera")
CAMERA_HALLS = ("camera_small", "camera_large", "camera_fov_small", "camera_fov_medium", "camera_fov_large")
PER_SETTING = 10

Q1A_SIZES = (10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 100)
Q1A_DENSITIES = (0.1, 0.2, 0.3)
Q1B_SIZES = (10, 12, 14, 16, 18, 20)
Q1B_RATIOS = (2, 4, 8)
Q1B_DENSITY = 0.2
Q3C_CENTER = (500, 2, 0.02)
Q3C_DENSITIES = (0.01, 0.02, 0.05, 0.1)
Q3C_RATIOS = (1, 2, 4, 8)
Q3C_SIZES = (200, 500, 1000, 2000)

# Each group has its own range of generator seeds, so that no two instances share a seed.
FIRST_SEED = {"q1a": 100001, "q1b": 200001, "q3c": 300001}
EXPECTED = {"q1a": 330, "q1b": 180, "q3c": 100}


def q1_block(n: int, ratio: int, p: float) -> str:
    return f"q1_n{n}_r{ratio}_p{p:g}"


def settings() -> list[tuple[str, str, int, int, float]]:
    """(group, block, n, m, p) for every setting, in the order of the protocol."""
    out = []
    for n in Q1A_SIZES:
        for p in Q1A_DENSITIES:
            out.append(("q1a", q1_block(n, 2, p), n, 2 * n, p))
    for n in Q1B_SIZES:
        for ratio in Q1B_RATIOS:
            out.append(("q1b", q1_block(n, ratio, Q1B_DENSITY), n, ratio * n, Q1B_DENSITY))
    n0, r0, p0 = Q3C_CENTER
    q3c = [(n0, r0, p) for p in Q3C_DENSITIES]
    q3c += [(n0, r, p0) for r in Q3C_RATIOS]
    q3c += [(n, r0, 10 / n) for n in Q3C_SIZES]
    seen = set()
    for n, ratio, p in q3c:
        if (n, ratio, p) in seen:
            continue
        seen.add((n, ratio, p))
        out.append(("q3c", f"q3c_n{n}_r{ratio}_p{p:g}", n, ratio * n, p))
    return out


def generated_rows() -> list[dict]:
    rows, next_seed = [], dict(FIRST_SEED)
    for group, block, n, m, p in settings():
        for _ in range(PER_SETTING):
            seed = next_seed[group]
            next_seed[group] += 1
            rows.append({"group": group, "block": block, "n": n, "m": m, "p": p, "seed": seed})
    counts = {g: sum(r["group"] == g for r in rows) for g in EXPECTED}
    if counts != EXPECTED:
        raise SystemExit(f"wrong number of instances per group: {counts}, expected {EXPECTED}")
    return rows


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_generated(rows: list[dict], folder: Path) -> list[dict]:
    folder.mkdir(parents=True, exist_ok=True)
    manifest = []
    for row in rows:
        inst = generate(row["n"], row["m"], row["p"], row["seed"])
        path = folder / f"{inst.name}.txt"
        write_orlib(inst, path)
        manifest.append({"instance": inst.name, "file": (GENERATED / path.name).as_posix(),
                         "family": "generated", "group": row["group"], "block": row["block"],
                         "n": inst.n, "m": inst.m, "p": f"{row['p']:g}", "seed": row["seed"],
                         "density": f"{inst.density:.10g}"})
    return manifest


def number_in_name(path: Path) -> int:
    """scpcyc06 -> 6, data.243 -> 243, so that sts15 comes before sts135."""
    return int(re.findall(r"\d+", path.name)[-1])


def fixed_rows() -> list[dict]:
    """Benchmarks and camera halls, read from their committed files."""
    files = [(f, f.parent.name, "benchmark", f.parent.name)
             for family in ("e", "clr", "cyc", "sts")
             for f in sorted((g for g in (ROOT / BENCHMARKS / family).iterdir() if g.name != "README.md"),
                             key=number_in_name)]
    files += [(ROOT / CAMERA / f"{hall}.txt", "camera", "camera", "camera") for hall in CAMERA_HALLS]
    rows = []
    for path, family, group, block in files:
        inst = read_instance(path)
        rows.append({"instance": inst.name, "file": path.relative_to(ROOT).as_posix(),
                     "family": family, "group": group, "block": block, "n": inst.n, "m": inst.m,
                     "p": "", "seed": "", "density": f"{inst.density:.10g}"})
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_sums(folder: Path, names: list[str]) -> str:
    return "".join(f"{sha256(folder / name)}  {name}\n" for name in names)


def build(out_root: Path) -> None:
    folder = out_root / GENERATED
    if folder.exists() and any(folder.iterdir()):
        raise SystemExit(f"{folder} is not empty: the instances are written once. "
                         "Use --check to compare them with a new generation.")
    generated = write_generated(generated_rows(), folder)
    names = [Path(r["file"]).name for r in generated]
    if len(set(names)) != len(names):
        raise SystemExit("two generated instances have the same name")
    (out_root / SUMS).write_text(write_sums(folder, names), newline="\n")
    rows = fixed_rows() + generated
    write_csv(out_root / MANIFEST, rows)
    read_manifest(out_root / MANIFEST)
    print(f"{len(generated)} generated instances, {len(rows)} instances in the manifest")


def own_manifest_text(path: Path) -> str:
    """The manifest without the rows of the additional instances of Q4, which make_q4_instances.py writes."""
    lines = path.read_text().splitlines(keepends=True)
    rows = csv.DictReader(lines)
    kept = [lines[0]] + [line for line, row in zip(lines[1:], rows) if row["group"] != "q4-extra"]
    return "".join(kept)


def check() -> None:
    committed = dict(reversed(line.split("  ")) for line in (ROOT / SUMS).read_text().splitlines())
    extra = {Path(e["file"]).name for e in read_manifest(ROOT / MANIFEST).values() if e["group"] == "q4-extra"}
    committed = {name: digest for name, digest in committed.items() if name not in extra}
    with tempfile.TemporaryDirectory() as tmp:
        fresh = write_generated(generated_rows(), Path(tmp) / GENERATED)
        rows = fixed_rows() + fresh
        write_csv(Path(tmp) / "manifest.csv", rows)
        if (Path(tmp) / "manifest.csv").read_text() != own_manifest_text(ROOT / MANIFEST):
            raise SystemExit("the manifest differs from a new generation")
        names = [Path(r["file"]).name for r in fresh]
        if set(names) != set(committed):
            raise SystemExit("the set of generated files differs from SHA256SUMS")
        differ = [n for n in names if sha256(Path(tmp) / GENERATED / n) != committed[n]]
    on_disk = [n for n in names if sha256(ROOT / GENERATED / n) != committed[n]]
    if differ or on_disk:
        raise SystemExit(f"{len(differ)} regenerated and {len(on_disk)} committed files differ "
                         f"from SHA256SUMS, e.g. {(differ + on_disk)[:3]}")
    manifest = read_manifest(ROOT / MANIFEST)
    for name, entry in manifest.items():
        inst = read_instance(ROOT / entry["file"])
        if (inst.name, inst.n, inst.m) != (name, entry["n"], entry["m"]):
            raise SystemExit(f"{name}: the file does not match the manifest")
        if abs(inst.density - entry["density"]) > 1e-9:
            raise SystemExit(f"{name}: measured density {inst.density} != {entry['density']}")
    print(f"check passed: {len(names)} generated files identical, {len(manifest)} instances match the manifest")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="regenerate and compare, write nothing")
    args = parser.parse_args()
    check() if args.check else build(ROOT)


if __name__ == "__main__":
    sys.exit(main())
