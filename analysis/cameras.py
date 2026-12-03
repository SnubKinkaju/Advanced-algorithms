"""Summarize Q5 campaign files and draw the smallest verified cover of each hall."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from setcover.camera import SPECS
from setcover.io import read_instance
from setcover.registry import METHODS
from setcover.result import Result, verify

ROOT = Path(__file__).resolve().parents[1]
LAYOUTS = ROOT / "data/instances/camera"
RAW = ROOT / "results/raw"
HALLS = {"camera_small": (16, 8), "camera_large": (24, 16), **{s.name: (s.width, s.height) for s in SPECS}}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_references(path):
    refs = defaultdict(dict)
    for row in read_csv(path):
        instance, kind = row["instance"], row["type"]
        if instance not in HALLS:
            continue
        value = int(row["value"])
        if value <= 0 or kind in refs[instance] or kind not in {"optimal", "best_known", "lp_bound"}:
            raise ValueError(f"{instance}: invalid or duplicate reference {kind}={value}")
        refs[instance][kind] = value
    for instance, values in refs.items():
        if "optimal" in values and "best_known" in values:
            raise ValueError(f"{instance}: ambiguous reference type")
        upper = values.get("optimal", values.get("best_known"))
        if upper is not None and values.get("lp_bound", 0) > upper:
            raise ValueError(f"{instance}: LP bound exceeds the reference cover size")
    return refs


def read_solutions(path):
    solutions = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            entry = json.loads(line)
            key = entry["run_id"]
            if key in solutions:
                raise ValueError(f"{key}: duplicate solution")
            solutions[key] = entry["selected"]
    return solutions


def checked_cover(row, selected, inst, index_order):
    run_id = row["run_id"]
    if not isinstance(selected, list) or any(type(j) is not int or not 0 <= j < inst.m for j in selected):
        raise ValueError(f"{run_id}: invalid camera indices")
    shuffle = int(row["shuffle"])
    if shuffle:
        if index_order is None:
            raise ValueError(f"{run_id}: specify --indices for shuffled runs")
        if index_order == "numpy-shuffled":
            import numpy as np

            perm = np.random.default_rng(shuffle).permutation(inst.m)
            selected = [int(perm[j]) for j in selected]
    size = int(row["size"])
    try:
        verify(inst, Result(selected=selected, size=size, status=row["status"]))
    except ValueError as exc:
        raise ValueError(f"{run_id}: {exc}") from exc
    return selected


def analyze(batch, references, index_order=None):
    rows = read_csv(batch / "q5.csv")
    if not rows:
        raise ValueError("q5.csv contains no runs")
    solutions = read_solutions(batch / "q5-solutions.jsonl")
    instances = {name: read_instance(LAYOUTS / f"{name}.txt") for name in HALLS}
    refs = read_references(references)
    groups = defaultdict(list)
    winners = {}
    seen = set()
    for row in rows:
        key, name, method = row["run_id"], row["instance"], row["method"]
        if key in seen or name not in instances or row["experiment"] != "Q5":
            raise ValueError(f"{key}: duplicate run or unexpected Q5 instance")
        seen.add(key)
        budget = float(row["time_limit"])
        if not math.isfinite(budget) or budget < 0 or method not in METHODS:
            raise ValueError(f"{key}: unknown method or invalid time budget")
        state = row["run_status"]
        if state not in {"ok", "not_run", "crash", "killed"}:
            raise ValueError(f"{key}: unknown run status {state}")
        group = groups[name, method, budget]
        size = None
        elapsed = None
        if state != "not_run":
            elapsed = float(row["time"])
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError(f"{key}: invalid elapsed time")
        if state == "ok":
            if row["valid"] != "1" or row["status"] not in {"optimal", "feasible", "none"}:
                raise ValueError(f"{key}: invalid solver result")
            if row["status"] == "none":
                if row["size"] or solutions.get(key):
                    raise ValueError(f"{key}: no cover expected for status 'none'")
            else:
                if key not in solutions:
                    raise ValueError(f"{key}: missing selected cameras")
                selected = checked_cover(row, solutions[key], instances[name], index_order)
                size = len(selected)
                lower = refs[name].get("lp_bound", 0)
                optimum = refs[name].get("optimal")
                contradicts_optimum = optimum is not None and (
                    size < optimum or (row["status"] == "optimal" and size != optimum)
                )
                if size < lower or contradicts_optimum:
                    raise ValueError(f"{key}: cover contradicts the supplied reference")
                # Rank placements by size; use run ID for a reproducible tie break.
                candidate = (size, key, method, selected)
                if name not in winners or candidate < winners[name]:
                    winners[name] = candidate
        group.append((state, elapsed, size))

    if solutions.keys() - seen:
        raise ValueError("solution IDs without matching Q5 runs")
    summaries = []
    for (name, method, budget), runs in sorted(groups.items()):
        sizes = [size for _, _, size in runs if size is not None]
        times = [elapsed for _, elapsed, _ in runs if elapsed is not None]
        values = refs[name]
        ref_type = next((k for k in ("optimal", "best_known") if k in values), None)
        ref = values.get(ref_type)
        bound = values.get("lp_bound")
        avg = mean(sizes) if sizes else None
        summaries.append(dict(
            instance=name, method=method, budget_s=budget, planned=len(runs),
            not_run=sum(state == "not_run" for state, _, _ in runs),
            attempted=len(times), crashed=sum(s == "crash" for s, _, _ in runs),
            killed=sum(s == "killed" for s, _, _ in runs), valid_covers=len(sizes),
            overruns=sum(t > budget + 1 for t in times),
            best_size=min(sizes) if sizes else None, mean_size=avg,
            mean_time_s=mean(times) if times else None, reference_type=ref_type,
            reference=ref, lp_bound=bound,
            mean_gap_pct=100 * (avg - ref) / ref if sizes and ref else None,
            mean_lp_gap_pct=100 * (avg - bound) / bound if sizes and bound else None))
    return summaries, winners


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_report_tables(output, rows):
    from analysis.plotting import METHODS as plot_styles

    tables = []
    for name in HALLS:
        group = [r for r in rows if r["instance"] == name]
        if not group:
            continue
        hall = name.removeprefix("camera_").capitalize()
        info = group[0]
        reference = (info["reference_type"] or "unavailable").replace("_", " ")
        tables.extend([
            r"\begin{table}[htbp]\centering\small",
            r"\begin{tabular}{|l|r|r|r|r|r|r|}\hline",
            r"Method & Budget (s) & Covers/runs & Best & Time (s) & $g$ (\%) & $g_{LB}$ (\%) \\ \hline",
        ])
        for row in group:
            method = row["method"]
            label = plot_styles.get(method, (None, method))[1].replace("&", r"\&").replace("_", r"\_")
            if method == "greedy_clean":
                label = "Greedy (clean)"
            cells = [label, f'{row["budget_s"]:g}', f'{row["valid_covers"]}/{row["attempted"]}',
                     str(row["best_size"] or "--")]
            for key, precision in (("mean_time_s", ".3g"), ("mean_gap_pct", ".1f"), ("mean_lp_gap_pct", ".1f")):
                cells.append(format(row[key], precision) if row[key] is not None else "--")
            tables.append(" & ".join(cells) + r" \\ \hline")
        tables.extend([r"\end{tabular}",
                       rf"\caption{{{hall} hall. Reference ({reference}): {info['reference'] or '--'}. "
                       rf"LP lower bound: {info['lp_bound'] or '--'}.}}",
                       r"\end{table}"])
    (output / "q5-tables.tex").write_text("\n".join(tables) + "\n", encoding="utf-8")


def export(batch, references, index_order=None):
    from data.instances.camera.plot_layouts import draw

    rows, winners = analyze(batch, references, index_order)
    output = ROOT / "results/figures/cameras" if batch.resolve() == RAW else batch / "figures/cameras"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "summary.csv", rows)
    write_report_tables(output, rows)
    placements = []
    for name, dimensions in HALLS.items():
        path = output / f"{name}-best.pdf"
        if name in winners:
            size, run_id, method, indices = winners[name]
            cameras = [f"C{j + 1}" for j in sorted(indices)]
            draw(name, *dimensions, selected=cameras, output=path)
            placements.append(dict(instance=name, run_id=run_id, method=method, size=size, cameras=cameras))
        else:
            path.unlink(missing_ok=True)
    (output / "placements.json").write_text(json.dumps(placements, indent=2) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=RAW, help="directory containing the Q5 CSV and JSONL")
    parser.add_argument("--references", type=Path, default=ROOT / "data/reference.csv")
    parser.add_argument("--indices", choices=["original", "numpy-shuffled"],
                        help="coordinate system of selected indices for shuffled runs")
    args = parser.parse_args()
    try:
        print(export(args.batch, args.references, args.indices))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Q5 analysis: {exc}\n")
