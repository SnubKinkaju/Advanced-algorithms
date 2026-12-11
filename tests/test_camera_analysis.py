"""Tests of analysis/cameras.py on small batches written in the format of the data contract.

The runs use the real hand-made hall camera_small (8 points, 6 candidate cameras, optimum 3),
read through the manifest. Its candidates, as indices of the file, cover the points:
0: {0, 4}, 1: {0, 1}, 2: {4, 5}, 3: {1, 2, 5, 6}, 4: {2, 3}, 5: {3, 7}.
The only cover of 3 cameras is [0, 3, 5]; adding any other candidate gives a cover of 4.
Every expected value is computed by hand from the rules of the contract and of the protocol.
"""

import subprocess
import sys
from pathlib import Path

import pytest

from analysis.cameras import (FOV_HALLS, ROOT, analyze, average_ranks, check_halls_against_coordinates,
                              compare_ranks, export,
                              reach_curves, table_cells)
from setcover.results import HEURISTIC, Reference, parse_run, read_manifest
from test_results import base_run, write_csv, write_jsonl

HALL = "camera_small"
COVERS = {3: [0, 3, 5], 4: [0, 3, 4, 5], 5: [0, 1, 3, 4, 5], 6: [0, 1, 2, 3, 4, 5]}
RECORDED = ("rwls", "simulated_annealing", "branch_and_bound_v2")   # methods with a trajectory
RESULT_CELLS = ("size", "status", "timed_out", "stop_reason", "lower_bound", "nodes", "best_time",
                "lp_time", "valid")


def run(method, size, shuffle=1, time=1.0, budget=10, status=None, selected=None, trajectory=None):
    """A valid row of Q5 on camera_small. The cover is the one of COVERS with this size, unless
    selected is given. A method that records a trajectory finds its cover at best_time = time / 2,
    and its trajectory is the single point (best_time, size), unless trajectory is given: best_time
    is then the time of its last point."""
    recorded = method in RECORDED
    if recorded and trajectory is None:
        trajectory = [[time / 2, size]]
    row = base_run(experiment="Q5", method=method, instance=HALL, family="camera", n="8", m="6",
                   p="", density="0.2916666667", shuffle=str(shuffle), seed=str(1000 + shuffle),
                   time_limit=str(budget), size=str(size),
                   status=status or ("optimal" if method.startswith(("branch", "brute", "dp")) else "feasible"),
                   timed_out="0", time=str(time), best_time=str(trajectory[-1][0]) if recorded else "")
    row["selected"] = list(selected if selected is not None else COVERS[size])
    if recorded:
        row["trajectory"] = trajectory
    return row


def stopped(method, run_status, shuffle=1, time="12.5", budget=10):
    """A run that was killed, crashed or not run: no result and no solution line."""
    row = run(method, 3, shuffle, budget=budget)
    row.pop("selected")
    row.pop("trajectory", None)
    for name in RESULT_CELLS:
        row[name] = ""
    row["run_status"] = run_status
    if run_status == "not_run":
        for name in ("time", "setup_time", "base_memory_mb", "peak_memory_mb"):
            row[name] = ""
    else:
        row.update(time=time, error="stopped by the campaign script")
        if run_status == "killed":
            row["peak_memory_mb"] = ""
    return row


def write_batch(tmp_path, runs, reference=("optimal", 3), lp_bound=3):
    """Write q5.csv, q5-solutions.jsonl and a reference file; return the path of the latter."""
    rows, lines = [], []
    for number, row in enumerate(runs, start=1):
        row = dict(row, run_id=f"q5-{number:05d}")
        selected = row.pop("selected", None)
        trajectory = row.pop("trajectory", None)
        rows.append(row)
        if row["run_status"] == "ok":
            line = {"run_id": row["run_id"], "selected": selected}
            if trajectory is not None:
                line["trajectory"] = trajectory
            lines.append(line)
    write_csv(tmp_path / "q5.csv", rows)
    write_jsonl(tmp_path / "q5-solutions.jsonl", lines)
    refs = tmp_path / "reference.csv"
    kind, value = reference
    refs.write_text(f"instance,type,value,source\n{HALL},{kind},{value},test\n{HALL},lp_bound,{lp_bound},test\n",
                    encoding="utf-8")
    return refs


def rows_of(result, method):
    return [r for r in result["rows"] if r["method"] == method]


def test_sizes_gaps_and_hits_of_one_heuristic(tmp_path):
    sizes = [3, 4, 4, 5]
    runs = [run("greedy", size, shuffle=k, time=0.01) for k, size in enumerate(sizes, start=1)]
    # The killed run was stopped 60 s after its budget, so it also counts as an overrun.
    runs += [stopped("greedy", "killed", shuffle=5, time="70.0"), stopped("greedy", "crash", shuffle=6, time="0.2")]
    (row,) = analyze(tmp_path, write_batch(tmp_path, runs))["rows"]
    assert (row["order"], row["shuffles"], row["runs"], row["covers"]) == ("shuffles", "1-6", 6, 4)
    assert (row["killed"], row["crashed"], row["not_run"], row["overruns"]) == (1, 1, 0, 1)
    assert (row["best_size"], row["median_size"], row["worst_size"]) == (3, 4, 5)
    assert row["mean_size"] == pytest.approx(4)
    assert row["gap_pct"] == pytest.approx(100 / 3)               # (4 - 3) / 3
    assert row["lp_gap_pct"] == pytest.approx(100 / 3)
    # Only the cover of 3 reaches z_ref; greedy has no trajectory, so its time is the run time.
    assert (row["hits"], row["mean_hit_time_s"]) == (1, pytest.approx(0.01))
    assert row["proved"] is None and row["mean_time_s"] == pytest.approx(0.01)


def test_file_order_and_shuffles_give_two_rows(tmp_path):
    # M3: branch and bound v2 on the file order (3 cameras) and on shuffle 1 (4 cameras, stopped by
    # its budget). Averaging them would give 3.5, which the contract forbids.
    runs = [run("branch_and_bound_v2", 3, shuffle=0, time=0.5, budget=60),
            run("branch_and_bound_v2", 4, shuffle=1, time=60.0, budget=60, status="feasible")]
    file_order, shuffled = rows_of(analyze(tmp_path, write_batch(tmp_path, runs)), "branch_and_bound_v2")
    assert (file_order["order"], file_order["shuffles"], file_order["mean_size"]) == ("file", "0", 3)
    assert (shuffled["order"], shuffled["shuffles"], shuffled["mean_size"]) == ("shuffles", "1", 4)
    assert (file_order["proved"], shuffled["proved"]) == (1, 0)
    assert (file_order["hits"], shuffled["hits"]) == (1, 0)


def test_greedy_file_order_is_not_averaged_with_its_shuffles(tmp_path):
    runs = [run("greedy", 5, shuffle=0)] + [run("greedy", 3, shuffle=k) for k in (1, 2)]
    file_order, shuffled = rows_of(analyze(tmp_path, write_batch(tmp_path, runs)), "greedy")
    assert (file_order["mean_size"], file_order["runs"]) == (5, 1)
    assert (shuffled["mean_size"], shuffled["runs"], shuffled["shuffles"]) == (3, 2, "1-2")


def test_cover_of_a_heuristic_with_an_overrun_is_not_used(tmp_path):
    # M4: RWLS, 4 cameras in 5 s, and 3 cameras in 12.5 s with a budget of 10 s (overrun).
    runs = [run("rwls", 4, shuffle=1, time=5.0), run("rwls", 3, shuffle=2, time=12.5)]
    result = analyze(tmp_path, write_batch(tmp_path, runs))
    (row,) = result["rows"]
    assert (row["runs"], row["covers"], row["overruns"]) == (2, 1, 1)
    assert (row["mean_size"], row["best_size"], row["median_size"], row["worst_size"]) == (4, 4, 4, 4)
    assert row["gap_pct"] == pytest.approx(100 / 3)
    assert row["hits"] == 0 and row["mean_hit_time_s"] is None
    assert row["mean_time_s"] == pytest.approx(5.0)               # the overrun is left out of the time
    # The best placement never comes from the overrun.
    assert result["placements"][HALL]["size"] == 4


def test_an_exact_method_with_an_overrun_keeps_its_cover_but_proves_nothing(tmp_path):
    runs = [run("branch_and_bound", 3, shuffle=0, time=62.0, budget=60)]
    (row,) = analyze(tmp_path, write_batch(tmp_path, runs))["rows"]
    assert (row["covers"], row["overruns"], row["mean_size"], row["proved"]) == (1, 1, 3, 0)


def test_time_to_reference_comes_from_the_trajectory(tmp_path):
    # The run goes through 5 cameras at 0.1 s, 3 at 1.0 s (z_ref) and ends at 4.0 s.
    runs = [run("simulated_annealing", 3, shuffle=1, time=4.0, trajectory=[[0.1, 5], [1.0, 3]])]
    (row,) = analyze(tmp_path, write_batch(tmp_path, runs))["rows"]
    assert row["mean_hit_time_s"] == pytest.approx(1.0)


def test_time_to_reference_stops_at_a_best_known_value(tmp_path):
    # Best known value 4: the run reaches it at 1.0 s and goes below it at 3.0 s.
    runs = [run("rwls", 3, shuffle=1, time=10.0, trajectory=[[0.1, 5], [1.0, 4], [3.0, 3]])]
    refs = write_batch(tmp_path, runs, reference=("best_known", 4))
    (row,) = analyze(tmp_path, refs)["rows"]
    assert row["mean_hit_time_s"] == pytest.approx(1.0)
    assert row["reference_type"] == "best_known" and row["gap_pct"] == pytest.approx(-25)


def test_selected_cameras_of_a_shuffled_run_are_already_in_file_order(tmp_path):
    # M2: the campaign writes every cover in the order of the file, so no index is converted.
    runs = [run("greedy_clean", 3, shuffle=7, selected=[5, 0, 3])]
    placement = analyze(tmp_path, write_batch(tmp_path, runs))["placements"][HALL]
    assert (placement["selected"], placement["shuffle"]) == ([0, 3, 5], 7)


def test_an_uncovered_point_stops_the_analysis(tmp_path):
    runs = [run("greedy", 3, selected=[0, 1, 3])]                 # points 3 and 7 are not seen
    with pytest.raises(ValueError, match="not covered"):
        analyze(tmp_path, write_batch(tmp_path, runs))


def test_a_cover_below_the_optimum_stops_the_analysis(tmp_path):
    runs = [run("greedy", 3)]
    with pytest.raises(ValueError, match="below the optimum"):
        analyze(tmp_path, write_batch(tmp_path, runs, reference=("optimal", 4), lp_bound=3))


def test_a_proof_that_disagrees_with_the_reference_stops_the_analysis(tmp_path):
    runs = [run("branch_and_bound_v2", 4, shuffle=0, budget=60)]
    with pytest.raises(ValueError, match="proves 4"):
        analyze(tmp_path, write_batch(tmp_path, runs))


def test_a_run_of_another_experiment_is_refused(tmp_path):
    row = run("greedy", 3)
    row["experiment"] = "Q2"
    with pytest.raises(ValueError, match="not a run of Q5"):
        analyze(tmp_path, write_batch(tmp_path, [row]))


def test_the_best_placement_is_the_smallest_usable_cover(tmp_path):
    runs = [run("greedy", 4, shuffle=1), run("rwls", 3, shuffle=2), run("simulated_annealing", 3, shuffle=1)]
    placement = analyze(tmp_path, write_batch(tmp_path, runs))["placements"][HALL]
    # Two covers of 3: the smallest run_id wins (q5-00002, the run of RWLS).
    assert (placement["run_id"], placement["method"], placement["size"]) == ("q5-00002", "rwls", 3)


def test_export_writes_the_files_of_the_report(tmp_path):
    runs = [run("greedy", 3, shuffle=0), run("rwls", 3, shuffle=1)]
    output = export(tmp_path, write_batch(tmp_path, runs))
    assert output == tmp_path / "figures/cameras"
    for name in ("summary.csv", "q5-tables.tex", "placements.json", f"{HALL}-best.pdf"):
        assert (output / name).exists(), name
    tables = (output / "q5-tables.tex").read_text(encoding="utf-8")
    assert r"\label{tab:q5-small}" in tables and "RWLS & 1 & 1/1 & 3 (3--3)" in tables


def test_median_of_an_even_number_of_covers(tmp_path):
    # Sizes 3, 4, 5, 5: median 4.5, mean 4.25, upper median 5.
    runs = [run("greedy", size, shuffle=k) for k, size in enumerate([3, 4, 5, 5], start=1)]
    (row,) = analyze(tmp_path, write_batch(tmp_path, runs))["rows"]
    assert (row["median_size"], row["mean_size"], row["best_size"], row["worst_size"]) == (4.5, 4.25, 3, 5)
    assert table_cells(row)[3] == "4.5 (3--5)"


def test_one_row_of_the_table(tmp_path):
    # LP bound 3 below z_ref = 4, so that g and g_LB differ: g = 0, g_LB = 1/3.
    runs = [run("rwls", 4, shuffle=1, time=5.0)]          # reaches z_ref at 2.5 s
    (row,) = analyze(tmp_path, write_batch(tmp_path, runs, reference=("best_known", 4)))["rows"]
    assert row["lp_gap_pct"] == pytest.approx(100 / 3) and row["gap_pct"] == 0
    assert table_cells(row) == ["RWLS", "1", "1/1", "4 (4--4)", "0.0", "33.3", "5.00", "1/1", "2.50", "--"]


def test_a_group_without_a_usable_cover(tmp_path):
    runs = [run("rwls", 3, shuffle=1, time=12.0), run("rwls", 4, shuffle=2, time=12.0)]   # two overruns
    result = analyze(tmp_path, write_batch(tmp_path, runs))
    (row,) = result["rows"]
    assert (row["covers"], row["mean_size"], row["gap_pct"], row["mean_time_s"]) == (0, None, None, None)
    assert table_cells(row) == ["RWLS", "1--2", "0/2", "--", "--", "--", "--", "0/2", "--", "--"]
    assert HALL not in result["placements"]


def test_a_proof_below_a_best_known_value_is_a_result(tmp_path):
    runs = [run("branch_and_bound_v2", 3, shuffle=0, budget=60)]
    (row,) = analyze(tmp_path, write_batch(tmp_path, runs, reference=("best_known", 4)))["rows"]
    assert (row["proved"], row["gap_pct"]) == (1, pytest.approx(-25))


def test_a_proof_above_a_best_known_value_stops_the_analysis(tmp_path):
    runs = [run("branch_and_bound_v2", 4, shuffle=0, budget=60)]
    with pytest.raises(ValueError, match="a cover of 3 is known"):
        analyze(tmp_path, write_batch(tmp_path, runs, reference=("best_known", 3)))


def test_not_run_rows_are_left_out_of_the_denominators(tmp_path):
    runs = [run("branch_and_bound_v2", 3, shuffle=0, budget=60),
            stopped("branch_and_bound_v2", "not_run", shuffle=0, budget=60)]
    (row,) = analyze(tmp_path, write_batch(tmp_path, runs))["rows"]
    assert (row["runs"], row["attempted"], row["not_run"]) == (2, 1, 1)
    cells = table_cells(row)
    assert (cells[2], cells[7], cells[9]) == ("1/1", "1/1", "1/1")


def test_the_caption_reports_the_stopped_runs(tmp_path):
    runs = [run("greedy", 3, shuffle=1), stopped("greedy", "killed", shuffle=2, time="70.0")]
    export(tmp_path, write_batch(tmp_path, runs))
    tables = (tmp_path / "figures/cameras/q5-tables.tex").read_text(encoding="utf-8")
    assert "Runs killed: 1, crashed: 0, not run: 0, overruns: 1." in tables
    runs = [run("greedy", 3, shuffle=1)]
    export(tmp_path, write_batch(tmp_path, runs))
    tables = (tmp_path / "figures/cameras/q5-tables.tex").read_text(encoding="utf-8")
    assert "No run was killed, crashed, skipped or over its budget." in tables


def test_curves_of_the_time_to_reach_the_reference():
    hall = FOV_HALLS[0]

    def parsed(run_id, method, shuffle, size, time, best_time=""):
        return parse_run(base_run(run_id=run_id, experiment="Q5", method=method, instance=hall,
                                  family="camera", n="138", m="428", density="0.14", shuffle=str(shuffle),
                                  seed=str(1000 + shuffle), size=str(size), time=str(time),
                                  best_time=str(best_time)))

    runs = [parsed("q5-00001", "rwls", 1, 8, 10.0, 0.3), parsed("q5-00002", "rwls", 2, 9, 10.0, 0.2),
            parsed("q5-00003", "greedy", 1, 8, 0.01), parsed("q5-00004", "greedy", 0, 8, 0.01)]
    solutions = {"q5-00001": {"trajectory": [[0.1, 10], [0.3, 8]]},
                 "q5-00002": {"trajectory": [[0.2, 9]]}}
    curves = reach_curves(runs, solutions, {hall: Reference(8, "optimal", 8)})
    # RWLS: one of its two runs reaches 8, at 0.3 s; the other one stays in the denominator.
    assert curves[hall]["rwls"] == {"times": [0.3], "runs": 2, "budget": 10.0}
    # Greedy: only the shuffles count, and its time is the running time.
    assert curves[hall]["greedy"] == {"times": [0.01], "runs": 1, "budget": 10.0}


def test_average_ranks_share_ties():
    assert average_ranks({"a": 10, "b": 12, "c": 10, "d": 9}) == {"d": 1, "a": 2.5, "c": 2.5, "b": 4}


def q3c_row(instance, entry, method, size, number):
    return base_run(run_id=f"q3c-{number:05d}", experiment="Q3-C", method=method, instance=instance,
                    family="generated", n=str(entry["n"]), m=str(entry["m"]), p=str(entry["p"]),
                    density=str(entry["density"]), shuffle="0", seed="1000", size=str(size),
                    best_time="1.0" if method in RECORDED else "")


def test_ranks_of_q3c_and_of_the_generated_halls(tmp_path):
    manifest = read_manifest(ROOT / "data/instances/manifest.csv")
    q3c = [e for e in manifest.values() if e["group"] == "q3c"]
    similar = next(e for e in q3c if e["m"] == 2 * e["n"] and e["p"] >= 0.05)
    other = next(e for e in q3c if e["m"] != 2 * e["n"])
    # On the similar instance RWLS and simulated annealing tie; on the other one RWLS is alone first.
    sizes = {similar["instance"]: dict(zip(HEURISTIC, (30, 31, 29, 20, 20))),
             other["instance"]: dict(zip(HEURISTIC, (30, 30, 29, 20, 22)))}
    rows = [q3c_row(name, manifest[name], method, size, number)
            for number, (name, method, size) in enumerate(
                ((n, m, s) for n, per in sizes.items() for m, s in per.items()), start=1)]
    write_csv(tmp_path / "q3c.csv", rows)
    halls = [{"instance": hall, "kind": "heuristic", "order": "shuffles", "method": method, "mean_size": size}
             for hall in FOV_HALLS for method, size in zip(HEURISTIC, (9, 10, 9, 8, 8))]
    ranks = {r["group"]: r for r in compare_ranks(halls, tmp_path)}
    everything, close = ranks["Q3-C, all settings"], ranks["Q3-C, m/n = 2 and p >= 0.05"]
    assert (everything["instances"], close["instances"]) == (2, 1)
    # greedy: ranks 4 and 4.5; RWLS: 1.5 and 1; simulated annealing: 1.5 and 2.
    assert (everything["greedy"], everything["rwls"], everything["simulated_annealing"]) == (4.25, 1.25, 1.75)
    assert (close["rwls"], close["simulated_annealing"], close["greedy_random"]) == (1.5, 1.5, 5)
    assert ranks["Generated halls"]["instances"] == 3 and ranks["Generated halls"]["greedy"] == 3.5


def test_no_q3c_file_gives_no_ranks(tmp_path):
    assert analyze(tmp_path, write_batch(tmp_path, [run("greedy", 3)]))["ranks"] is None


def test_the_script_runs_from_its_path(tmp_path):
    # M1: "python analysis/cameras.py" must find the data folder (imported to draw the halls),
    # like the other analysis scripts, and it no longer asks how the indices are written (M2).
    refs = write_batch(tmp_path, [run("greedy", 3, shuffle=1)])
    script = str(Path(ROOT) / "analysis/cameras.py")
    done = subprocess.run([sys.executable, script, "--batch", str(tmp_path), "--references", str(refs)],
                          cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / f"figures/cameras/{HALL}-best.pdf").exists()
    helped = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True)
    assert helped.returncode == 0 and "--indices" not in helped.stdout


def test_every_hall_file_matches_the_coordinates_of_its_hall():
    # Protocol, Q5: a placement is checked against the coordinates of the hall. Each camera of the
    # layout must see exactly the points of its subset in the file, in the five halls.
    manifest = read_manifest(ROOT / "data/instances/manifest.csv")
    names = ("camera_small", "camera_large") + FOV_HALLS
    check_halls_against_coordinates({name: ROOT / manifest[name]["file"] for name in names})


def test_a_hall_file_that_differs_from_its_coordinates_stops_the_analysis(tmp_path):
    from setcover.instance import make_instance
    from setcover.io import read_instance, write_orlib
    source = ROOT / "data/instances/camera/camera_small.txt"
    inst = read_instance(source)
    sets = [list(s) for s in inst.sets]
    sets[3] = sets[3][1:]                    # C4 now misses one of the points it sees
    write_orlib(make_instance("camera_small", inst.n, sets), tmp_path / "camera_small.txt")
    (tmp_path / "camera_small-layout.csv").write_bytes(source.with_name("camera_small-layout.csv").read_bytes())
    with pytest.raises(ValueError, match="camera C4"):
        check_halls_against_coordinates({"camera_small": tmp_path / "camera_small.txt"})
