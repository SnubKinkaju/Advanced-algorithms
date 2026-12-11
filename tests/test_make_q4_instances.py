import shutil
from collections import Counter
from pathlib import Path

import pytest

from campaign import make_q4_instances as mq
from setcover.results import read_folds, read_manifest

ROOT = Path(__file__).resolve().parent.parent


def cell(n, p, successes, runs=10, m=None):
    return {"n": n, "m": m or 2 * n, "p": p, "runs": runs, "successes": successes}


@pytest.mark.parametrize("successes, inside", [(0, False), (1, True), (5, True), (9, True), (10, False)])
def test_range_is_ten_to_ninety_percent_included(successes, inside):
    assert mq.in_range(cell(70, 0.1, successes)) is inside


def test_zone_takes_the_settings_in_range():
    settings = [cell(60, 0.1, 10), cell(70, 0.1, 8), cell(80, 0.1, 4), cell(100, 0.1, 0), cell(100, 0.2, 0)]
    rule, chosen = mq.zone(settings)
    assert rule == "rate" and [(c["n"], c["p"]) for c in chosen] == [(70, 0.1), (80, 0.1)]


def test_zone_falls_back_on_the_crossing_of_fifty_percent():
    settings = [cell(10, 0.1, 10), cell(15, 0.1, 10), cell(20, 0.1, 0), cell(25, 0.1, 10), cell(30, 0.1, 0),
                cell(10, 0.2, 10), cell(15, 0.2, 10),
                cell(10, 0.3, 10), cell(15, 0.3, 10), cell(20, 0.3, 0)]
    rule, chosen = mq.zone(settings)
    assert rule == "crossing"
    assert [(c["n"], c["p"]) for c in chosen] == [(15, 0.1), (20, 0.1), (15, 0.3), (20, 0.3)]


def test_zone_without_any_setting_stops():
    with pytest.raises(SystemExit, match="no setting"):
        mq.zone([cell(10, 0.1, 10), cell(15, 0.1, 10)])


def test_draw_follows_the_protocol():
    rows = mq.draw_blocks([cell(70, 0.1, 8), cell(80, 0.1, 4)])
    assert len(rows) == 300
    blocks = {}
    for r in rows:
        blocks.setdefault(r["block"], set()).add((r["n"], r["m"], r["p"]))
    assert sorted(blocks) == [f"q4_b{b:02d}" for b in range(1, 31)]
    assert all(len(v) == 1 for v in blocks.values())
    assert Counter(r["block"] for r in rows) == {b: 10 for b in blocks}
    assert Counter(r["m"] // r["n"] for r in rows) == {1: 100, 2: 100, 4: 100}
    assert all(70 <= r["n"] <= 80 and r["p"] == 0.1 and r["group"] == "q4-extra" for r in rows)
    assert [r["seed"] for r in rows] == list(range(400001, 400301))
    assert {min(r["n"] for r in rows), max(r["n"] for r in rows)} == {70, 80}


def test_draw_of_p_stays_in_its_range():
    rows = mq.draw_blocks([cell(30, 0.1, 5), cell(40, 0.2, 5)])
    assert all(30 <= r["n"] <= 40 and 0.1 <= r["p"] <= 0.2 for r in rows)
    assert len({r["p"] for r in rows}) > 1


def q4_run(name, status="optimal", run_status="ok", budget=10.0, method="branch_and_bound_v2", rid=None):
    return {"run_id": rid or f"q4-{name}", "experiment": "Q4", "method": method, "instance": name,
            "time_limit": budget, "run_status": run_status, "status": status,
            "time": None if run_status == "not_run" else 1.0}


@pytest.fixture
def small_manifest():
    return {f"i{k}": {"group": "q1a", "n": 70 if k < 4 else 80, "m": 140 if k < 4 else 160, "p": 0.1}
            for k in range(8)} | {"b1": {"group": "benchmark", "n": 5, "m": 5, "p": None}}


def test_rates_count_failures_and_ignore_other_runs(small_manifest):
    runs = [q4_run(f"i{k}", status="optimal" if k in (0, 1, 4) else "feasible") for k in range(8)]
    runs[2] = q4_run("i2", status=None, run_status="crash")
    runs[4] = {**runs[4], "time": 11.5}
    runs += [q4_run("i0", method="rwls", rid="q4-r0"), q4_run("b1", rid="q4-b1")]
    settings = mq.success_rates(small_manifest, runs, 10.0)
    assert [(c["n"], c["runs"], c["successes"]) for c in settings] == [(70, 4, 2), (80, 4, 0)]


@pytest.mark.parametrize("change, message", [
    (lambda runs: runs.pop(), "without a run"),
    (lambda runs: runs.append(q4_run("i0", rid="q4-again")), "two runs"),
    (lambda runs: runs.__setitem__(0, q4_run("i0", budget=5.0)), "budget"),
    (lambda runs: runs.__setitem__(0, q4_run("i0", run_status="not_run")), "not_run"),
])
def test_rates_refuse_incomplete_runs(small_manifest, change, message):
    runs = [q4_run(f"i{k}") for k in range(8)]
    change(runs)
    with pytest.raises(SystemExit, match=message):
        mq.success_rates(small_manifest, runs, 10.0)


def copy_root(tmp_path: Path) -> Path:
    """The files make_q4_instances reads and writes, without the additional instances."""
    root = tmp_path / "repo"
    (root / mq.GENERATED).mkdir(parents=True)
    lines = (ROOT / mq.MANIFEST).read_text().splitlines(keepends=True)
    (root / mq.MANIFEST).write_text("".join(l for l in lines if ",q4-extra," not in l))
    extra = {Path(e["file"]).name for e in read_manifest(ROOT / mq.MANIFEST).values() if e["group"] == "q4-extra"}
    sums = (ROOT / mq.SUMS).read_text().splitlines(keepends=True)
    (root / mq.SUMS).write_text("".join(l for l in sums if l.split("  ")[1].strip() not in extra))
    (root / mq.BUDGETS).parent.mkdir(parents=True)
    shutil.copy(ROOT / mq.BUDGETS, root / mq.BUDGETS)
    (root / mq.RAW).mkdir(parents=True)
    shutil.copy(ROOT / mq.RAW / "q4.csv", root / mq.RAW / "q4.csv")
    return root


@pytest.fixture(scope="module")
def drawn(tmp_path_factory):
    root = copy_root(tmp_path_factory.mktemp("q4"))
    mq.write(root)
    return root


def test_write_then_check_passes(drawn):
    mq.check(drawn)
    manifest = read_manifest(drawn / mq.MANIFEST)
    folds = read_folds(drawn / mq.FOLDS, manifest)
    assert sum(e["group"] == "q4-extra" for e in manifest.values()) == 300
    assert len(folds) == 810
    sizes = Counter(folds.values())
    assert max(sizes.values()) - min(sizes.values()) <= 20


def test_folds_never_split_a_block_and_hold_both_kinds(drawn):
    manifest = read_manifest(drawn / mq.MANIFEST)
    folds = read_folds(drawn / mq.FOLDS, manifest)
    kinds = {(f, manifest[n]["group"] == "q4-extra") for n, f in folds.items()}
    assert kinds == {(f, k) for f in range(1, 6) for k in (True, False)}
    extra = Counter(folds[n] for n, e in manifest.items() if e["group"] == "q4-extra")
    assert extra == {f: 60 for f in range(1, 6)}
    shared = [n for n, e in manifest.items() if e["block"] == "q1_n10_r2_p0.2"]
    assert {e["group"] for n, e in manifest.items() if n in shared} == {"q1a", "q1b"}
    assert len({folds[n] for n in shared}) == 1


def test_second_write_is_refused(drawn):
    with pytest.raises(SystemExit, match="drawn once"):
        mq.write(drawn)


@pytest.mark.parametrize("target, message", [("instance", "differ"), ("zone", "zone"), ("folds", "folds")])
def test_check_finds_a_changed_file(drawn, tmp_path, target, message):
    root = tmp_path / "copy"
    shutil.copytree(drawn, root)
    if target == "instance":
        name = Path(next(e["file"] for e in read_manifest(root / mq.MANIFEST).values()
                         if e["group"] == "q4-extra")).name
        path = root / mq.GENERATED / name
        path.write_text(path.read_text() + "\n")
    elif target == "zone":
        path = root / mq.ZONE
        path.write_text(path.read_text().replace('"draw_seed": 4', '"draw_seed": 5'))
    else:
        lines = (root / mq.FOLDS).read_text().splitlines(keepends=True)
        (root / mq.FOLDS).write_text("".join(lines[:1] + lines[2:] + lines[1:2]))
    with pytest.raises(SystemExit, match=message):
        mq.check(root)


def test_committed_draw_matches_a_new_build():
    manifest = read_manifest(ROOT / mq.MANIFEST)
    if not any(e["group"] == "q4-extra" for e in manifest.values()):
        pytest.skip("the additional instances of Q4 are not drawn yet")
    mq.check(ROOT)
