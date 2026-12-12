import json

import numpy as np
import pytest

from analysis import learning as lr
from setcover.results import ContractError, Reference

EXACT, LOCAL = lr.EXACT, lr.LOCAL


def run(rid, method, status, time, size, lp_time=0.01, run_status="ok"):
    return {"run_id": rid, "method": method, "status": status, "time": time, "size": size,
            "run_status": run_status, "time_limit": 10.0, "lp_time": lp_time}


def sol(*points):
    return {"selected": [], "trajectory": [list(p) for p in points]}


def world():
    """Three instances with optimum 10: B&B v2 proves on a, fails holding 11 on b, proves at 10.5 s on c."""
    q4 = {("a", EXACT): (run("e1", EXACT, "optimal", 2.0, 10), sol((0.1, 12), (1.0, 10))),
          ("a", LOCAL): (run("l1", LOCAL, "feasible", 10.0, 10), sol((0.2, 11), (3.0, 10))),
          ("b", EXACT): (run("e2", EXACT, "feasible", 10.0, 11), sol((0.1, 11))),
          ("b", LOCAL): (run("l2", LOCAL, "feasible", 10.0, 10), sol((0.5, 12), (4.0, 10))),
          ("c", EXACT): (run("e3", EXACT, "optimal", 10.5, 10), sol((0.1, 10))),
          ("c", LOCAL): (run("l3", LOCAL, "feasible", 10.0, 10), sol((9.0, 10)))}
    refs = {n: Reference(10, "optimal", 8) for n in "abc"}
    return q4, refs


def test_scores_read_the_proof_and_the_trajectory_within_the_budget():
    q4, refs = world()
    rows = {r["instance"]: r for r in lr.strategy_scores(q4, list("abc"), refs)}
    assert rows["a"][EXACT] == 1.0 and rows["a"][LOCAL] == 0.0
    assert rows["b"][EXACT] == pytest.approx(-0.1) and rows["b"][LOCAL] == 0.0
    assert not rows["c"]["proved"] and rows["c"][EXACT] == 0.0
    assert rows["c"]["rules_differ"] and not rows["a"]["rules_differ"]


def test_complementarity_rule():
    q4, refs = world()
    step1 = lr.complementarity(lr.strategy_scores(q4, list("abc"), refs))
    assert step1["sbs"] == EXACT
    assert step1["mean"][EXACT] == pytest.approx((1 - 0.1 + 0) / 3)
    assert step1["vbs"] == pytest.approx(1 / 3)
    assert step1["vbs_minus_sbs"] == pytest.approx(0.1 / 3)
    assert not step1["selector_allowed"]
    assert (step1["proved"], step1["failures"], step1["failures_at_optimum"], step1["local_better"]) == (1, 2, 1, 1)
    assert step1["rules_differ"] == 1


@pytest.mark.parametrize("gain, allowed", [(0.049, False), (0.05, True), (0.2, True)])
def test_complementarity_threshold(gain, allowed):
    rows = [{"instance": "a", EXACT: 1.0, LOCAL: 0.0, "proved": True, "rules_differ": False},
            {"instance": "b", EXACT: -2 * gain, LOCAL: 0.0, "proved": False, "rules_differ": False}]
    assert lr.complementarity(rows)["selector_allowed"] is allowed


def test_instance_without_cover_is_listed_and_left_out():
    rows = [{"instance": "a", EXACT: 1.0, LOCAL: 0.0, "proved": True, "rules_differ": False},
            {"instance": "b", EXACT: None, LOCAL: -0.5, "proved": False, "rules_differ": False}]
    step1 = lr.complementarity(rows)
    assert step1["no_cover"] == ["b"] and step1["instances"] == 1 and step1["mean"][EXACT] == 1.0


def test_labels_floor_and_censoring():
    q4, _ = world()
    q4[("a", EXACT)] = (run("e1", EXACT, "optimal", 0.001, 10), sol((0.0005, 10)))
    y, t, censored = lr.labels(q4, list("abc"))
    assert y.tolist() == [1, 0, 0]
    assert t.tolist() == pytest.approx([-2.0, 1.0, 1.0])
    assert censored.tolist() == [False, True, True]


def test_rule_balanced_accuracy_and_confusion():
    X = np.zeros((4, len(lr.FEATURES)))
    g, c = lr.FEATURES.index("greedy_size"), lr.FEATURES.index("counting_bound")
    X[:, g] = [5, 6, 7, 7]
    X[:, c] = [5, 5, 7, 6]
    pred = lr.rule_predict(X)
    assert pred.tolist() == [1, 0, 1, 0]
    y = np.array([1, 1, 0, 0])
    assert lr.balanced_accuracy(y, pred) == 0.5
    assert lr.confusion(y, pred) == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert lr.balanced_accuracy(np.array([1, 1]), np.array([1, 0])) == 0.5


def separable(n_blocks=10, per_block=6):
    """One informative feature (m), blocks of 6 instances, a hard block every other one."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(n_blocks * per_block, len(lr.FEATURES)))
    groups = np.repeat([f"b{k}" for k in range(n_blocks)], per_block)
    y = np.repeat([k % 2 for k in range(n_blocks)], per_block)
    X[:, lr.FEATURES.index("m")] = np.where(y == 1, 50, 300) + rng.normal(scale=5, size=len(y))
    folds = np.repeat([k % 5 + 1 for k in range(n_blocks)], per_block)
    t = np.where(y == 1, -1.0, 1.0)
    return X, y, t, y == 0, folds, groups


def test_tuned_depth_takes_the_smallest_on_a_tie():
    X, y, _, _, _, groups = separable()
    assert lr.tuned_depth(X, y, groups, regression=False) == 1


def test_cross_validation_respects_the_folds_and_learns_a_clear_rule():
    X, y, t, censored, folds, groups = separable()
    cv = lr.cross_validate(X, y, t, censored, folds, groups)
    assert [r["fold"] for r in cv["per_fold"]] == [1, 2, 3, 4, 5]
    assert all(r["ba_constant"] == 0.5 for r in cv["per_fold"])
    assert all(r["ba_tree"] == 1.0 and r["ba_forest"] == 1.0 for r in cv["per_fold"])
    assert lr.rmse(t, cv["time_pred"]["tree"]) < 0.1 < lr.rmse(t, cv["time_pred"]["constant"])
    assert set(cv["choice"].values()) <= {"tree", "forest"}


def test_test_fold_is_never_used_for_training(monkeypatch):
    X, y, t, censored, folds, groups = separable()
    seen = []
    original = lr.fit_predict

    def spy(kind, X_train, y_train, g, X_test, regression):
        seen.append((len(X_train), len(X_test)))
        return original(kind, X_train, y_train, g, X_test, regression)

    monkeypatch.setattr(lr, "fit_predict", spy)
    monkeypatch.setattr(lr, "inner_choice", lambda X, y, g: "tree")
    lr.cross_validate(X, y, t, censored, folds, groups)
    assert all(train + test == len(y) for train, test in seen)


def test_selector_pays_the_feature_time_and_takes_the_probe():
    q4, refs = world()
    q4[("a", EXACT)] = (run("e1", EXACT, "optimal", 9.95, 10), sol((0.1, 12), (9.95, 10)))
    features = {"a": {"feature_time": 0.1, "probe_status": "ok"},
                "b": {"feature_time": 0.1, "probe_status": "ok"},
                "c": {"feature_time": 0.0, "probe_status": "presolved"}}
    scores, lp_not_exact = lr.selector_scores(q4, list("abc"), np.array([1, 0, 0]), features, refs)
    assert scores[0] == pytest.approx(-0.2)   # proof at 9.95 s is after 10 - 0.1, cover 12 at 0.1 s
    assert scores[1] == 0.0                  # predicted hard: RWLS, cover 10 at 4 s
    assert scores[2] == 1.0                  # solved by the probe
    assert lp_not_exact == []


def test_selector_counts_a_long_lp_relaxation():
    q4, refs = world()
    q4[("a", EXACT)] = (run("e1", EXACT, "optimal", 2.0, 10, lp_time=3.0), sol((1.0, 10)))
    features = {n: {"feature_time": 0.0, "probe_status": "ok"} for n in "abc"}
    _, lp_not_exact = lr.selector_scores(q4, list("abc"), np.array([1, 1, 1]), features, refs)
    assert lp_not_exact == ["a"]


def test_selector_against_the_sbs_of_the_training_folds():
    rows, sel = [], []
    for k in range(20):
        hard = k % 2 == 1
        rows.append({"instance": f"i{k}", EXACT: -0.3 if hard else 1.0, LOCAL: 0.0, "proved": not hard})
        sel.append(0.0 if hard else 1.0)
    folds = np.array([k % 5 + 1 for k in range(20)])
    out = lr.evaluate_selector(rows, sel, folds, usable=True)
    assert out["mean_sbs"] == pytest.approx(0.35) and out["mean_vbs"] == pytest.approx(0.5)
    assert out["share_closed"] == pytest.approx(1.0)
    assert out["wins"] == 10 and out["ties"] == 10 and out["p_value"] < 0.05
    assert out["confirmed"]
    assert not lr.evaluate_selector(rows, sel, folds, usable=False)["confirmed"]


def copy_runs(tmp_path, rows):
    """A q4.csv and its solutions with the given rows of the committed campaign."""
    lines = (lr.RAW / "q4.csv").read_text().splitlines(keepends=True)
    solutions = {json.loads(l)["run_id"]: l for l in (lr.RAW / "q4-solutions.jsonl").read_text().splitlines(keepends=True)}
    (tmp_path / "q4.csv").write_text(lines[0] + "".join(lines[k] for k in rows))
    (tmp_path / "q4-solutions.jsonl").write_text("".join(solutions[lines[k].split(",")[0]] for k in rows))
    return lines[rows[0]].split(",")[3]


@pytest.mark.skipif(not (lr.RAW / "q4.csv").exists(), reason="no runs of Q4 yet")
def test_read_q4_refuses_a_missing_run(tmp_path):
    name = copy_runs(tmp_path, [1])
    with pytest.raises(ContractError, match="missing"):
        lr.read_q4(tmp_path, [name])


@pytest.mark.skipif(not (lr.RAW / "q4.csv").exists(), reason="no runs of Q4 yet")
def test_read_q4_refuses_a_second_run(tmp_path):
    copy_runs(tmp_path, [1])
    line = (tmp_path / "q4.csv").read_text().splitlines()[1]
    rid = line.split(",")[0]
    with (tmp_path / "q4.csv").open("a") as f:
        f.write(line.replace(rid, rid + "9", 1) + "\n")
    sol = (tmp_path / "q4-solutions.jsonl").read_text().splitlines()[0]
    with (tmp_path / "q4-solutions.jsonl").open("a") as f:
        f.write(sol.replace(rid, rid + "9", 1) + "\n")
    with pytest.raises(ContractError, match="two runs"):
        lr.read_q4(tmp_path, [line.split(",")[3]])


def test_balanced_accuracy_is_not_the_accuracy():
    y = np.array([1, 1, 1, 0])
    assert lr.balanced_accuracy(y, np.array([1, 1, 1, 1])) == 0.5


def test_sbs_is_chosen_on_the_training_folds_only():
    rows, folds = [], []
    for fold in range(1, 6):
        for k in range(2):
            good = fold == 1
            rows.append({"instance": f"i{fold}{k}", EXACT: 1.0 if good else -0.3, LOCAL: 0.0, "proved": good})
            folds.append(fold)
    out = lr.evaluate_selector(rows, [0.0] * 10, np.array(folds), usable=True)
    # test fold 1: the other folds favour RWLS (score 0); test folds 2 to 5: their training part holds
    # fold 1 and favours B&B v2 (score -0.3). With all the instances, the SBS would be RWLS everywhere.
    assert out["mean_sbs"] == pytest.approx(-0.24)
