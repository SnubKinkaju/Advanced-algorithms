"""Q4: learning the difficulty of an instance (protocol, Section "Q4").

Input (data contract, read and checked by setcover.results)
- <batch>/q4.csv, q4-solutions.jsonl: branch and bound v2 and RWLS with 10 s on every instance of Q4;
- <batch>/features.csv: the features of every instance of Q4, computed on the campaign machine;
- <folds>: data/instances/folds.csv, five folds grouped by block, fixed before any model;
- <references>: reference values; data/instances/manifest.csv: the group and block of each instance.

The generated instances of Q4 (groups q1a, q1b and q4-extra) are the training and test data; the
benchmarks are the exploratory test on unseen instance types.

Step 1, before any model: scores of the two methods and the complementarity rule.
- Score of a strategy on an instance: 1 if the optimum is proved within the budget, -g otherwise,
  read as the contract says (selector_outcome): a proof counts if time <= budget, the cover is the last
  point of the trajectory at a time <= budget. The single methods and the virtual best (VBS) have the
  whole 10 s, since they compute no feature; only the selector pays the time of the features.
- SBS: the method with the best mean score. If mean(VBS) - mean(SBS) < 0.05 on all the generated
  instances, the methods do not complement each other: no selector is built and H3 is not testable.

Step 2, in every case: prediction of the difficulty.
- Label: 1 if branch and bound v2 proves the optimum within 10 s. Regression: log10 of its time,
  floored at 0.01 s; a run without a proof is kept at 10 s and marked censored.
- Features: those of the protocol (sizes, frequencies, counting bound, greedy, probe nodes).
- Models: constant predictor, the simple rule (easy when the greedy size equals the counting bound),
  a decision tree whose depth is chosen by an inner cross-validation grouped by block, and a random
  forest of 500 trees. Tree and forest weight the classes by their inverse frequency, since the
  models are judged by balanced accuracy, which weights both classes equally.
- Five folds of folds.csv. Metrics: balanced accuracy per fold, confusion matrices, RMSE of log10 time.
  A model is usable only if its balanced accuracy is above 0.5 on each of the five folds.
- The inner cross-validation also chooses, on each training part, the model the selector would use
  among the rule, the tree and the forest.
- Benchmarks: the models trained on all the generated instances predict the benchmarks (exploratory).

Step 3, only if step 1 allows it: the selector, simulated from the runs of 10 s with the budget
10 - t_f; an instance whose probe already proves the optimum counts as proved. Compared with the SBS
chosen on the training folds by a one-sided Wilcoxon test on the scores per instance (Pratt's rule as
a check), with the share of the gap between SBS and VBS that it closes, on the test folds and on the
benchmarks. The reading at 10 - t_f is exact for branch and bound v2 only if its LP relaxation ended
before 0.2 (10 - t_f): the instances where it did not are counted.

Output in results/figures/learning/ for the main batch, in <batch>/figures/learning/ otherwise:
summary.txt, statistics.json, q4-scores.csv, q4-prediction.csv, q4-tables.tex and the figures
q4-complementarity.pdf, q4-folds.pdf, q4-runtime.pdf, q4-importance.pdf.

Usage: python analysis/learning.py [--batch DIR] [--references FILE] [--folds FILE]
"""

import argparse
import csv
import json
import math
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # so that "python analysis/learning.py" finds the analysis folder
    sys.path.insert(0, str(ROOT))

from setcover import stats  # noqa: E402
from setcover.results import (ContractError, Q4_GROUPS, check_solutions, is_success, lp_check,  # noqa: E402
                              read_features, read_folds, read_manifest, read_references, read_runs,
                              read_solutions, selector_outcome, selector_score, z_ref)

RAW = ROOT / "results/raw"
MANIFEST = ROOT / "data/instances/manifest.csv"
FOLDS = ROOT / "data/instances/folds.csv"
QUESTION = "learning"
BUDGET = 10.0
EXACT, LOCAL = "branch_and_bound_v2", "rwls"
COMPLEMENTARITY = 0.05
ALPHA = 0.05
TIME_FLOOR = 0.01
FEATURES = ("n", "m", "m_over_n", "density", "size_min", "size_mean", "size_max", "size_std",
            "freq_min", "freq_mean", "freq_max", "freq_std", "unique_elements", "counting_bound",
            "greedy_size", "greedy_ratio", "probe_nodes")
DEPTHS = tuple(range(1, 11))
TREES = 500
SEED = 0
INNER_FOLDS = 4
CLASSIFIERS = ("constant", "rule", "tree", "forest")
REGRESSORS = ("constant", "tree", "forest")
CANDIDATES = ("rule", "tree", "forest")


# Reading

def read_q4(batch: Path, names: list[str]) -> dict[tuple, tuple]:
    """{(instance, method): (run, solution)}: exactly one run of each method on each instance."""
    runs = read_runs([batch / "q4.csv"])
    solutions = read_solutions([batch / "q4-solutions.jsonl"])
    check_solutions(runs, solutions)
    found = {}
    for run in runs:
        if run["experiment"] != "Q4":
            raise ContractError(f"{run['run_id']}: not a run of Q4")
        key = (run["instance"], run["method"])
        if key in found:
            raise ContractError(f"two runs of {key[1]} on {key[0]} in Q4")
        found[key] = (run, solutions.get(run["run_id"]))
    missing = [(n, m) for n in names for m in (EXACT, LOCAL) if (n, m) not in found]
    if missing:
        raise ContractError(f"{len(missing)} run(s) of Q4 missing, e.g. {missing[:3]}")
    return found


# Step 1

def strategy_scores(q4: dict, names: list[str], refs: dict) -> list[dict]:
    """Score of each method on each instance with the whole budget, and the label of step 2."""
    rows = []
    for name in names:
        reference = z_ref(refs, name)
        row = {"instance": name}
        for method in (EXACT, LOCAL):
            run, solution = q4[(name, method)]
            outcome = selector_outcome(run, solution, 0.0, "ok", BUDGET)
            row[method] = selector_score(outcome, reference)
        run = q4[(name, EXACT)][0]
        row["proved"] = selector_outcome(run, q4[(name, EXACT)][1], 0.0, "ok", BUDGET).proved
        row["rules_differ"] = row["proved"] != is_success(run)
        rows.append(row)
    return rows


def complementarity(rows: list[dict]) -> dict:
    """Mean scores, SBS, VBS and the rule of step 1. Instances where a method has no cover are listed
    and left out (protocol, rule No cover)."""
    kept = [r for r in rows if r[EXACT] is not None and r[LOCAL] is not None]
    no_cover = sorted(r["instance"] for r in rows if r[EXACT] is None or r[LOCAL] is None)
    mean = {m: float(np.mean([r[m] for r in kept])) for m in (EXACT, LOCAL)}
    sbs = EXACT if mean[EXACT] >= mean[LOCAL] else LOCAL
    vbs = float(np.mean([max(r[EXACT], r[LOCAL]) for r in kept]))
    gain = vbs - mean[sbs]
    failures = [r for r in kept if not r["proved"]]
    return {"instances": len(kept), "no_cover": no_cover, "mean": mean, "sbs": sbs, "vbs": vbs,
            "vbs_minus_sbs": gain, "selector_allowed": round(gain, 12) >= COMPLEMENTARITY,
            "proved": sum(r["proved"] for r in kept), "failures": len(failures),
            "failures_at_optimum": sum(r[EXACT] == 0 for r in failures),
            "local_better": sum(r[LOCAL] > r[EXACT] for r in kept),
            "rules_differ": sum(r["rules_differ"] for r in rows)}


# Step 2

def labels(q4: dict, names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Class (proof within the budget), log10 time floored at 0.01 s, and censored (no proof)."""
    y, t, censored = [], [], []
    for name in names:
        run, solution = q4[(name, EXACT)]
        proved = selector_outcome(run, solution, 0.0, "ok", BUDGET).proved
        y.append(int(proved))
        t.append(math.log10(max(min(run["time"], BUDGET) if proved else BUDGET, TIME_FLOOR)))
        censored.append(not proved)
    return np.array(y), np.array(t), np.array(censored)


def feature_matrix(features: dict, names: list[str]) -> np.ndarray:
    missing = [n for n in names if n not in features]
    if missing:
        raise ContractError(f"{len(missing)} instance(s) without features, e.g. {missing[:3]}")
    return np.array([[features[n][f] for f in FEATURES] for n in names], dtype=float)


def rule_predict(X: np.ndarray) -> np.ndarray:
    """Easy when the greedy size equals the counting bound: greedy is then optimal."""
    return (X[:, FEATURES.index("greedy_size")] == X[:, FEATURES.index("counting_bound")]).astype(int)


def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    """Mean of the recall of each class present in y."""
    recalls = [float(np.mean(pred[y == c] == c)) for c in (0, 1) if np.any(y == c)]
    return float(np.mean(recalls))


def confusion(y: np.ndarray, pred: np.ndarray) -> dict:
    return {"tn": int(np.sum((y == 0) & (pred == 0))), "fp": int(np.sum((y == 0) & (pred == 1))),
            "fn": int(np.sum((y == 1) & (pred == 0))), "tp": int(np.sum((y == 1) & (pred == 1)))}


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _inner_splits(groups: np.ndarray):
    from sklearn.model_selection import GroupKFold
    return GroupKFold(n_splits=min(INNER_FOLDS, len(set(groups))))


def tuned_depth(X: np.ndarray, y: np.ndarray, groups: np.ndarray, regression: bool) -> int:
    """Depth of the tree with the best inner cross-validation score, grouped by block; the smallest
    depth on a tie, so that the simplest tree wins."""
    from sklearn.model_selection import cross_val_score
    scoring = "neg_root_mean_squared_error" if regression else "balanced_accuracy"
    with warnings.catch_warnings():
        # Blocks of Q1-B hold only easy instances, so an inner fold can hold a single class. Balanced
        # accuracy is then the recall of that class, as balanced_accuracy() computes it; scikit-learn
        # says so with a warning on every such fold, which hides nothing here.
        warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.metrics")
        scores = [cross_val_score(make_model("tree", regression, depth), X, y, groups=groups,
                                  cv=_inner_splits(groups), scoring=scoring).mean() for depth in DEPTHS]
    return DEPTHS[int(np.argmax(np.round(scores, 12)))]


def make_model(kind: str, regression: bool, depth: int | None = None):
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    if kind == "constant":
        return DummyRegressor(strategy="mean") if regression else DummyClassifier(strategy="most_frequent")
    if kind == "tree":
        if regression:
            return DecisionTreeRegressor(max_depth=depth, random_state=SEED)
        return DecisionTreeClassifier(max_depth=depth, class_weight="balanced", random_state=SEED)
    if kind == "forest":
        if regression:
            return RandomForestRegressor(n_estimators=TREES, random_state=SEED, n_jobs=-1)
        return RandomForestClassifier(n_estimators=TREES, class_weight="balanced", random_state=SEED, n_jobs=-1)
    raise ValueError(kind)


def fit_predict(kind: str, X_train, y_train, groups, X_test, regression: bool):
    """Prediction of one model, the depth of a tree being chosen on the training part only."""
    if kind == "rule":
        return rule_predict(X_test), None
    depth = tuned_depth(X_train, y_train, groups, regression) if kind == "tree" else None
    model = make_model(kind, regression, depth).fit(X_train, y_train)
    return model.predict(X_test), depth


def inner_choice(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> str:
    """Model the selector would use, chosen among the rule, the tree and the forest by an inner
    cross-validation on the training part (balanced accuracy, the first one on a tie)."""
    scores = {}
    for kind in CANDIDATES:
        values = []
        for train, test in _inner_splits(groups).split(X, y, groups):
            pred, _ = fit_predict(kind, X[train], y[train], groups[train], X[test], False)
            values.append(balanced_accuracy(y[test], pred))
        scores[kind] = round(float(np.mean(values)), 12)
    return max(CANDIDATES, key=lambda k: scores[k])


def cross_validate(X, y, t, censored, folds: np.ndarray, groups: np.ndarray) -> dict:
    """Outer loop on the five folds: classification, regression, and the choice of the selector."""
    out = {"per_fold": [], "class_pred": {k: np.zeros(len(y), int) for k in CLASSIFIERS},
           "time_pred": {k: np.zeros(len(y)) for k in REGRESSORS}, "choice": {}}
    for fold in sorted(set(folds)):
        test, train = folds == fold, folds != fold
        row = {"fold": int(fold), "test": int(test.sum()), "hard": int((y[test] == 0).sum())}
        for kind in CLASSIFIERS:
            pred, depth = fit_predict(kind, X[train], y[train], groups[train], X[test], False)
            out["class_pred"][kind][test] = pred
            row[f"ba_{kind}"] = balanced_accuracy(y[test], pred)
            if depth is not None:
                row["depth_tree"] = depth
        for kind in REGRESSORS:
            pred, depth = fit_predict(kind, X[train], t[train], groups[train], X[test], True)
            out["time_pred"][kind][test] = pred
            row[f"rmse_{kind}"] = rmse(t[test], pred)
            if depth is not None:
                row["depth_tree_time"] = depth
        out["choice"][int(fold)] = row["choice"] = inner_choice(X[train], y[train], groups[train])
        out["per_fold"].append(row)
    return out


def importance(X, y, folds: np.ndarray) -> dict[str, float]:
    """Permutation importance of each feature for the forest, on each test fold, then averaged: the loss
    of balanced accuracy when the feature is shuffled. Unlike the impurity importance of the forest, it
    is measured on data the model has not seen."""
    from sklearn.inspection import permutation_importance
    total = np.zeros(len(FEATURES))
    for fold in sorted(set(folds)):
        test, train = folds == fold, folds != fold
        model = make_model("forest", False).fit(X[train], y[train])
        result = permutation_importance(model, X[test], y[test], scoring="balanced_accuracy",
                                        n_repeats=10, random_state=SEED)
        total += result.importances_mean
    return dict(zip(FEATURES, (total / len(set(folds))).tolist()))


def benchmark_test(X, y, groups, Xb, yb) -> dict:
    """Models trained on all the generated instances, applied to the benchmarks (exploratory)."""
    out = {}
    for kind in CLASSIFIERS:
        pred, _ = fit_predict(kind, X, y, groups, Xb, False)
        out[kind] = {"balanced_accuracy": balanced_accuracy(yb, pred) if len(set(yb)) == 2 else None,
                     **confusion(yb, pred), "predicted_easy": pred.tolist()}
    return out


# Step 3

def selector_scores(q4: dict, names: list[str], easy: np.ndarray, features: dict, refs: dict) -> tuple:
    """Score of the selector on each instance with the budget 10 - t_f, and the instances where the
    reading of branch and bound v2 at 10 - t_f is not exact (LP relaxation too long)."""
    scores, lp_not_exact = [], []
    for name, predicted_easy in zip(names, easy):
        f = features[name]
        method = EXACT if predicted_easy else LOCAL
        run, solution = q4[(name, method)]
        outcome = selector_outcome(run, solution, f["feature_time"], f["probe_status"], BUDGET)
        scores.append(selector_score(outcome, z_ref(refs, name)))
        if method == EXACT and f["probe_status"] == "ok" and not lp_check(run, f["feature_time"], BUDGET):
            lp_not_exact.append(name)
    return scores, lp_not_exact


def evaluate_selector(rows: list[dict], sel: list, folds: np.ndarray, usable: bool) -> dict:
    """Selector against the SBS chosen on the training folds, on the test folds."""
    sbs_scores, keep = [], []
    for i, row in enumerate(rows):
        train = [r for r, f in zip(rows, folds) if f != folds[i] and r[EXACT] is not None and r[LOCAL] is not None]
        sbs = EXACT if np.mean([r[EXACT] for r in train]) >= np.mean([r[LOCAL] for r in train]) else LOCAL
        sbs_scores.append(row[sbs])
        keep.append(sel[i] is not None and row[sbs] is not None and row[EXACT] is not None and row[LOCAL] is not None)
    keep = np.array(keep)
    s_sel = np.array([s for s, k in zip(sel, keep) if k], float)
    s_sbs = np.array([s for s, k in zip(sbs_scores, keep) if k], float)
    s_vbs = np.array([max(r[EXACT], r[LOCAL]) for r, k in zip(rows, keep) if k], float)
    test = stats.wilcoxon(s_sel, s_sbs, alternative="greater", lower_is_better=False)
    span = s_vbs.mean() - s_sbs.mean()
    closed = float((s_sel.mean() - s_sbs.mean()) / span) if span > 0 else None
    confirmed = bool(usable and s_sel.mean() > s_sbs.mean() and test.p_value < ALPHA)
    return {"instances": int(keep.sum()), "no_cover": [rows[i]["instance"] for i in np.flatnonzero(~keep)],
            "mean_selector": float(s_sel.mean()), "mean_sbs": float(s_sbs.mean()), "mean_vbs": float(s_vbs.mean()),
            "share_closed": closed, "p_value": test.p_value, "p_value_pratt": test.p_value_pratt,
            "rules_disagree": (test.p_value < ALPHA) != (test.p_value_pratt < ALPHA),
            "wins": test.wtl.wins, "ties": test.wtl.ties, "losses": test.wtl.losses, "confirmed": confirmed}


# Output

def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _save(fig, output: Path, name: str) -> None:
    import matplotlib.pyplot as plt
    fig.savefig(output / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def outcome_counts(rows: list[dict], groups: dict) -> dict:
    """Per group: proofs of branch and bound v2, failures where it already holds the optimum, failures
    where RWLS has a smaller cover, other failures."""
    counts = {}
    for r in rows:
        kind = "proved" if r["proved"] else "held" if r[EXACT] == 0 else \
            "rwls" if r[LOCAL] is not None and r[LOCAL] > r[EXACT] else "other"
        counts.setdefault(groups[r["instance"]], Counter())[kind] += 1
    return {g: counts[g] for g in Q4_GROUPS if g in counts}


GROUP_LABELS = {"q1a": "Q1-A", "q1b": "Q1-B", "q4-extra": "Q4 zone"}
OUTCOMES = (("proved", "B&B v2 proves the optimum", None),
            ("held", "B&B v2 holds the optimum, no proof", "////"),
            ("rwls", "RWLS has a smaller cover", None),
            ("other", "other failures", "...."))


def plot_complementarity(rows: list[dict], groups: dict, output: Path) -> None:
    """Where a selector could gain: only on the instances where RWLS has a smaller cover."""
    import matplotlib.pyplot as plt
    from analysis import plotting
    counts = outcome_counts(rows, groups)
    colors = {"proved": plotting.METHODS[EXACT][0], "held": "#f4a582",
              "rwls": plotting.METHODS[LOCAL][0], "other": "#94a4a2"}
    fig, ax = plt.subplots(figsize=plotting.FULL)
    ax.set_axisbelow(True)
    left = np.zeros(len(counts))
    for key, label, hatch in OUTCOMES:
        values = np.array([counts[g][key] for g in counts])
        if not values.any():
            continue
        ax.barh([GROUP_LABELS[g] for g in counts], values, left=left, color=colors[key], hatch=hatch,
                edgecolor="white", linewidth=0.4, label=label)
        left += values
    ax.set_xlabel("Generated instances of Q4")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncols=2)
    _save(fig, output, "q4-complementarity")


MODEL_LABELS = {"constant": "Constant predictor", "rule": "Simple rule", "tree": "Decision tree",
                "forest": "Random forest"}


def plot_fold_accuracy(cv: dict, output: Path) -> None:
    """Balanced accuracy of each model on each of the five test folds, against 0.5, the value of the
    constant predictor: a model is usable only if all its points lie to the right of the line."""
    import matplotlib.pyplot as plt
    from analysis import plotting
    fig, ax = plt.subplots(figsize=plotting.HALF)
    for row, kind in enumerate(CLASSIFIERS):
        values = np.array([r[f"ba_{kind}"] for r in cv["per_fold"]])
        offsets = np.linspace(-0.27, 0.27, len(values))
        ax.vlines(np.median(values), row - 0.39, row + 0.39, color="black", linewidth=1.1, zorder=2)
        ax.plot(values, row + offsets, "o", color="#3f90da", markersize=3.5, markerfacecolor="white",
                markeredgewidth=0.9, zorder=3)
    ax.axvline(0.5, color="#6b6b6b", linewidth=0.8, linestyle="--", zorder=1)
    ax.text(0.56, 0, "Chance level (0.5)", va="center", fontsize=9, color="0.35")
    ax.set_yticks(range(len(CLASSIFIERS)), [MODEL_LABELS[k] for k in CLASSIFIERS])
    ax.set_ylim(len(CLASSIFIERS) - 0.5, -0.5)
    ax.set_xlim(0.4, 1.02)
    ax.set_xlabel("Balanced accuracy per test fold")
    ax.grid(axis="y", visible=False)
    _save(fig, output, "q4-folds")


def plot_runtime(t: np.ndarray, censored: np.ndarray, pred: np.ndarray, output: Path) -> None:
    """Running time of branch and bound v2 predicted by the forest on the test folds, against the observed one.
    Both axes have the same scale, so that the distance to the diagonal reads as the same ratio everywhere."""
    import matplotlib.pyplot as plt
    from analysis import plotting
    fig, ax = plt.subplots(figsize=(plotting.HALF[0], plotting.HALF[0]))
    ax.scatter(t[~censored], pred[~censored], s=5, color="#3f90da", alpha=0.6, linewidths=0,
               label=f"{(~censored).sum()} runs with proof")
    ax.scatter(t[censored], pred[censored], s=7, marker="x", color="#bd1f01", linewidths=0.6,
               alpha=0.5, label=f"{censored.sum()} runs without proof, time set to 10 s")
    lims = [math.log10(TIME_FLOOR) - 0.1, 1.15]
    ax.plot(lims, lims, color="black", linewidth=0.6)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal")
    ticks = [-2, -1, 0, 1]
    labels = ["0.01", "0.1", "1", "10"]
    ax.set_xticks(ticks, labels)
    ax.set_yticks(ticks, labels)
    ax.set_xlabel("Observed time (s)")
    ax.set_ylabel("Predicted time (s)")
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncols=1, handletextpad=0.2)
    _save(fig, output, "q4-runtime")


TOP_FEATURES = 8
FEATURE_LABELS = {"n": "$n$", "m": "$m$", "m_over_n": "$m/n$", "freq_max": "max frequency",
                  "freq_min": "min frequency", "freq_mean": "mean frequency", "freq_std": "sd of frequency",
                  "size_max": "max subset size", "size_min": "min subset size", "size_mean": "mean subset size",
                  "size_std": "sd of subset size", "unique_elements": "elements in one subset"}


def plot_importance(values: dict, output: Path) -> None:
    """The features whose permutation lowers the balanced accuracy of the forest most; the others
    change it by less than the smallest bar shown."""
    import matplotlib.pyplot as plt
    from analysis import plotting
    order = sorted(values, key=values.get, reverse=True)[:TOP_FEATURES][::-1]
    fig, ax = plt.subplots(figsize=plotting.HALF)
    ax.set_axisbelow(True)
    ax.barh([FEATURE_LABELS.get(k, k.replace("_", " ")) for k in order], [values[k] for k in order],
            color="#717581", height=0.6)
    ax.set_xlabel("Loss of balanced accuracy")
    ax.grid(axis="y", visible=False)
    _save(fig, output, "q4-importance")


def write_table(path: Path, cv: dict, step1: dict, counts: dict, y: np.ndarray) -> None:
    """Three tables for the report: outcomes per group, balanced accuracy per fold, pooled confusion."""
    lines = ["% Generated by analysis/learning.py", "",
             f"% Outcomes of branch and bound v2 and RWLS with 10 s; VBS - SBS = {step1['vbs_minus_sbs']:.4f}",
             "\\begin{tabular}{|l|r|r|r|r|r|}", "\\hline",
             "Group & Instances & B\\&B v2 proves & Holds the optimum & RWLS smaller & Other \\\\", "\\hline"]
    for g, c in counts.items():
        lines.append(f"{GROUP_LABELS[g]} & {sum(c.values())} & {c['proved']} & {c['held']} & {c['rwls']} & {c['other']} \\\\")
    lines += ["\\hline", "\\end{tabular}", "", "% Balanced accuracy on each test fold",
              "\\begin{tabular}{|l|c|c|c|c|c|c|}", "\\hline",
              "Model & Fold 1 & Fold 2 & Fold 3 & Fold 4 & Fold 5 & Usable \\\\", "\\hline"]
    for kind in CLASSIFIERS:
        values = [r[f"ba_{kind}"] for r in cv["per_fold"]]
        cells = " & ".join(f"{v:.2f}" for v in values)
        lines.append(f"{MODEL_LABELS[kind]} & {cells} & {'yes' if min(values) > 0.5 else 'no'} \\\\")
    lines += ["\\hline", "\\end{tabular}", "", "% Confusion matrices pooled over the test folds",
              "\\begin{tabular}{|l|r|r|r|r|}", "\\hline",
              "Model & Hard, predicted hard & Hard, predicted easy & Easy, predicted hard & Easy, predicted easy \\\\",
              "\\hline"]
    for kind in CLASSIFIERS:
        c = confusion(y, cv["class_pred"][kind])
        lines.append(f"{MODEL_LABELS[kind]} & {c['tn']} & {c['fp']} & {c['fn']} & {c['tp']} \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def summary_lines(step1: dict, cv: dict, y, t, censored, presolved, bench: dict, imp: dict,
                  selector: dict | None, yb) -> list[str]:
    m = step1["mean"]
    lines = [
        f"Step 1, {step1['instances']} generated instances: mean score {EXACT} {m[EXACT]:.4f}, {LOCAL} {m[LOCAL]:.4f}, "
        f"VBS {step1['vbs']:.4f}; SBS = {step1['sbs']}; VBS - SBS = {step1['vbs_minus_sbs']:.4f} "
        f"(threshold {COMPLEMENTARITY}).",
        f"  {EXACT} proves the optimum within {BUDGET:g} s on {step1['proved']}; of its {step1['failures']} failures, "
        f"{step1['failures_at_optimum']} already hold an optimal cover; {LOCAL} has a better score on {step1['local_better']}.",
        f"  Instances without a cover: {len(step1['no_cover'])}. Proof within the budget and success with the overrun "
        f"rule differ on {step1['rules_differ']} instance(s).",
        ("  The methods complement each other: the selector is built (step 3)." if step1["selector_allowed"] else
         "  The methods do not complement each other: no selector is built and H3 is not testable with this pair "
         "of methods (protocol, Q4, Decision)."),
        f"Step 2, labels: {int(y.sum())} easy, {int((y == 0).sum())} hard; {int(censored.sum())} censored times; "
        f"{int(presolved.sum())} instances already solved by the probe of 0.1 s.",
    ]
    for kind in CLASSIFIERS:
        values = [r[f"ba_{kind}"] for r in cv["per_fold"]]
        pooled = balanced_accuracy(y, cv["class_pred"][kind])
        hard = presolved == 0
        lines.append(f"  {kind:8} balanced accuracy per fold " + " ".join(f"{v:.3f}" for v in values)
                     + f"; pooled {pooled:.3f}; on the instances not solved by the probe "
                       f"{balanced_accuracy(y[hard], cv['class_pred'][kind][hard]):.3f}; "
                       f"usable (> 0.5 on each fold): {'yes' if min(values) > 0.5 else 'no'}")
    lines.append("  tree depths chosen per fold: " + " ".join(str(r["depth_tree"]) for r in cv["per_fold"]))
    for kind in REGRESSORS:
        pred = cv["time_pred"][kind]
        lines.append(f"  RMSE of log10 time, {kind:8} {rmse(t, pred):.3f} (all), "
                     f"{rmse(t[~censored], pred[~censored]):.3f} (uncensored)")
    lines.append("  model the selector would use, per fold: " + " ".join(cv["choice"][f] for f in sorted(cv["choice"])))
    top = sorted(imp, key=imp.get, reverse=True)[:5]
    lines.append("  permutation importance (forest): " + ", ".join(f"{k} {imp[k]:.3f}" for k in top))
    lines.append(f"Benchmarks (exploratory): {int(sum(yb))} easy, {int(len(yb) - sum(yb))} hard of {len(yb)}.")
    for kind in CLASSIFIERS:
        b = bench[kind]
        ba = "n/a" if b["balanced_accuracy"] is None else f"{b['balanced_accuracy']:.3f}"
        lines.append(f"  {kind:8} BA {ba}; confusion tn {b['tn']} fp {b['fp']} fn {b['fn']} tp {b['tp']}")
    if selector is None:
        lines.append("Step 3: not run (step 1).")
    else:
        s = selector["test_folds"]
        lines.append(f"Step 3, test folds: selector {s['mean_selector']:.4f}, SBS {s['mean_sbs']:.4f}, VBS {s['mean_vbs']:.4f}; "
                     f"share of the gap closed {s['share_closed']}; one-sided Wilcoxon p = {s['p_value']:.4g} "
                     f"(Pratt {s['p_value_pratt']:.4g}); wins {s['wins']}, ties {s['ties']}, losses {s['losses']}; "
                     f"H3 confirmed: {s['confirmed']}. LP relaxation too long for an exact reading: "
                     f"{len(selector['lp_not_exact'])} instance(s).")
    return lines


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Q4: learning the difficulty of an instance.")
    parser.add_argument("--batch", type=Path, default=RAW)
    parser.add_argument("--references", type=Path, default=ROOT / "data/reference.csv")
    parser.add_argument("--folds", type=Path, default=FOLDS)
    args = parser.parse_args(argv)
    from analysis import plotting

    output = ROOT / "results/figures" / QUESTION if args.batch.resolve() == RAW.resolve() \
        else args.batch / "figures" / QUESTION
    output.mkdir(parents=True, exist_ok=True)
    plotting.use_style()
    try:
        manifest = read_manifest(MANIFEST)
        refs = read_references(args.references)
        folds_of = read_folds(args.folds, manifest)
        features = read_features(args.batch / "features.csv")
        names = [n for n, e in manifest.items() if e["group"] in Q4_GROUPS]
        benchmarks = [n for n, e in manifest.items() if e["group"] == "benchmark"]
        q4 = read_q4(args.batch, names + benchmarks)

        rows = strategy_scores(q4, names, refs)
        step1 = complementarity(rows)

        X, Xb = feature_matrix(features, names), feature_matrix(features, benchmarks)
        y, t, censored = labels(q4, names)
        yb, _, _ = labels(q4, benchmarks)
        folds = np.array([folds_of[n] for n in names])
        groups = np.array([manifest[n]["block"] for n in names])
        presolved = np.array([features[n]["probe_status"] == "presolved" for n in names], int)
        cv = cross_validate(X, y, t, censored, folds, groups)
        imp = importance(X, y, folds)
        bench = benchmark_test(X, y, groups, Xb, yb)

        selector = None
        if step1["selector_allowed"]:
            usable = {k: min(r[f"ba_{k}"] for r in cv["per_fold"]) > 0.5 for k in CANDIDATES}
            easy = np.zeros(len(names), int)
            for fold in sorted(set(folds)):
                test, train = folds == fold, folds != fold
                pred, _ = fit_predict(cv["choice"][int(fold)], X[train], y[train], groups[train], X[test], False)
                easy[test] = pred
            sel, lp_not_exact = selector_scores(q4, names, easy, features, refs)
            chosen = set(cv["choice"].values())
            selector = {"test_folds": evaluate_selector(rows, sel, folds, all(usable[k] for k in chosen)),
                        "lp_not_exact": lp_not_exact}

        write_rows(output / "q4-scores.csv",
                   [{"instance": r["instance"], "group": manifest[r["instance"]]["group"],
                     "block": manifest[r["instance"]]["block"], "fold": folds_of[r["instance"]], "score_bnb_v2": r[EXACT], "score_rwls": r[LOCAL],
                     "proved": int(r["proved"])} for r in rows])
        write_rows(output / "q4-prediction.csv",
                   [{"instance": n, "fold": int(folds[i]), "easy": int(y[i]), "log10_time": round(float(t[i]), 6),
                     "censored": int(censored[i]), "presolved": int(presolved[i]),
                     **{f"pred_{k}": int(cv["class_pred"][k][i]) for k in CLASSIFIERS},
                     **{f"time_{k}": round(float(cv["time_pred"][k][i]), 6) for k in REGRESSORS}}
                    for i, n in enumerate(names)])
        group_of = {n: manifest[n]["group"] for n in names}
        write_table(output / "q4-tables.tex", cv, step1, outcome_counts(rows, group_of), y)
        plot_complementarity(rows, group_of, output)
        plot_fold_accuracy(cv, output)
        plot_runtime(t, censored, cv["time_pred"]["forest"], output)
        plot_importance(imp, output)
        statistics = {"step1": step1, "folds": cv["per_fold"], "importance": imp, "benchmarks": bench,
                      "selector": selector}
        (output / "statistics.json").write_text(json.dumps(statistics, indent=2) + "\n", encoding="utf-8")
        lines = summary_lines(step1, cv, y, t, censored, presolved, bench, imp, selector, yb)
        (output / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Q4 analysis: {exc}\n")
    print(output)


if __name__ == "__main__":
    main()
