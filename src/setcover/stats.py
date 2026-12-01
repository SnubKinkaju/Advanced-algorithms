"""Statistical tools shared by the analysis scripts (Section "Statistical plan"
of the M3 protocol).

The statistical unit is the instance: the runs of a randomized method on one
instance are averaged first, and the tests below receive one value per
instance and per method. Every function takes the values as they are
(cover sizes, gaps, times...) with lower_is_better=True by default.

Functions
---------
- average_ranks: mean rank of each method, ties receive the mean of their ranks.
- friedman: Friedman test with the Iman-Davenport correction [Demsar 2006].
- holm: Holm's step-down adjustment of a family of p-values.
- wilcoxon: Wilcoxon signed-rank test for two paired methods.
- wilcoxon_vs_control: every method against a control method chosen in
  advance, one Wilcoxon test per method, adjusted with Holm. The mean-ranks
  post-hoc test is not used: its outcome depends on the other methods in the
  comparison [Benavoli et al. 2016].
- mann_whitney_exact: exact Mann-Whitney test for two independent groups,
  also exact when there are ties.
- win_tie_loss: counts of wins, ties and losses between two paired methods.
- wilson_interval: Wilson score interval of a success rate.
- bootstrap_ci: bootstrap confidence interval of any statistic.
- bootstrap_by_size: bootstrap for scaling models, instances resampled within
  each size and the model refitted on each sample [Hoos 2009].

SciPy is used for every test it provides (friedmanchisquare, wilcoxon,
mannwhitneyu, binomtest, bootstrap). Only the Iman-Davenport correction, the
Holm adjustment and the bootstrap within sizes are written here, because SciPy
does not provide them.

References
----------
J. Demsar. Statistical comparisons of classifiers over multiple data sets.
JMLR 7:1-30, 2006.
S. Garcia, F. Herrera. An extension on "Statistical comparisons of classifiers
over multiple data sets" for all pairwise comparisons. JMLR 9:2677-2694, 2008.
S. Holm. A simple sequentially rejective multiple test procedure.
Scandinavian Journal of Statistics 6(2):65-70, 1979.
A. Benavoli, G. Corani, F. Mangili. Should we really use post-hoc tests based
on mean-ranks? JMLR 17(5):1-10, 2016.
H. H. Hoos. A bootstrap approach to analysing the scaling of empirical run-time
data with problem size. Technical report TR-2009-16, UBC, 2009.
"""

import inspect
import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy import stats

ALTERNATIVES = ("two-sided", "less", "greater")


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def _as_matrix(scores) -> np.ndarray:
    """N x k matrix of floats: one row per instance, one column per method."""
    matrix = np.asarray(scores, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("scores must be a 2D array: one row per instance, one column per method")
    if np.isnan(matrix).any():
        raise ValueError("scores contain NaN: remove the instances with a missing value first")
    return matrix


def _check_alternative(alternative: str) -> None:
    if alternative not in ALTERNATIVES:
        raise ValueError(f"alternative must be one of {ALTERNATIVES}, not {alternative!r}")


def _paired(a, b) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("a and b must be 1D arrays of the same length (one value per instance)")
    if np.isnan(x).any() or np.isnan(y).any():
        raise ValueError("a or b contains NaN: remove the instances with a missing value first")
    return x, y


# ----------------------------------------------------------------------------
# Several methods: Friedman, Iman-Davenport, Holm
# ----------------------------------------------------------------------------

def average_ranks(scores, lower_is_better: bool = True) -> np.ndarray:
    """Mean rank of each method over the instances (rank 1 is the best).

    On each instance the methods are ranked; tied methods receive the mean of
    the ranks they share (rule "Ties in the Friedman test" of the protocol).
    """
    matrix = _as_matrix(scores)
    values = matrix if lower_is_better else -matrix
    ranks = stats.rankdata(values, axis=1, method="average")
    return ranks.mean(axis=0)


@dataclass
class FriedmanResult:
    n_instances: int
    n_methods: int
    average_ranks: np.ndarray
    chi2: float        # Friedman statistic chi2_F, corrected for ties by SciPy
    p_chi2: float      # p-value of chi2_F (chi-square with k - 1 degrees of freedom)
    f_stat: float      # Iman-Davenport statistic F_F
    df1: int           # k - 1
    df2: int           # (k - 1)(N - 1)
    p_value: float     # p-value of F_F: the one used for the decision


def iman_davenport(chi2: float, n_instances: int, n_methods: int) -> tuple[float, int, int, float]:
    """Iman-Davenport correction of the Friedman statistic [Demsar 2006, eq. 2].

        F_F = (N - 1) chi2_F / (N (k - 1) - chi2_F)

    follows an F distribution with k - 1 and (k - 1)(N - 1) degrees of freedom.
    It is less conservative than chi2_F. Returns (F_F, df1, df2, p-value).
    """
    n, k = n_instances, n_methods
    df1, df2 = k - 1, (k - 1) * (n - 1)
    denominator = n * (k - 1) - chi2
    if denominator <= 0:
        # chi2_F = N (k - 1): every instance ranks the methods in the same order.
        return math.inf, df1, df2, 0.0
    f_stat = (n - 1) * chi2 / denominator
    return f_stat, df1, df2, float(stats.f.sf(f_stat, df1, df2))


def friedman(scores, lower_is_better: bool = True) -> FriedmanResult:
    """Friedman test with the Iman-Davenport correction.

    scores: N x k array, one row per instance, one column per method.
    H0: all methods are equivalent (same expected rank).
    The decision uses p_value (Iman-Davenport); p_chi2 is given for reference.

    SciPy's friedmanchisquare corrects chi2_F for ties. Without ties it is
    exactly the formula of Demsar (2006):
        chi2_F = 12 N / (k (k + 1)) * (sum_j R_j^2 - k (k + 1)^2 / 4).
    """
    matrix = _as_matrix(scores)
    n, k = matrix.shape
    if k < 3:
        raise ValueError("the Friedman test needs at least 3 methods; use wilcoxon for 2")
    if n < 2:
        raise ValueError("the Friedman test needs at least 2 instances")
    ranks = average_ranks(matrix, lower_is_better)

    values = matrix if lower_is_better else -matrix
    if np.all(values == values[:, :1]):
        # Every instance is a complete tie: no difference at all, SciPy would divide by 0.
        chi2, p_chi2 = 0.0, 1.0
    else:
        res = stats.friedmanchisquare(*values.T)
        chi2, p_chi2 = float(res.statistic), float(res.pvalue)

    f_stat, df1, df2, p_value = iman_davenport(chi2, n, k)
    return FriedmanResult(n, k, ranks, chi2, p_chi2, f_stat, df1, df2, p_value)


def holm(p_values: Sequence[float], alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Holm's step-down procedure (controls the family-wise error rate).

    With the p-values sorted, p_(1) <= ... <= p_(m), the adjusted p-values are
        p'_(i) = max_{j <= i} min(1, (m - j + 1) p_(j)).
    H_i is rejected when p'_i <= alpha. Returns (adjusted p-values in the input
    order, boolean array of rejections).
    """
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1:
        raise ValueError("p_values must be a 1D sequence")
    if ((p < 0) | (p > 1)).any() or np.isnan(p).any():
        raise ValueError("p-values must be in [0, 1]")
    m = len(p)
    if m == 0:
        return p.copy(), np.zeros(0, dtype=bool)
    order = np.argsort(p, kind="stable")
    multipliers = m - np.arange(m)                      # m, m - 1, ..., 1
    adjusted_sorted = np.minimum(1.0, np.maximum.accumulate(multipliers * p[order]))
    adjusted = np.empty(m)
    adjusted[order] = adjusted_sorted
    return adjusted, adjusted <= alpha


# ----------------------------------------------------------------------------
# Two methods
# ----------------------------------------------------------------------------

@dataclass
class WinTieLoss:
    wins: int     # instances where a is better than b
    ties: int
    losses: int   # instances where a is worse than b


def win_tie_loss(a, b, lower_is_better: bool = True, tol: float = 0.0) -> WinTieLoss:
    """Counts of wins, ties and losses of method a against method b.

    Two values whose difference is at most tol are a tie (use tol > 0 for
    running times, which are never exactly equal).
    """
    x, y = _paired(a, b)
    diff = (y - x) if lower_is_better else (x - y)     # > 0: a is better
    ties = np.abs(diff) <= tol
    return WinTieLoss(int(((diff > 0) & ~ties).sum()), int(ties.sum()),
                      int(((diff < 0) & ~ties).sum()))


@dataclass
class WilcoxonResult:
    statistic: float
    p_value: float
    n_used: int        # pairs with a non-zero difference, those used by the test
    wtl: WinTieLoss


def wilcoxon(a, b, alternative: str = "two-sided", lower_is_better: bool = True) -> WilcoxonResult:
    """Wilcoxon signed-rank test on paired values (one pair per instance).

    alternative is stated on a - b, as in SciPy:
    - "less": a tends to be smaller than b (with lower_is_better, a is better);
    - "greater": a tends to be larger than b.
    Pairs with a zero difference (ties) are dropped (zero_method="wilcox"),
    so many ties lower the power; they appear in the counts wtl.
    The exact distribution is used when SciPy can (small samples without ties).
    If every pair is a tie, there is nothing to test and p_value = 1.
    """
    _check_alternative(alternative)
    x, y = _paired(a, b)
    wtl = win_tie_loss(x, y, lower_is_better)
    n_used = int((x != y).sum())
    if n_used == 0:
        return WilcoxonResult(0.0, 1.0, 0, wtl)
    res = stats.wilcoxon(x, y, zero_method="wilcox", alternative=alternative)
    return WilcoxonResult(float(res.statistic), float(res.pvalue), n_used, wtl)


@dataclass
class ControlComparison:
    control: int
    others: list[int]              # indices of the methods compared with the control
    p_values: np.ndarray           # two-sided Wilcoxon p-values, before adjustment
    p_adjusted: np.ndarray         # after Holm's procedure over the k - 1 comparisons
    rejected: np.ndarray           # True: method i differs significantly from the control
    wtl: list[WinTieLoss]          # wins, ties and losses of method i against the control


def wilcoxon_vs_control(scores, control: int, lower_is_better: bool = True,
                        alpha: float = 0.05) -> ControlComparison:
    """Every method against a control method chosen in advance (RWLS in Q2).

    One two-sided Wilcoxon signed-rank test per method, on the paired values of
    that method and the control, then Holm's adjustment over the k - 1 tests.
    Run it after a significant Friedman test. Unlike the post-hoc test on mean
    ranks, the raw p-value of a comparison only depends on the two methods
    compared, not on the other methods in the table [Benavoli et al. 2016].
    """
    matrix = _as_matrix(scores)
    n, k = matrix.shape
    if not 0 <= control < k:
        raise ValueError(f"control must be a column index in 0..{k - 1}")
    others = [i for i in range(k) if i != control]
    results = [wilcoxon(matrix[:, i], matrix[:, control], "two-sided", lower_is_better) for i in others]
    p_values = np.array([r.p_value for r in results])
    p_adjusted, rejected = holm(p_values, alpha)
    return ControlComparison(control, others, p_values, p_adjusted, rejected, [r.wtl for r in results])


@dataclass
class MannWhitneyResult:
    statistic: float   # U statistic of the first group
    p_value: float


def mann_whitney_exact(x, y, alternative: str = "two-sided") -> MannWhitneyResult:
    """Exact Mann-Whitney U test for two independent groups (H2a: CLR vs CYC).

    The p-value is computed on all the ways of splitting the pooled values
    into two groups of the sizes of x and y (permutation distribution), so it
    stays exact when there are ties, unlike the classical exact table.
    With 4 and 6 values there are only C(10, 4) = 210 splits.
    alternative "greater": the values of x tend to be larger than those of y.
    """
    _check_alternative(alternative)
    gx = np.asarray(x, dtype=float)
    gy = np.asarray(y, dtype=float)
    if gx.ndim != 1 or gy.ndim != 1 or len(gx) == 0 or len(gy) == 0:
        raise ValueError("x and y must be non-empty 1D arrays")
    if math.comb(len(gx) + len(gy), len(gx)) > 10**7:
        raise ValueError("too many splits for an exact test; use scipy.stats.mannwhitneyu")
    # n_resamples = inf forces SciPy to enumerate every split exactly.
    method = stats.PermutationMethod(n_resamples=np.inf)
    res = stats.mannwhitneyu(gx, gy, alternative=alternative, method=method)
    return MannWhitneyResult(float(res.statistic), float(res.pvalue))


# ----------------------------------------------------------------------------
# Error bars
# ----------------------------------------------------------------------------

def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval of a success rate successes / n.

    Unlike the normal (Wald) interval, it stays inside [0, 1] and is not of
    width 0 when the rate is 0 or 1, which happens often for success rates.
    Returns (nan, nan) when n = 0 (no run).
    """
    if n < 0 or not 0 <= successes <= max(n, 0):
        raise ValueError("need 0 <= successes <= n")
    if n == 0:
        return math.nan, math.nan
    ci = stats.binomtest(successes, n).proportion_ci(confidence_level=confidence, method="wilson")
    return float(ci.low), float(ci.high)


_BOOTSTRAP_SEED_ARG = "rng" if "rng" in inspect.signature(stats.bootstrap).parameters else "random_state"


def bootstrap_ci(data, statistic: Callable = np.median, confidence: float = 0.95,
                 n_resamples: int = 10_000, seed: int = 0, paired: bool = False,
                 method: str = "percentile") -> tuple[float, float]:
    """Bootstrap confidence interval of statistic(data).

    data: one 1D array, or a tuple of arrays.
    - One array: statistic(sample) -> float, e.g. np.median.
    - Several arrays with paired=True: the same indices are resampled in every
      array, and statistic receives one resampled array per input.
    For scaling models, use bootstrap_by_size instead: here the number of
    instances of each size would change from one sample to the next.
    The percentile method is the default; BCa ("BCa") can be asked for.
    seed makes the interval reproducible. A constant sample gives (c, c).
    """
    samples = (np.asarray(data, dtype=float),) if not isinstance(data, tuple) else \
        tuple(np.asarray(d, dtype=float) for d in data)
    if any(s.ndim != 1 or len(s) == 0 for s in samples):
        raise ValueError("data must be non-empty 1D arrays")
    if len(samples) > 1 and not paired:
        raise ValueError("several arrays are only supported with paired=True")
    if len(samples) == 1 and np.all(samples[0] == samples[0][0]):
        value = float(statistic(samples[0]))
        return value, value

    res = stats.bootstrap(
        samples,
        statistic,
        n_resamples=n_resamples,
        confidence_level=confidence,
        method=method,
        paired=paired,
        vectorized=False,
        **{_BOOTSTRAP_SEED_ARG: np.random.default_rng(seed)},
    )
    return float(res.confidence_interval.low), float(res.confidence_interval.high)


def bootstrap_by_size(sizes, values, statistic: Callable, confidence: float = 0.95,
                      n_resamples: int = 1000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap percentile interval for a scaling model [Hoos 2009].

    sizes, values: one entry per instance (values may contain inf for runs
    that did not finish). Each bootstrap sample draws, for every size
    separately, as many instances as there are of that size, with
    replacement, so the number of instances per size never changes.
    statistic(sizes, values) refits the model on the sample and returns a
    number or a 1D array (e.g. the predictions of the model at some sizes).
    Returns (low, high), the percentiles of statistic over the samples.
    """
    s = np.asarray(sizes, dtype=float)
    v = np.asarray(values, dtype=float)
    if s.ndim != 1 or s.shape != v.shape or len(s) == 0:
        raise ValueError("sizes and values must be non-empty 1D arrays of the same length")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(s == size) for size in np.unique(s)]
    results = []
    for _ in range(n_resamples):
        index = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        results.append(np.atleast_1d(np.asarray(statistic(s[index], v[index]), dtype=float)))
    results = np.vstack(results)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(results, [tail, 100 - tail], axis=0)
    if low.size == 1:
        return float(low[0]), float(high[0])
    return low, high
