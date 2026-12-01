import math

import numpy as np
import pytest
from scipy import stats as sps

from setcover import stats


# ----------------------------------------------------------------------------
# Ranks and Friedman
# ----------------------------------------------------------------------------

def test_average_ranks_ties_share_the_mean_rank():
    # Instance 1: method 0 best. Instance 2: methods 0 and 1 tied for best.
    ranks = stats.average_ranks([[1, 2, 3], [5, 5, 9]])
    assert ranks == pytest.approx([(1 + 1.5) / 2, (2 + 1.5) / 2, 3])


def test_average_ranks_higher_is_better():
    ranks = stats.average_ranks([[1, 2, 3]], lower_is_better=False)
    assert ranks == pytest.approx([3, 2, 1])


def test_iman_davenport_matches_demsar_example():
    # Demsar (2006), Section 3.2.2: N = 14 data sets, k = 4 classifiers,
    # average ranks 3.143, 2.000, 2.893, 1.964 give chi2_F = 9.28 and F_F = 3.69.
    n, k = 14, 4
    ranks = np.array([3.143, 2.000, 2.893, 1.964])
    chi2 = 12 * n / (k * (k + 1)) * (np.sum(ranks**2) - k * (k + 1) ** 2 / 4)
    assert chi2 == pytest.approx(9.28, abs=0.01)
    f_stat, df1, df2, p = stats.iman_davenport(chi2, n, k)
    assert (df1, df2) == (3, 39)
    assert f_stat == pytest.approx(3.69, abs=0.01)
    # Demsar: the critical value of F(3, 39) at 5% is 2.85, so H0 is rejected.
    assert sps.f.ppf(0.95, 3, 39) == pytest.approx(2.85, abs=0.01)
    assert p < 0.05


def test_friedman_without_ties_matches_demsar_formula():
    rng = np.random.default_rng(0)
    scores = rng.random((12, 4))       # continuous values: no ties
    res = stats.friedman(scores)
    n, k = scores.shape
    r = res.average_ranks
    expected = 12 * n / (k * (k + 1)) * (np.sum(r**2) - k * (k + 1) ** 2 / 4)
    assert res.chi2 == pytest.approx(expected)
    assert (res.n_instances, res.n_methods, res.df1, res.df2) == (12, 4, 3, 33)
    assert res.f_stat == pytest.approx((n - 1) * expected / (n * (k - 1) - expected))


def test_friedman_detects_a_clear_difference():
    rng = np.random.default_rng(1)
    base = rng.random(20)
    scores = np.column_stack([base, base + 1, base + 2])   # method 0 always best
    res = stats.friedman(scores)
    assert res.average_ranks == pytest.approx([1, 2, 3])
    # Perfect agreement: chi2_F = N (k - 1) and F_F is infinite.
    assert res.chi2 == pytest.approx(40)
    assert res.f_stat == math.inf
    assert res.p_value == 0.0


def test_friedman_equivalent_methods_are_not_rejected():
    rng = np.random.default_rng(2)
    res = stats.friedman(rng.random((30, 4)))
    assert res.p_value > 0.05


def test_friedman_all_ties():
    res = stats.friedman([[3, 3, 3], [5, 5, 5]])
    assert res.chi2 == 0.0
    assert res.p_value == 1.0
    assert res.average_ranks == pytest.approx([2, 2, 2])


def test_friedman_input_checks():
    with pytest.raises(ValueError):
        stats.friedman([[1, 2], [3, 4]])          # only 2 methods
    with pytest.raises(ValueError):
        stats.friedman([[1, 2, np.nan], [3, 4, 5]])
    with pytest.raises(ValueError):
        stats.friedman([1, 2, 3])


# ----------------------------------------------------------------------------
# Holm and post-hoc
# ----------------------------------------------------------------------------

def test_holm_by_hand():
    # Sorted: 0.005*4 = 0.02, 0.01*3 = 0.03, 0.03*2 = 0.06, 0.04*1 = 0.04 -> 0.06 (monotone).
    adjusted, rejected = stats.holm([0.01, 0.04, 0.03, 0.005])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert rejected.tolist() == [True, False, False, True]


def test_holm_is_capped_at_one_and_keeps_order():
    adjusted, rejected = stats.holm([0.5, 0.9, 0.6])
    assert adjusted == pytest.approx([1.0, 1.0, 1.0])
    assert not rejected.any()
    adjusted, _ = stats.holm([0.2])
    assert adjusted == pytest.approx([0.2])


def test_holm_rejects_invalid_p_values():
    with pytest.raises(ValueError):
        stats.holm([0.1, 1.5])


def test_post_hoc_against_control():
    rng = np.random.default_rng(3)
    base = rng.random(25)
    # Column 1 (control) is always best; column 2 is close to it; column 0 is far worse.
    scores = np.column_stack([base + 5, base, base + rng.normal(0, 0.01, 25) + 0.001])
    res = stats.friedman_post_hoc(scores, control=1)
    assert res.others == [0, 2]
    n, k = scores.shape
    ranks = stats.average_ranks(scores)
    se = math.sqrt(k * (k + 1) / (6 * n))
    assert res.z == pytest.approx([(ranks[0] - ranks[1]) / se, (ranks[2] - ranks[1]) / se])
    assert (res.z > 0).all()                      # both are worse than the control
    assert res.rejected[0]
    assert (res.p_adjusted >= res.p_values).all()


def test_post_hoc_bad_control():
    with pytest.raises(ValueError):
        stats.friedman_post_hoc([[1, 2, 3], [1, 2, 3]], control=3)


# ----------------------------------------------------------------------------
# Two methods
# ----------------------------------------------------------------------------

def test_win_tie_loss():
    wtl = stats.win_tie_loss([1, 2, 3, 4], [2, 2, 1, 5])
    assert (wtl.wins, wtl.ties, wtl.losses) == (2, 1, 1)
    wtl = stats.win_tie_loss([1, 2, 3, 4], [2, 2, 1, 5], lower_is_better=False)
    assert (wtl.wins, wtl.ties, wtl.losses) == (1, 1, 2)


def test_win_tie_loss_with_tolerance():
    wtl = stats.win_tie_loss([1.00, 2.0], [1.004, 3.0], tol=0.01)
    assert (wtl.wins, wtl.ties, wtl.losses) == (1, 1, 0)


def test_wilcoxon_exact_one_sided():
    # 10 distinct positive differences: exact p-value 1 / 2^10.
    a = np.arange(10) + 0.0
    b = a + np.arange(1, 11)
    res = stats.wilcoxon(a, b, alternative="less")
    assert res.p_value == pytest.approx(1 / 2**10)
    assert res.n_used == 10
    assert (res.wtl.wins, res.wtl.ties, res.wtl.losses) == (10, 0, 0)


def test_wilcoxon_drops_ties_and_reports_them():
    a = [1, 2, 3, 4, 5, 6]
    b = [1, 2, 3, 5, 7, 9]
    res = stats.wilcoxon(a, b, alternative="less")
    assert res.n_used == 3
    assert res.wtl.ties == 3
    expected = sps.wilcoxon([4, 5, 6], [5, 7, 9], alternative="less").pvalue
    assert res.p_value == pytest.approx(expected)


def test_wilcoxon_all_ties():
    res = stats.wilcoxon([3, 4, 5], [3, 4, 5])
    assert res.p_value == 1.0
    assert res.n_used == 0
    assert res.wtl.ties == 3


def test_wilcoxon_input_checks():
    with pytest.raises(ValueError):
        stats.wilcoxon([1, 2], [1, 2, 3])
    with pytest.raises(ValueError):
        stats.wilcoxon([1, 2], [1, 3], alternative="bigger")


def test_mann_whitney_exact_complete_separation():
    # H2a setting: 4 CLR values all above 6 CYC values.
    # Only 1 of the C(10, 4) = 210 splits is as extreme: p = 1/210.
    clr = [0.30, 0.25, 0.28, 0.40]
    cyc = [0.05, 0.10, 0.02, 0.07, 0.12, 0.08]
    res = stats.mann_whitney_exact(clr, cyc, alternative="greater")
    assert res.statistic == 24
    assert res.p_value == pytest.approx(1 / 210)
    two_sided = stats.mann_whitney_exact(clr, cyc)
    assert two_sided.p_value == pytest.approx(2 / 210)


def test_mann_whitney_exact_with_ties_counts_every_split():
    x = [1, 2, 2]
    y = [2, 3, 3, 4]
    res = stats.mann_whitney_exact(x, y, alternative="less")
    # Brute force over the C(7, 3) = 35 splits of the pooled values.
    from itertools import combinations
    pooled = np.array(x + y, dtype=float)

    def u_stat(g1, g2):
        return sum((a > b) + 0.5 * (a == b) for a in g1 for b in g2)

    u_obs = u_stat(x, y)
    count = 0
    splits = list(combinations(range(7), 3))
    for idx in splits:
        g1 = pooled[list(idx)]
        g2 = np.delete(pooled, list(idx))
        count += u_stat(g1, g2) <= u_obs + 1e-12
    assert res.statistic == pytest.approx(u_obs)
    assert res.p_value == pytest.approx(count / len(splits))


def test_mann_whitney_input_checks():
    with pytest.raises(ValueError):
        stats.mann_whitney_exact([], [1, 2])


# ----------------------------------------------------------------------------
# Error bars
# ----------------------------------------------------------------------------

def _wilson_by_hand(k, n, z=1.959963984540054):
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z / (1 + z**2 / n) * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return centre - half, centre + half


@pytest.mark.parametrize("k,n", [(0, 10), (5, 10), (10, 10), (7, 30), (1, 3)])
def test_wilson_interval_matches_formula(k, n):
    low, high = stats.wilson_interval(k, n)
    expected_low, expected_high = _wilson_by_hand(k, n)
    assert low == pytest.approx(max(0.0, expected_low), abs=1e-9)
    assert high == pytest.approx(min(1.0, expected_high), abs=1e-9)
    assert 0 <= low <= k / n <= high <= 1


def test_wilson_interval_edge_cases():
    low, high = stats.wilson_interval(0, 0)
    assert math.isnan(low) and math.isnan(high)
    with pytest.raises(ValueError):
        stats.wilson_interval(4, 3)


def test_bootstrap_median_contains_true_value_and_is_reproducible():
    rng = np.random.default_rng(4)
    sample = rng.exponential(scale=2.0, size=400)   # true median 2 ln 2
    low, high = stats.bootstrap_ci(sample, np.median, n_resamples=2000, seed=7)
    assert low < 2 * math.log(2) < high
    assert low < np.median(sample) < high
    assert stats.bootstrap_ci(sample, np.median, n_resamples=2000, seed=7) == (low, high)


def test_bootstrap_constant_sample():
    assert stats.bootstrap_ci([3.0, 3.0, 3.0]) == (3.0, 3.0)


def test_bootstrap_paired_scaling_parameter():
    # Scaling model time = a * b^n: log(time) is linear in n, slope log(b).
    rng = np.random.default_rng(5)
    sizes = np.repeat(np.arange(10, 31, 2), 10).astype(float)
    times = 0.001 * 1.5**sizes * rng.lognormal(0, 0.2, len(sizes))

    def base(n, t):
        return math.exp(np.polyfit(n, np.log(t), 1)[0])

    low, high = stats.bootstrap_ci((sizes, times), base, paired=True, n_resamples=1000, seed=0)
    assert low < 1.5 < high


def test_bootstrap_several_arrays_need_paired():
    with pytest.raises(ValueError):
        stats.bootstrap_ci(([1.0, 2.0], [3.0, 4.0]), lambda a, b: 0.0)