import numpy as np

from ffm.evaluation import stats as S


def test_holm_adjustment_monotone_and_bounded():
    p = np.array([0.001, 0.04, 0.03, 0.5])
    a = S.holm(p)
    assert (a >= p).all() and (a <= 1).all()
    np.testing.assert_allclose(a, [0.004, 0.09, 0.09, 0.5])
    assert S.holm([0.2])[0] == 0.2


def test_bootstrap_mean_diff_ci_covers_truth_and_is_deterministic():
    rng = np.random.default_rng(0)
    b = rng.gamma(2, 2, 300); a = b - 0.8 + rng.normal(0, 0.3, 300)
    boot = S.bootstrap_indices(300, None, 800, seed=1)
    md, lo, hi = S.paired_bootstrap_mean_diff(a, b, boot)
    assert lo < md < hi and hi < 0                     # clearly better
    assert S.paired_bootstrap_mean_diff(a, b, S.bootstrap_indices(300, None, 800, seed=1)) == (md, lo, hi)


def test_no_difference_is_not_significant():
    rng = np.random.default_rng(1)
    b = rng.gamma(2, 2, 100); e = rng.normal(0, 0.05, 50); a = b + np.concatenate([e, -e])   # mean difference exactly 0
    boot = S.bootstrap_indices(100, None, 800, seed=1)
    md, lo, hi = S.paired_bootstrap_mean_diff(a, b, boot)
    assert lo < 0 < hi
    assert not S.significant(lo, hi, S.holm([S.wilcoxon_p(a, b)])[0])


def test_cluster_bootstrap_resamples_whole_clusters():
    groups = np.array([0, 0, 0, 1, 1, 2])
    for ix in S.bootstrap_indices(6, groups, 20, seed=0):
        counts = np.bincount(groups[ix], minlength=3)
        assert counts[0] % 3 == 0 and counts[1] % 2 == 0   # whole clusters only


def test_relative_improvement_sign():
    y = np.full((50, 4), 10.0)
    good, bad = y + 1, y + 4
    boot = S.bootstrap_indices(50, None, 200, 0)
    rel, lo, hi = S.paired_bootstrap_rel_improvement(y, good, bad, boot)
    assert rel > 0 and lo > 0
    assert S.significant(0.1, 0.5, 0.001) and not S.significant(-0.1, 0.5, 0.001) and not S.significant(0.1, 0.5, 0.2)
