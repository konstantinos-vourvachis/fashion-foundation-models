"""Paired product-level comparisons with cluster-bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
from scipy import stats as sps


def _clusters(groups, n):
    if groups is None:
        return [np.array([i]) for i in range(n)]
    groups = np.asarray(groups)
    return [np.flatnonzero(groups == g) for g in np.unique(groups)]


def bootstrap_indices(n, groups, B, seed):
    """Resample whole clusters (e.g. all stores of an item) with replacement.
    Returns a list of B index arrays; reuse it across models so comparisons stay paired."""
    cl = _clusters(groups, n)
    rng = np.random.default_rng(seed)
    k = len(cl)
    return [np.concatenate([cl[j] for j in rng.integers(0, k, k)]) for _ in range(B)]


def paired_bootstrap_mean_diff(err_a, err_b, boot, alpha=0.05):
    """CI for mean(err_a - err_b) using precomputed bootstrap indices. Negative => A has lower error."""
    d = np.asarray(err_a, float) - np.asarray(err_b, float)
    means = np.array([d[ix].mean() for ix in boot])
    return float(d.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_rel_improvement(y, f_a, f_b, boot, alpha=0.05):
    """Relative WAPE improvement of A over B: 1 - WAPE_A / WAPE_B  (positive => A better).
    Products are resampled jointly so the pairing is preserved."""
    y, f_a, f_b = np.asarray(y, float), np.asarray(f_a, float), np.asarray(f_b, float)
    ea, eb = np.abs(f_a - y).sum(axis=1), np.abs(f_b - y).sum(axis=1)

    def rel(ix):
        b = eb[ix].sum()
        return 1.0 - ea[ix].sum() / b if b > 0 else np.nan
    pt = rel(np.arange(len(y)))
    vals = np.array([rel(ix) for ix in boot])
    vals = vals[~np.isnan(vals)]
    return float(pt), float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def bootstrap_metric_ci(y, f, boot, metric="wape", alpha=0.05):
    """Percentile CI of an aggregate metric (wape | mae) over product-cluster resamples."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    ae = np.abs(f - y)

    def val(ix):
        if metric == "wape":
            d = y[ix].sum()
            return ae[ix].sum() / d if d > 0 else np.nan
        return ae[ix].mean()
    v = np.array([val(ix) for ix in boot]); v = v[~np.isnan(v)]
    return float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))


def wilcoxon_p(err_a, err_b):
    d = np.asarray(err_a, float) - np.asarray(err_b, float)
    if np.allclose(d, 0):
        return 1.0
    try:
        return float(sps.wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="auto").pvalue)
    except ValueError:
        return 1.0


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def significant(ci_lo, ci_hi, p_adj, alpha=0.05) -> bool:
    """Claim significance only if the bootstrap CI excludes 0 *and* the Holm-adjusted p < alpha."""
    return bool((ci_lo > 0 or ci_hi < 0) and p_adj < alpha)
