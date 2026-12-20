"""Forecast accuracy metrics. All functions take arrays shaped (n_series, horizon)."""
from __future__ import annotations

import numpy as np


def _arr(y, f):
    y, f = np.asarray(y, float), np.asarray(f, float)
    if y.shape != f.shape:
        raise ValueError(f"shape mismatch: actual {y.shape} vs forecast {f.shape}")
    return y, f


def mae(y, f):
    y, f = _arr(y, f); return float(np.mean(np.abs(f - y)))


def rmse(y, f):
    y, f = _arr(y, f); return float(np.sqrt(np.mean((f - y) ** 2)))


def wape(y, f):
    """sum|f-y| / sum|y|  (NaN when total actual demand is zero - never silently 0)."""
    y, f = _arr(y, f)
    d = np.abs(y).sum()
    return float(np.abs(f - y).sum() / d) if d > 0 else float("nan")


def bias(y, f):
    """Signed mean error in units (positive = over-forecast)."""
    y, f = _arr(y, f); return float(np.mean(f - y))


def bias_pct(y, f):
    """Signed bias relative to total demand: sum(f-y)/sum(y)."""
    y, f = _arr(y, f)
    d = y.sum()
    return float((f - y).sum() / d) if d > 0 else float("nan")


def median_abs_error(y, f):
    y, f = _arr(y, f); return float(np.median(np.abs(f - y)))


def horizon_errors(y, f):
    """Per-horizon-step MAE and WAPE (dicts keyed 1..H)."""
    y, f = _arr(y, f)
    H = y.shape[1]
    return ({h + 1: float(np.mean(np.abs(f[:, h] - y[:, h]))) for h in range(H)},
            {h + 1: (float(np.abs(f[:, h] - y[:, h]).sum() / y[:, h].sum()) if y[:, h].sum() > 0 else float("nan"))
             for h in range(H)})


def interval_coverage(y, lo, hi):
    y, lo = _arr(y, lo); _, hi = _arr(y, hi)
    return float(np.mean((y >= lo) & (y <= hi)))


def interval_width(lo, hi):
    return float(np.mean(np.asarray(hi, float) - np.asarray(lo, float)))


def pinball(y, q, tau):
    y, q = _arr(y, q)
    d = y - q
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def quantile_loss(y, quantiles: dict):
    """Mean pinball loss over the supplied {tau: forecast} levels (needs all of 0.1/0.5/0.9 to be comparable)."""
    return float(np.mean([pinball(y, q, t) for t, q in quantiles.items()]))


def per_product_mae(y, f):
    y, f = _arr(y, f)
    return np.mean(np.abs(f - y), axis=1)


def summarize(y, f, quantiles: dict | None = None) -> dict:
    y, f = _arr(y, f)
    out = {"mae": mae(y, f), "rmse": rmse(y, f), "wape": wape(y, f), "bias": bias(y, f),
           "bias_pct": bias_pct(y, f), "median_ae": median_abs_error(y, f), "n": int(len(y))}
    hm, hw = horizon_errors(y, f)
    for h in hm:
        out[f"mae_h{h}"] = hm[h]; out[f"wape_h{h}"] = hw[h]
    if quantiles and all(k in quantiles for k in (0.1, 0.5, 0.9)):
        out["coverage_80"] = interval_coverage(y, quantiles[0.1], quantiles[0.9])
        out["width_80"] = interval_width(quantiles[0.1], quantiles[0.9])
        out["quantile_loss"] = quantile_loss(y, {t: quantiles[t] for t in (0.1, 0.5, 0.9)})
    return out
