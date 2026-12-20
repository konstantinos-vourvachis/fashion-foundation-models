"""Synthetic fashion-style lifecycle generator.

!!! SYNTHETIC DATA !!!  Used only for the demo, the CI smoke test and unit tests.
Nothing generated here is ever reported as a real-world benchmark result.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = ("dresses", "tops", "outerwear", "accessories")


def make_synthetic_launches(n: int = 60, weeks: int = 12, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Return (meta, matrix[n, weeks]) of launch-aligned weekly unit sales.

    Lifecycle = fast ramp-up -> peak -> decay, scaled per product, Poisson noise,
    category-specific peak timing. Fully deterministic given ``seed``.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(weeks)
    rows, mat = [], []
    peak_week = {"dresses": 3, "tops": 2, "outerwear": 5, "accessories": 4}
    for i in range(n):
        cat = CATEGORIES[i % len(CATEGORIES)]
        scale = float(np.exp(rng.normal(2.3, 0.7)))
        pk = peak_week[cat] + rng.integers(-1, 2)
        curve = np.exp(-0.5 * ((t - pk) / (1.5 + 0.35 * t.clip(min=pk))) ** 2)
        mean = np.maximum(scale * curve, 0.05)
        y = rng.poisson(mean).astype(float)
        rows.append({"series_id": f"SYN_{i:04d}", "cat_id": cat, "launch_idx": 0, "synthetic": True})
        mat.append(y)
    return pd.DataFrame(rows), np.vstack(mat)
