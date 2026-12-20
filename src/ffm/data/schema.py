"""Input validation and the ground-truth-separating window containers.

The key invariant of the whole benchmark lives here: a model only ever receives a
``ContextBatch`` (history + non-target metadata). The hidden future is held in
``EvalWindows.targets`` and is used exclusively by the evaluation code.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class SeriesValidationError(ValueError):
    """Raised when an input series cannot be used as forecasting context."""


def validate_series(x, *, allow_negative: bool = False, allow_nan: bool = False,
                    min_length: int = 0, name: str = "series") -> np.ndarray:
    """Return ``x`` as a 1-D float64 array or raise ``SeriesValidationError``."""
    a = np.asarray(x, dtype=float)
    if a.ndim != 1:
        raise SeriesValidationError(f"{name}: expected 1-D input, got shape {a.shape}")
    if len(a) < min_length:
        raise SeriesValidationError(f"{name}: need >= {min_length} observations, got {len(a)}")
    if np.isinf(a).any():
        raise SeriesValidationError(f"{name}: contains +/-inf")
    if not allow_nan and np.isnan(a).any():
        raise SeriesValidationError(f"{name}: contains NaN (use handle_missing first)")
    if not allow_negative and (a[~np.isnan(a)] < 0).any():
        raise SeriesValidationError(f"{name}: negative demand values")
    return a


def handle_missing(x, policy: str = "error") -> tuple[np.ndarray, int]:
    """Explicit missing-value policy. Returns (series, number_of_imputed_points).

    * ``error``  - raise if any NaN is present (default; nothing is invented)
    * ``drop_leading`` - strip leading NaNs (pre-launch weeks), error on interior NaN
    * ``zero``   - interior NaN -> 0 (documented assumption: no recorded sale)
    * ``linear`` - interior NaN -> linear interpolation (documented imputation)
    """
    a = np.asarray(x, dtype=float).copy()
    if not np.isnan(a).any():
        return a, 0
    if policy == "error":
        raise SeriesValidationError("series contains NaN and policy='error'")
    lead = 0
    while lead < len(a) and np.isnan(a[lead]):
        lead += 1
    if policy == "drop_leading":
        a = a[lead:]
        if np.isnan(a).any():
            raise SeriesValidationError("interior NaN present; policy 'drop_leading' does not impute")
        return a, 0
    a = a[lead:]
    nan = np.isnan(a)
    n = int(nan.sum())
    if n == len(a):
        raise SeriesValidationError("series is entirely missing")
    if policy == "zero":
        a[nan] = 0.0
    elif policy == "linear":
        idx = np.arange(len(a))
        a[nan] = np.interp(idx[nan], idx[~nan], a[~nan])
    else:
        raise SeriesValidationError(f"unknown missing-value policy {policy!r}")
    return a, n


@dataclass(frozen=True)
class ContextBatch:
    """Everything a forecaster is allowed to see. No target information."""
    contexts: list           # list[np.ndarray] - observed history per series (may differ in length)
    ages: np.ndarray         # forecast origin, in weeks since launch (known calendar info)
    categories: list         # category label per series (known product attribute)
    horizon: int

    def __len__(self) -> int:
        return len(self.contexts)

    @property
    def lengths(self) -> np.ndarray:
        return np.array([len(c) for c in self.contexts])


@dataclass
class EvalWindows:
    """History + hidden future for one experiment. ``targets`` must never reach a model."""
    experiment: str
    series_ids: list
    contexts: list
    targets: np.ndarray      # (n, horizon) -- ground truth, evaluation only
    ages: np.ndarray
    categories: list
    horizon: int
    context_len: int
    origin: int
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.series_ids)

    def to_context_batch(self) -> ContextBatch:
        """Strip ground truth. This is the only way models receive evaluation data."""
        return ContextBatch(
            contexts=[np.array(c, dtype=float, copy=True) for c in self.contexts],
            ages=self.ages.copy(),
            categories=list(self.categories),
            horizon=self.horizon,
        )


@dataclass
class TrainWindows:
    """Pooled training windows drawn from the development cohort only."""
    contexts: np.ndarray     # (n, context_len)
    targets: np.ndarray      # (n, horizon)
    ages: np.ndarray
    categories: list
    horizon: int
    context_len: int

    def __len__(self) -> int:
        return len(self.contexts)
