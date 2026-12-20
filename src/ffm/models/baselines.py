"""Simple, training-free baselines (plus the category lifecycle curve learned on the dev cohort)."""
from __future__ import annotations

import numpy as np

from ..data.schema import ContextBatch, TrainWindows
from .base import Forecaster, ForecastResult


class LastValue(Forecaster):
    name, family, min_history = "last_value", "baseline", 1

    def predict(self, batch):
        h = batch.horizon
        return ForecastResult(np.vstack([np.full(h, c[-1]) for c in batch.contexts]))


class HistoricalMean(Forecaster):
    name, family, min_history = "historical_mean", "baseline", 1

    def predict(self, batch):
        return ForecastResult(np.vstack([np.full(batch.horizon, c.mean()) for c in batch.contexts]))


class MovingAverage(Forecaster):
    family, min_history = "baseline", 1

    def __init__(self, window: int = 4):
        self.window = window
        self.name = f"moving_average_{window}"

    def predict(self, batch):
        return ForecastResult(np.vstack([np.full(batch.horizon, c[-self.window:].mean()) for c in batch.contexts]))

    def get_config(self):
        return {"name": self.name, "window": self.window}


class SeasonalNaive(Forecaster):
    """y[t+h] = y[t+h-season]. Valid only when the context spans a full season."""
    family = "baseline"

    def __init__(self, season: int = 52):
        self.season = season
        self.name = "seasonal_naive"
        self.min_history = season

    def applicable(self, context_len, horizon):
        if context_len < self.season:
            return False, f"needs a full season of {self.season} weeks (context={context_len})"
        if horizon > self.season:
            return False, "horizon exceeds season length"
        return True, ""

    def predict(self, batch):
        out = []
        for c in batch.contexts:
            out.append(c[len(c) - self.season: len(c) - self.season + batch.horizon])
        return ForecastResult(np.vstack(out))

    def get_config(self):
        return {"name": self.name, "season": self.season}


class CategoryLifecycle(Forecaster):
    """Historical category lifecycle curve.

    Learned on development products only: mean units by (category, weeks-since-launch).
    Forecast = curve[category][age + h] * scale, scale = mean(context) / mean(curve over the
    context weeks). With zero history (context empty) the unscaled curve is returned - this is
    the only model in the study that can forecast a product with *no* own observations.
    """
    name, family, min_history, needs_fit, requires_age = "category_lifecycle", "baseline", 0, True, True

    def __init__(self, lifecycle_weeks: int = 12):
        self.lifecycle_weeks = lifecycle_weeks
        self.curves: dict = {}
        self.global_curve: np.ndarray | None = None

    def fit_matrix(self, matrix: np.ndarray, cats) -> "CategoryLifecycle":
        """Fit from full dev lifecycles [n, lifecycle_weeks]."""
        cats = np.asarray(cats)
        self.global_curve = matrix[:, : self.lifecycle_weeks].mean(axis=0)
        self.curves = {c: matrix[cats == c][:, : self.lifecycle_weeks].mean(axis=0) for c in np.unique(cats)}
        return self

    def fit(self, train: TrainWindows):
        raise RuntimeError("CategoryLifecycle is fitted with fit_matrix() on full dev lifecycles")

    def applicable(self, context_len, horizon):
        return True, ""

    def predict(self, batch: ContextBatch):
        h = batch.horizon
        out = np.zeros((len(batch), h))
        status = []
        for i, (c, age, cat) in enumerate(zip(batch.contexts, batch.ages, batch.categories)):
            curve = self.curves.get(cat, self.global_curve)
            age = int(age)
            if age + h > len(curve):
                out[i] = np.nan; status.append("failed:horizon beyond fitted lifecycle"); continue
            fut = curve[age: age + h]
            if len(c) == 0:
                out[i] = fut; status.append("ok:zero_history_unscaled"); continue
            past = curve[age - len(c): age]
            den = past.mean()
            if den <= 1e-9:
                out[i] = fut; status.append("ok:unscaled_fallback"); continue
            out[i] = fut * (c.mean() / den); status.append("ok")
        return ForecastResult(out, status=status)

    def get_config(self):
        return {"name": self.name, "lifecycle_weeks": self.lifecycle_weeks}
