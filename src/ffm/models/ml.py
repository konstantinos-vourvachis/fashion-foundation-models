"""Pooled LightGBM with historical lag features (direct multi-horizon)."""
from __future__ import annotations

import numpy as np

from ..data.schema import ContextBatch, TrainWindows
from .base import Forecaster, ForecastResult

CAT_CODES = {"FOODS": 0, "HOUSEHOLD": 1, "HOBBIES": 2, "dresses": 0, "tops": 1, "outerwear": 2, "accessories": 3}


def _scale(ctx2d: np.ndarray) -> np.ndarray:
    return 1.0 + ctx2d.mean(axis=1)


def make_features(ctxs: np.ndarray, ages, cats, h: int) -> np.ndarray:
    """Rows = (series, horizon step). Lags are scale-normalised by 1 + context mean."""
    s = _scale(ctxs)
    z = ctxs / s[:, None]
    n, c = z.shape
    cols = [np.repeat(z[:, ::-1], h, axis=0)]                      # lag1..lagc
    cols.append(np.repeat(np.log(s)[:, None], h, axis=0))
    cols.append(np.repeat(np.asarray(ages, float)[:, None], h, axis=0))
    cols.append(np.repeat(np.array([CAT_CODES.get(x, -1) for x in cats], float)[:, None], h, axis=0))
    cols.append(np.tile(np.arange(1, h + 1, dtype=float), n)[:, None])
    return np.hstack(cols)


class LightGBMLag(Forecaster):
    name, family, needs_fit, requires_age, min_history = "lightgbm_lags", "ml", True, True, 1

    def __init__(self, context_len: int, params: dict | None = None, seed: int = 42, threads: int = 4):
        self.context_len = context_len
        self.min_history = context_len
        self.seed, self.threads = seed, threads
        self.params = dict(objective="l1", n_estimators=300, learning_rate=0.05, num_leaves=15,
                           min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.9,
                           reg_lambda=1.0, verbose=-1, deterministic=True, force_row_wise=True)
        if params:
            self.params.update(params)
        self.model = None

    def applicable(self, context_len, horizon):
        if context_len != self.context_len:
            return False, f"model trained for context={self.context_len}"
        return True, ""

    def fit(self, tr: TrainWindows):
        import lightgbm as lgb
        X = make_features(tr.contexts, tr.ages, tr.categories, tr.horizon)
        s = _scale(tr.contexts)
        y = (tr.targets / s[:, None]).reshape(-1)
        self.model = lgb.LGBMRegressor(random_state=self.seed, n_jobs=self.threads, **self.params)
        self.model.fit(X, y)
        self.horizon = tr.horizon
        return self

    def predict(self, batch: ContextBatch):
        ctx = np.vstack([np.asarray(c, float) for c in batch.contexts])
        X = make_features(ctx, batch.ages, batch.categories, batch.horizon)
        p = self.model.predict(X).reshape(len(ctx), batch.horizon) * _scale(ctx)[:, None]
        return ForecastResult(p)

    def get_config(self):
        return {"name": self.name, "context_len": self.context_len, "seed": self.seed, "params": self.params}

    def save(self, path):
        import joblib
        joblib.dump(self.model, path)

    def load(self, path):
        import joblib
        self.model = joblib.load(path)
        return self
