"""Statistical models via Nixtla StatsForecast (ETS, ARIMA, Croston-SBA).

Model-specific processing (documented, applied by this wrapper only):
  * Estimability thresholds (min_history): ETS >= 7 weeks (measured: statsforecast AutoETS raises
    'tiny datasets' for every series with <= 6 points), ARIMA >= 8 weeks (conservative design choice:
    AutoARIMA runs on 2-6 points but degenerates to a mean model), Croston-SBA >= 2.
    Below the threshold the model is reported "not applicable" - it is *not* replaced by anything.
  * An all-zero context makes every one of these models degenerate; the wrapper returns an
    all-zero forecast and flags the row ``ok:degenerate_zero_context`` (counted in the failure log).
  * Prediction intervals (80 %) come from the model's own analytical intervals where available
    (ETS, ARIMA); Croston-SBA has none.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..data.schema import ContextBatch
from .base import Forecaster, ForecastResult


class _SF(Forecaster):
    family = "statistical"
    sf_model_cls = None
    col = ""
    intervals = False

    def _make(self):
        raise NotImplementedError

    def predict(self, batch: ContextBatch):
        from statsforecast import StatsForecast
        n, h = len(batch), batch.horizon
        point = np.full((n, h), np.nan)
        lo = np.full((n, h), np.nan); hi = np.full((n, h), np.nan)
        status = ["ok"] * n
        live = []
        for i, c in enumerate(batch.contexts):
            if np.allclose(c, 0.0):
                point[i] = 0.0; lo[i] = 0.0; hi[i] = 0.0; status[i] = "ok:degenerate_zero_context"
            else:
                live.append(i)
        if live:
            df = pd.concat([pd.DataFrame({"unique_id": str(i), "ds": np.arange(len(batch.contexts[i])),
                                          "y": batch.contexts[i]}) for i in live], ignore_index=True)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    kw = {"level": [80]} if self.intervals else {}
                    fc = StatsForecast(models=[self._make()], freq=1, n_jobs=1).forecast(df=df, h=h, **kw)
                for i in live:
                    r = fc[fc.unique_id == str(i)].sort_values("ds")
                    vals = r[self.col].to_numpy(dtype=float)
                    if len(vals) != h or not np.isfinite(vals).all():
                        status[i] = "failed:non_finite_forecast"; continue
                    point[i] = vals
                    if self.intervals:
                        lo[i] = r[f"{self.col}-lo-80"].to_numpy(dtype=float)
                        hi[i] = r[f"{self.col}-hi-80"].to_numpy(dtype=float)
            except Exception as e:  # isolate failures per series
                for i in live:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            d1 = df[df.unique_id == str(i)]
                            kw = {"level": [80]} if self.intervals else {}
                            r = StatsForecast(models=[self._make()], freq=1, n_jobs=1).forecast(df=d1, h=h, **kw)
                        vals = r[self.col].to_numpy(dtype=float)
                        if not np.isfinite(vals).all():
                            raise ValueError("non-finite forecast")
                        point[i] = vals
                        if self.intervals:
                            lo[i] = r[f"{self.col}-lo-80"].to_numpy(float); hi[i] = r[f"{self.col}-hi-80"].to_numpy(float)
                    except Exception as e2:
                        status[i] = f"failed:{type(e2).__name__}:{str(e2)[:80]}"
        res = ForecastResult(point, status=status)
        if self.intervals:
            res.quantiles = {0.1: lo, 0.5: point.copy(), 0.9: hi}
        return res


class ETS(_SF):
    name, min_history, col, intervals = "ets", 7, "AutoETS", True
    quantile_levels = (0.1, 0.5, 0.9)

    def _make(self):
        from statsforecast.models import AutoETS
        return AutoETS(season_length=1)


class ARIMA(_SF):
    name, min_history, col, intervals = "arima", 8, "AutoARIMA", True
    quantile_levels = (0.1, 0.5, 0.9)

    def _make(self):
        from statsforecast.models import AutoARIMA
        return AutoARIMA(season_length=1)


class CrostonSBA(_SF):
    name, min_history, col, intervals = "croston_sba", 2, "CrostonSBA", False

    def _make(self):
        from statsforecast.models import CrostonSBA
        return CrostonSBA()
