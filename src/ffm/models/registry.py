"""Model construction from configuration."""
from __future__ import annotations

from .baselines import CategoryLifecycle, HistoricalMean, LastValue, MovingAverage, SeasonalNaive
from .deep import LSTMPooled, NBeatsPooled
from .foundation import ChronosForecaster, TimesFMForecaster
from .ml import LightGBMLag
from .statistical import ARIMA, ETS, CrostonSBA

FAMILY_ORDER = ["baseline", "statistical", "ml", "deep", "foundation"]


def build_model(spec: dict, context_len: int, horizon: int, threads: int, seed: int):
    """``spec`` comes from configs/*.yaml ``models`` list."""
    k = spec["kind"]
    if k == "last_value": return LastValue()
    if k == "historical_mean": return HistoricalMean()
    if k == "moving_average": return MovingAverage(spec.get("window", 4))
    if k == "seasonal_naive": return SeasonalNaive(spec.get("season", 52))
    if k == "category_lifecycle": return CategoryLifecycle(spec.get("lifecycle_weeks", 12))
    if k == "ets": return ETS()
    if k == "arima": return ARIMA()
    if k == "croston_sba": return CrostonSBA()
    if k == "lightgbm": return LightGBMLag(context_len, spec.get("params"), seed, threads)
    if k == "lstm": return LSTMPooled(context_len, horizon, seed=seed, threads=threads, **spec.get("params", {}))
    if k == "nbeats": return NBeatsPooled(context_len, horizon, seed=seed, threads=threads, **spec.get("params", {}))
    if k == "chronos":
        return ChronosForecaster(spec["name"], spec["repo"], spec["revision"], threads, seed)
    if k == "timesfm":
        return TimesFMForecaster(spec["name"], spec["repo"], spec["revision"], threads, seed,
                                 max_context=spec.get("max_context", 64), max_horizon=spec.get("max_horizon", 8))
    raise ValueError(f"unknown model kind {k!r}")
