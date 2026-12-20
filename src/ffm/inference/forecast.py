"""Forecast one series with any training-free model (baselines, statistical, foundation)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from ..data.schema import ContextBatch, handle_missing, validate_series
from ..models.base import clip_nonneg
from ..models.registry import build_model

TRAINING_FREE = {"last_value", "historical_mean", "moving_average", "seasonal_naive", "ets", "arima", "croston_sba",
                 "chronos", "timesfm"}


def _config_path() -> Path:
    here = Path(__file__).resolve()
    for p in (Path.cwd() / "configs" / "benchmark.yaml", *[a / "configs" / "benchmark.yaml" for a in here.parents]):
        if p.exists():
            return p
    raise FileNotFoundError("configs/benchmark.yaml not found; run from the repository root")


def available_models(config: str | None = None) -> dict:
    cfg = yaml.safe_load(open(config or _config_path()))
    return {s.get("name", {"moving_average": "moving_average_4"}.get(s["kind"], s["kind"])): s
            for s in cfg["models"] if s["kind"] in TRAINING_FREE}


def forecast_series(values, model: str = "moving_average_4", horizon: int = 4, missing: str = "error",
                    config: str | None = None, threads: int = 4) -> dict:
    """Returns {'model','revision','horizon','context_len','point','q10','q90'} for a single history.
    Raises ValueError if the model cannot forecast this history (never silently falls back)."""
    specs = available_models(config)
    if model not in specs:
        raise ValueError(f"model {model!r} unavailable for single-series CLI; choose from {sorted(specs)}")
    x, n_imputed = handle_missing(values, missing)
    x = validate_series(x, min_length=1, name="history")
    spec = specs[model]
    m = build_model(spec, len(x), horizon, threads, 42)
    ok, why = m.applicable(len(x), horizon)
    if not ok:
        raise ValueError(f"{model}: {why}")
    if hasattr(m, "load"):
        m.load()
    batch = ContextBatch([x], np.array([len(x)]), ["unknown"], horizon)
    res = clip_nonneg(m.predict(batch))
    if res.status[0].startswith("failed"):
        raise ValueError(f"{model}: {res.status[0]}")
    out = {"model": m.name, "revision": getattr(m, "revision", "n/a"), "horizon": horizon, "context_len": len(x),
           "imputed_points": n_imputed, "point": res.point[0].tolist()}
    if 0.1 in res.quantiles:
        out["q10"], out["q90"] = res.quantiles[0.1][0].tolist(), res.quantiles[0.9][0].tolist()
    return out
