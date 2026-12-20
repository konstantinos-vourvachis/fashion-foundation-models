"""Common forecaster interface. Models see only a ``ContextBatch`` (no target)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from ..data.schema import ContextBatch, TrainWindows

QUANTILES = (0.1, 0.5, 0.9)


@dataclass
class ForecastResult:
    point: np.ndarray                                   # (n, horizon); NaN where the model failed
    quantiles: dict = field(default_factory=dict)       # level -> (n, horizon)
    status: list = field(default_factory=list)          # per series: "ok" | "failed:<reason>" | "ok:<note>"

    def __post_init__(self):
        if not self.status:
            self.status = ["ok"] * len(self.point)


class Forecaster(ABC):
    """Interface implemented by every benchmarked model."""
    name: str = "base"
    family: str = "baseline"          # baseline | statistical | ml | deep | foundation
    min_history: int = 1              # minimum number of observed weeks the model needs
    needs_fit: bool = False           # trained on the development cohort (pooled)?
    requires_age: bool = False        # uses the product-age / category side information
    quantile_levels: tuple = ()       # native predictive quantiles (subset of QUANTILES)
    revision: str = "n/a"             # pinned model revision (foundation models)
    threads: int = 1

    def applicable(self, context_len: int, horizon: int) -> tuple[bool, str]:
        if context_len < self.min_history:
            return False, f"requires >= {self.min_history} observed weeks (context={context_len})"
        return True, ""

    def fit(self, train: TrainWindows) -> "Forecaster":     # noqa: D401
        return self

    @abstractmethod
    def predict(self, batch: ContextBatch) -> ForecastResult: ...

    def get_config(self) -> dict:
        return {"name": self.name}

    def storage_bytes(self) -> int:
        return 0


def clip_nonneg(res: ForecastResult) -> ForecastResult:
    """Uniform post-processing applied to *every* model: demand cannot be negative."""
    res.point = np.where(np.isnan(res.point), np.nan, np.maximum(res.point, 0.0))
    res.quantiles = {q: np.where(np.isnan(v), np.nan, np.maximum(v, 0.0)) for q, v in res.quantiles.items()}
    # enforce monotone quantiles
    if len(res.quantiles) > 1:
        lv = sorted(res.quantiles)
        stack = np.stack([res.quantiles[q] for q in lv])
        stack = np.maximum.accumulate(stack, axis=0)
        res.quantiles = {q: stack[i] for i, q in enumerate(lv)}
    return res
