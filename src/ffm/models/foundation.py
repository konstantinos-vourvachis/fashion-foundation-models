"""Real pretrained time-series foundation models. No fakes, no silent substitution.

If a checkpoint cannot be loaded, ``load()`` raises ``ModelUnavailable`` and the runner records
the exact reason in the failure log; the model is simply absent from the results.

All models run zero-shot: weights are frozen (``torch.inference_mode``), there is no gradient
step and no per-dataset tuning. Series are forecast independently (Chronos-2 ``cross_learning``
is explicitly off; TimesFM and Chronos-Bolt/T5 are univariate by construction).
"""
from __future__ import annotations

import os
import time

import numpy as np

from ..data.schema import ContextBatch
from .base import QUANTILES, Forecaster, ForecastResult


class ModelUnavailable(RuntimeError):
    pass


def resolve_snapshot(repo: str, revision: str, allow_patterns=None) -> str:
    """Return the local snapshot dir of ``repo@revision`` (downloads into the HF cache, outside Git)."""
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(repo, revision=revision, allow_patterns=allow_patterns)
    except Exception as e:                       # network / auth / disk
        raise ModelUnavailable(f"{repo}@{revision[:8]}: {type(e).__name__}: {str(e)[:200]}") from e


def dir_bytes(path: str) -> int:
    return sum(os.stat(os.path.join(dp, f)).st_size for dp, _, fs in os.walk(path, followlinks=True) for f in fs)


class FoundationForecaster(Forecaster):
    family = "foundation"
    min_history = 1
    threads = 4

    def __init__(self, name: str, repo: str, revision: str, threads: int = 4, seed: int = 42, **kw):
        self.name, self.repo, self.revision = name, repo, revision
        self.threads, self.seed = threads, seed
        self.kw = kw
        self.path = None
        self.load_seconds = None
        self.param_count = None

    def load(self):
        t = time.perf_counter()
        import torch
        torch.set_num_threads(self.threads)
        self.path = resolve_snapshot(self.repo, self.revision)
        self._load(self.path)
        self.load_seconds = time.perf_counter() - t
        return self

    def _load(self, path):
        raise NotImplementedError

    def storage_bytes(self):
        return dir_bytes(self.path) if self.path else 0

    def get_config(self):
        return {"name": self.name, "repo": self.repo, "revision": self.revision, "threads": self.threads,
                "seed": self.seed, **self.kw}


class ChronosForecaster(FoundationForecaster):
    """Amazon Chronos family via chronos-forecasting: Chronos-T5, Chronos-Bolt, Chronos-2, Chronos-3."""
    quantile_levels = QUANTILES

    def _load(self, path):
        import torch
        from chronos import BaseChronosPipeline
        self.pipe = BaseChronosPipeline.from_pretrained(path, device_map="cpu", dtype=torch.float32)
        model = getattr(self.pipe, "model", None)
        if model is not None:
            self.param_count = sum(p.numel() for p in model.parameters())

    def predict(self, batch: ContextBatch):
        import torch
        torch.manual_seed(self.seed)
        n, h = len(batch), batch.horizon
        inputs = [torch.tensor(np.asarray(c, dtype=np.float32)) for c in batch.contexts]
        extra = {"cross_learning": False} if ("chronos-2" in self.repo or "chronos-3" in self.repo) else {}
        with torch.inference_mode():
            q, _ = self.pipe.predict_quantiles(inputs, prediction_length=h, quantile_levels=list(QUANTILES), **extra)
        if isinstance(q, (list, tuple)):
            q = np.stack([np.asarray(x).reshape(h, len(QUANTILES)) for x in q])
        else:
            q = np.asarray(q)
        q = q.reshape(n, h, len(QUANTILES)).astype(float)
        quant = {lv: q[:, :, i] for i, lv in enumerate(QUANTILES)}
        return ForecastResult(point=quant[0.5].copy(), quantiles=quant)


class TimesFMForecaster(FoundationForecaster):
    """Google TimesFM 2.5 (200M) via the official ``timesfm`` package (PyTorch backend)."""
    quantile_levels = QUANTILES

    def _load(self, path):
        import timesfm
        self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(path)
        self.model.compile(timesfm.ForecastConfig(
            max_context=self.kw.get("max_context", 64), max_horizon=self.kw.get("max_horizon", 8),
            normalize_inputs=True, use_continuous_quantile_head=True, force_flip_invariance=True,
            infer_is_positive=True, fix_quantile_crossing=True))
        m = getattr(self.model, "model", None)
        if m is not None:
            self.param_count = sum(p.numel() for p in m.parameters())

    def predict(self, batch: ContextBatch):
        import torch
        h = batch.horizon
        inputs = [np.asarray(c, dtype=np.float32) for c in batch.contexts]
        with torch.inference_mode():
            point, qt = self.model.forecast(horizon=h, inputs=inputs)
        point, qt = np.asarray(point, float), np.asarray(qt, float)   # qt: (n, h, 10) = mean + q0.1..q0.9
        quant = {0.1: qt[:, :, 1], 0.5: qt[:, :, 5], 0.9: qt[:, :, 9]}
        return ForecastResult(point=point.copy(), quantiles=quant)
