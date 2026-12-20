"""Deterministic context-window generation from launch-aligned series."""
from __future__ import annotations

import numpy as np

from .schema import EvalWindows, TrainWindows


def make_window(series: np.ndarray, origin: int, context_len: int, horizon: int):
    """Split ``series`` at ``origin``: history = the ``context_len`` weeks before it,
    target = the ``horizon`` weeks starting at it. Raises if the data does not exist
    (we never pad or invent history)."""
    if context_len > origin:
        raise ValueError(f"context_len={context_len} exceeds available history at origin={origin}")
    if origin + horizon > len(series):
        raise ValueError(f"target weeks {origin}..{origin + horizon - 1} not available (len={len(series)})")
    ctx = series[origin - context_len: origin]
    tgt = series[origin: origin + horizon]
    return ctx, tgt


def build_eval_windows(name: str, ids, matrix: np.ndarray, cats, *, origin: int,
                       context_len: int, horizon: int) -> EvalWindows:
    ctxs, tgts = [], []
    for row in matrix:
        c, t = make_window(row, origin, context_len, horizon)
        ctxs.append(np.array(c, dtype=float))
        tgts.append(np.array(t, dtype=float))
    return EvalWindows(
        experiment=name, series_ids=list(ids), contexts=ctxs, targets=np.vstack(tgts),
        ages=np.full(len(ids), origin), categories=list(cats), horizon=horizon,
        context_len=context_len, origin=origin,
    )


def build_train_windows(matrix: np.ndarray, cats, *, context_len: int, horizon: int,
                        lifecycle_weeks: int, max_windows: int | None = None,
                        seed: int = 0) -> TrainWindows:
    """All rolling windows inside the first ``lifecycle_weeks`` of every development
    product. Origins run from ``context_len`` to ``lifecycle_weeks - horizon``."""
    cx, tg, ag, ct = [], [], [], []
    for row, cat in zip(matrix, cats):
        for t in range(context_len, lifecycle_weeks - horizon + 1):
            cx.append(row[t - context_len: t]); tg.append(row[t: t + horizon])
            ag.append(t); ct.append(cat)
    cx = np.asarray(cx, dtype=float).reshape(len(ag), context_len)
    tg = np.asarray(tg, dtype=float).reshape(len(ag), horizon)
    ag = np.asarray(ag)
    if max_windows is not None and len(ag) > max_windows:
        sel = np.sort(np.random.default_rng(seed).choice(len(ag), max_windows, replace=False))
        cx, tg, ag = cx[sel], tg[sel], ag[sel]
        ct = [ct[i] for i in sel]
    return TrainWindows(cx, tg, ag, ct, horizon, context_len)
