"""Model interface compatibility, all-zero demand, missing data and temporal-leakage guarantees."""
import numpy as np
import pytest

from ffm.data.m5 import select_cohorts
from ffm.data.schema import ContextBatch, SeriesValidationError, TrainWindows
from ffm.data.synthetic import make_synthetic_launches
from ffm.data.windows import build_eval_windows, build_train_windows
from ffm.models.base import Forecaster, ForecastResult, clip_nonneg
from ffm.models.baselines import CategoryLifecycle, HistoricalMean, LastValue, MovingAverage, SeasonalNaive
from ffm.models.deep import LSTMPooled, NBeatsPooled
from ffm.models.ml import LightGBMLag
from ffm.models.statistical import ETS, CrostonSBA

from conftest import batch_of


def _trained(synth):
    meta, mat = synth
    tw = build_train_windows(mat, meta.cat_id, context_len=8, horizon=4, lifecycle_weeks=12)
    models = [LastValue(), HistoricalMean(), MovingAverage(4), SeasonalNaive(8), ETS(), CrostonSBA(),
              LightGBMLag(8, {"n_estimators": 20}, threads=1),
              LSTMPooled(8, 4, epochs=2, threads=1), NBeatsPooled(8, 4, epochs=2, threads=1)]
    cl = CategoryLifecycle(12).fit_matrix(mat, meta.cat_id.tolist())
    for m in models:
        if m.needs_fit:
            m.fit(tw)
    return models + [cl]


def test_every_model_follows_the_interface(synth, windows8):
    for m in _trained(synth):
        assert isinstance(m, Forecaster) and isinstance(m.name, str) and m.family
        ok, _ = m.applicable(8, 4)
        if not ok:
            continue
        r = clip_nonneg(m.predict(windows8.to_context_batch()))
        assert isinstance(r, ForecastResult)
        assert r.point.shape == (len(windows8), 4), m.name
        assert np.isfinite(r.point).all() and (r.point >= 0).all(), m.name
        assert len(r.status) == len(windows8)
        for q in r.quantiles.values():
            assert q.shape == r.point.shape


def test_horizon_dimension_follows_request(synth, windows8):
    b = windows8.to_context_batch()
    b6 = ContextBatch(b.contexts, b.ages, b.categories, 6)
    for m in (LastValue(), MovingAverage(4), ETS(), CrostonSBA()):
        assert m.predict(b6).point.shape == (len(b), 6)


def test_min_history_is_enforced_not_papered_over():
    assert not ETS().applicable(6, 4)[0] and ETS().applicable(7, 4)[0]
    ok, why = SeasonalNaive(52).applicable(8, 4)
    assert not ok and "season" in why
    assert LastValue().applicable(0, 4)[0] is False          # needs >= 1 observation
    assert CategoryLifecycle().applicable(0, 4)[0] is True   # the only zero-history model


def test_future_values_cannot_change_predictions(synth):
    """Hidden-future leakage test: change the ground truth, predictions must be bit-identical."""
    meta, mat = synth
    models = _trained(synth)
    w = build_eval_windows("C", meta.series_id, mat, meta.cat_id, origin=8, context_len=8, horizon=4)
    before = {m.name: m.predict(w.to_context_batch()).point.copy() for m in models if m.applicable(8, 4)[0]}
    w.targets[:] = 1e6 + np.random.default_rng(0).random(w.targets.shape)      # corrupt the hidden future
    mat2 = mat.copy(); mat2[:, 8:] = 123456.0                                   # ... and the source matrix
    w2 = build_eval_windows("C", meta.series_id, mat2, meta.cat_id, origin=8, context_len=8, horizon=4)
    for m in models:
        if m.name in before:
            for ww in (w, w2):
                assert np.array_equal(before[m.name], m.predict(ww.to_context_batch()).point), m.name


def test_predictions_do_not_depend_on_other_series_in_the_batch(synth, windows8):
    for m in _trained(synth):
        if not m.applicable(8, 4)[0]:
            continue
        b = windows8.to_context_batch()
        full = m.predict(b).point
        single = np.vstack([m.predict(ContextBatch(b.contexts[i:i + 1], b.ages[i:i + 1], b.categories[i:i + 1], 4)).point for i in range(5)])
        np.testing.assert_allclose(full[:5], single, rtol=1e-4, atol=1e-4, err_msg=m.name)


def test_all_zero_demand_is_handled_by_every_model(synth):
    zero = batch_of([np.zeros(8)] * 3)
    for m in _trained(synth):
        if m.applicable(8, 4)[0]:
            r = clip_nonneg(m.predict(zero))
            assert np.isfinite(r.point).all() and (r.point >= 0).all(), m.name
    r = ETS().predict(zero)
    assert r.status[0] == "ok:degenerate_zero_context" and (r.point == 0).all()      # documented processing is flagged


def test_missing_observations_are_rejected_by_default_path():
    from ffm.inference.forecast import forecast_series
    with pytest.raises(SeriesValidationError):
        forecast_series([1, 2, np.nan, 4, 5, 6, 7, 8], "last_value")
    out = forecast_series([1, 2, np.nan, 4, 5, 6, 7, 8], "last_value", missing="linear")
    assert out["imputed_points"] == 1 and out["point"] == [8.0] * 4


def test_unavailable_model_is_reported_not_substituted(tmp_path, monkeypatch):
    """A foundation model that cannot be loaded must show up as 'unavailable' - never as a stand-in."""
    import json
    import yaml
    from ffm.benchmark import runner
    from ffm.models import foundation

    def boom(*a, **k):
        raise foundation.ModelUnavailable("simulated: no network")
    monkeypatch.setattr(foundation, "resolve_snapshot", boom)
    cfg = yaml.safe_load(open("configs/smoke.yaml"))
    cfg["artifacts_dir"] = str(tmp_path / "a"); cfg["groups"]["lifecycle12"]["experiments"] = cfg["groups"]["lifecycle12"]["experiments"][1:3]
    cfg["models"] = [{"kind": "last_value"}, {"kind": "chronos", "name": "chronos_bolt_tiny", "repo": "amazon/chronos-bolt-tiny", "revision": "x"}]
    runner.run_benchmark(cfg, use_mlflow=False, log=lambda *_: None)
    units = [json.loads(p.read_text()) for p in (tmp_path / "a" / "cache").glob("*.json")]
    fm = [u for u in units if u["model"] == "chronos_bolt_tiny"]
    assert fm and all(u["status"] == "unavailable" and "simulated" in u["reason"] for u in fm)
    assert not list((tmp_path / "a" / "cache").glob("*.parquet")) or all(
        "chronos" not in __import__("pandas").read_parquet(p).model.iloc[0] for p in (tmp_path / "a" / "cache").glob("*.parquet"))


def test_cohort_split_is_chronological_with_no_overlap():
    import pandas as pd
    n = 400
    rng = np.random.default_rng(0)
    meta = pd.DataFrame({"series_id": [f"s{i}" for i in range(n)], "launch_idx": rng.integers(1, 200, n), "n_weeks": 277})
    meta["n_weeks"] = 277 - meta.launch_idx
    dev, ev = select_cohorts(meta, lifecycle_weeks=12, cutoff=100, n_dev=1000, n_eval=1000, seed=3)
    assert len(dev) and len(ev) and not set(dev) & set(ev)
    assert (meta.launch_idx.iloc[dev] + 12 <= 100).all()        # dev lifecycles finish before the cutoff
    assert (meta.launch_idx.iloc[ev] >= 100).all()              # eval products launch after it
    d2, e2 = select_cohorts(meta, lifecycle_weeks=12, cutoff=100, n_dev=1000, n_eval=20, seed=3)
    assert list(e2) == list(ev[:20])                           # deterministic and nested samples
    assert not np.array_equal(select_cohorts(meta, lifecycle_weeks=12, cutoff=100, n_dev=1000, n_eval=20, seed=4)[1], e2)
