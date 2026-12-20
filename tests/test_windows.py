import numpy as np
import pytest

from ffm.data.schema import ContextBatch, EvalWindows
from ffm.data.windows import build_eval_windows, build_train_windows, make_window


def test_context_window_generation():
    s = np.arange(12.0)
    c, t = make_window(s, origin=8, context_len=4, horizon=4)
    assert c.tolist() == [4, 5, 6, 7] and t.tolist() == [8, 9, 10, 11]


def test_no_padding_or_invention_of_history():
    with pytest.raises(ValueError, match="exceeds available history"):
        make_window(np.arange(12.0), origin=2, context_len=4, horizon=4)
    with pytest.raises(ValueError, match="not available"):
        make_window(np.arange(10.0), origin=8, context_len=4, horizon=4)


def test_zero_history_window_is_empty_context():
    c, t = make_window(np.arange(12.0), origin=0, context_len=0, horizon=4)
    assert len(c) == 0 and t.tolist() == [0, 1, 2, 3]


def test_fixed_origin_windows_share_identical_targets(synth):
    meta, mat = synth
    ws = [build_eval_windows(f"F{c}", meta.series_id, mat, meta.cat_id, origin=8, context_len=c, horizon=4) for c in (2, 4, 8)]
    assert np.array_equal(ws[0].targets, ws[1].targets) and np.array_equal(ws[1].targets, ws[2].targets)
    assert [len(c) for c in (w.contexts[0] for w in ws)] == [2, 4, 8]


def test_ground_truth_separation(windows8):
    b = windows8.to_context_batch()
    assert isinstance(b, ContextBatch) and not hasattr(b, "targets")
    assert not any(hasattr(b, a) for a in ("targets", "y", "future"))
    b.contexts[0][:] = -999                                # mutating the batch must not touch the source
    assert windows8.contexts[0].min() >= 0
    assert windows8.targets.shape == (len(windows8), 4)


def test_forecast_horizon_dimensions(windows8):
    assert windows8.horizon == 4 and windows8.targets.shape[1] == 4 and windows8.to_context_batch().horizon == 4


def test_training_windows_stay_inside_lifecycle(synth):
    meta, mat = synth
    tw = build_train_windows(mat, meta.cat_id, context_len=4, horizon=4, lifecycle_weeks=12)
    assert tw.ages.min() == 4 and tw.ages.max() == 8          # origins 4..8 only -> targets end by week 12
    assert tw.contexts.shape[1] == 4 and tw.targets.shape[1] == 4
    # the last training target is week 11 of the product's own lifecycle, never beyond
    i = int(np.argmax(tw.ages == 8)); assert np.array_equal(tw.targets[i], mat[0][8:12])
