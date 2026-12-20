import numpy as np
import pytest

from ffm.evaluation import metrics as M


Y = np.array([[10.0, 0.0, 5.0, 5.0], [2.0, 2.0, 2.0, 2.0]])
F = np.array([[8.0, 1.0, 5.0, 9.0], [2.0, 4.0, 0.0, 2.0]])


def test_basic_metrics():
    assert M.mae(Y, F) == pytest.approx((2 + 1 + 0 + 4 + 0 + 2 + 2 + 0) / 8)
    assert M.rmse(Y, F) == pytest.approx(np.sqrt((4 + 1 + 0 + 16 + 0 + 4 + 4 + 0) / 8))
    assert M.wape(Y, F) == pytest.approx(11 / 28)
    assert M.bias(Y, F) == pytest.approx((-2 + 1 + 0 + 4 + 0 + 2 - 2 + 0) / 8)
    assert M.bias_pct(Y, F) == pytest.approx(3 / 28)
    assert M.median_abs_error(Y, F) == pytest.approx(1.5)


def test_wape_is_nan_not_zero_when_no_demand():
    assert np.isnan(M.wape(np.zeros((2, 4)), np.ones((2, 4))))


def test_horizon_errors():
    mae_h, wape_h = M.horizon_errors(Y, F)
    assert mae_h[1] == pytest.approx(1.0) and mae_h[4] == pytest.approx(2.0)
    assert wape_h[1] == pytest.approx(2 / 12)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        M.mae(np.zeros((2, 4)), np.zeros((2, 3)))


def test_pinball_and_coverage():
    y = np.array([[1.0, 5.0]]); q = np.array([[2.0, 2.0]])
    assert M.pinball(y, q, 0.9) == pytest.approx((0.1 * 1 + 0.9 * 3) / 2)
    assert M.interval_coverage(y, np.array([[0.0, 0.0]]), np.array([[2.0, 4.0]])) == 0.5
    assert M.interval_width(np.array([1.0]), np.array([4.0])) == 3.0


def test_summarize_keys_with_quantiles():
    s = M.summarize(Y, F, {0.1: F - 1, 0.5: F, 0.9: F + 1})
    for k in ("mae", "rmse", "wape", "bias", "median_ae", "mae_h1", "wape_h4", "coverage_80", "quantile_loss"):
        assert k in s
