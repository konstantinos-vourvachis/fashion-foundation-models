import numpy as np
import pytest

from ffm.data.schema import SeriesValidationError, handle_missing, validate_series


def test_valid_series_passes():
    assert validate_series([1, 2, 3]).dtype == float


@pytest.mark.parametrize("bad,msg", [([[1, 2], [3, 4]], "1-D"), ([1, np.nan], "NaN"), ([1, np.inf], "inf"), ([1, -2], "negative")])
def test_invalid_series_rejected(bad, msg):
    with pytest.raises(SeriesValidationError, match=msg):
        validate_series(bad)


def test_min_length():
    with pytest.raises(SeriesValidationError):
        validate_series([1.0], min_length=2)


def test_missing_policy_error_is_default():
    with pytest.raises(SeriesValidationError):
        handle_missing([1, np.nan, 3])


def test_missing_policies_are_explicit_and_counted():
    x = [np.nan, np.nan, 2.0, np.nan, 4.0]
    with pytest.raises(SeriesValidationError):            # interior NaN is not silently dropped
        handle_missing(x, "drop_leading")
    z, n = handle_missing(x, "zero"); assert z.tolist() == [2.0, 0.0, 4.0] and n == 1
    l, n = handle_missing(x, "linear"); assert l.tolist() == [2.0, 3.0, 4.0] and n == 1
    d, n = handle_missing([np.nan, 1.0, 2.0], "drop_leading"); assert d.tolist() == [1.0, 2.0] and n == 0


def test_all_missing_is_an_error():
    with pytest.raises(SeriesValidationError):
        handle_missing([np.nan, np.nan], "zero")
