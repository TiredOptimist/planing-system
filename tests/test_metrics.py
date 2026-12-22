import numpy as np
import pytest

from forecast.metrics import mape


def test_mape_on_hand_computed_example():
    assert mape([100, 200], [110, 180]) == pytest.approx(10.0)


def test_mape_ignores_nonpositive_actuals():
    assert mape([0, 100], [5, 110]) == pytest.approx(10.0)


def test_mape_ignores_nan_values():
    assert mape([np.nan, 100, 100], [1, np.nan, 90]) == pytest.approx(10.0)


def test_mape_ignores_excluded_points():
    assert mape([100, 100], [150, 110], exclude=[True, False]) == pytest.approx(10.0)


def test_mape_is_nan_without_valid_points():
    assert np.isnan(mape([0, 0], [1, 1]))
