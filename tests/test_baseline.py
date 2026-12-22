import numpy as np
import pandas as pd

from forecast import config
from forecast.baseline import seasonal_naive
from forecast.evaluate import horizon_offsets, score, evaluation_origins
from forecast.split import chronological_split


def test_split_is_chronological_and_covers_series():
    bounds = chronological_split(1000)

    assert 0 < bounds.validation_start < bounds.test_start < bounds.size
    assert bounds.test_start == 800


def test_seasonal_naive_repeats_previous_day():
    values = np.arange(100, dtype=float)

    prediction = seasonal_naive(values, np.array([50]))

    assert prediction[0].tolist() == list(range(39, 51))


def test_seasonal_naive_uses_no_values_after_origin():
    values = np.arange(100, dtype=float)
    origin = np.array([50])
    truncated = values.copy()
    truncated[51:] = np.nan

    assert np.array_equal(seasonal_naive(values, origin), seasonal_naive(truncated, origin))


def test_perfect_prediction_has_zero_mape_and_skips_filled_points():
    values = np.linspace(40, 50, 200)
    frame = pd.DataFrame({"P_in": values, "is_filled": False})
    frame.loc[150, "is_filled"] = True
    bounds = chronological_split(len(frame))
    origins = evaluation_origins(bounds)
    perfect = values[origins[:, None] + horizon_offsets()[None, :]]
    perfect[perfect == values[150]] = 999

    result = score(frame, "P_in", perfect, origins)

    assert result["mape"] == 0.0
    assert len(result["per_horizon"]) == config.HORIZON_STEPS
