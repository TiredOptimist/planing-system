import numpy as np
import pandas as pd
import pytest

from forecast import config, data, plots, predict
from forecast.features import MIN_HISTORY_STEPS
from forecast.predict import ForecastDataError

MAX_SECONDS = 60


@pytest.fixture(scope="module")
def frame():
    return data.load_processed("КС-19")


@pytest.fixture(autouse=True)
def fresh_model_cache():
    predict.cached_model.cache_clear()
    yield
    predict.cached_model.cache_clear()


@pytest.mark.parametrize("station", config.STATIONS)
def test_forecast_has_24_hourly_values_without_gaps(station):
    result = predict.forecast(station)

    assert len(result.hourly) == config.HORIZON_HOURS
    assert result.hourly[list(config.TARGETS)].notna().all().all()
    assert result.hourly.index[0] == result.origin + pd.Timedelta(hours=1)
    assert result.hourly.index[-1] == result.origin + pd.Timedelta(hours=config.HORIZON_HOURS)


@pytest.mark.parametrize("station", config.STATIONS)
def test_forecast_takes_far_less_than_a_minute(station):
    result = predict.forecast(station)

    assert result.elapsed_seconds < MAX_SECONDS


def test_every_second_hourly_point_is_marked_interpolated():
    result = predict.forecast("КС-15")

    assert result.hourly["is_interpolated"].tolist() == [True, False] * 12


def test_default_origin_is_last_known_observation(frame):
    assert predict.forecast("КС-19").origin == frame.index[-1]


def test_forecast_inside_test_period_reports_actuals_and_mape(frame):
    result = predict.forecast("КС-19", "2023-09-12 22:00")

    assert len(result.actual) == config.HORIZON_STEPS
    assert set(result.mape) == set(config.TARGETS)
    assert all(0 <= value < 25 for value in result.mape.values())


def test_forecast_at_end_of_data_has_no_actuals():
    result = predict.forecast("КС-19")

    assert result.actual.empty
    assert result.mape == {}


def test_forecast_does_not_use_values_after_origin(frame):
    origin = frame.index[5000]
    truncated = frame.iloc[:5001]
    poisoned = frame.copy()
    poisoned.loc[poisoned.index > origin, ["P_in", "P_out"]] = 999.0

    expected = predict.forecast_from_frame("КС-19", truncated, origin).hourly
    actual = predict.forecast_from_frame("КС-19", poisoned, origin).hourly

    pd.testing.assert_frame_equal(expected, actual)


def test_origin_is_snapped_to_the_two_hour_grid(frame):
    result = predict.forecast("КС-19", "2023-09-12 23:30")

    assert result.origin == pd.Timestamp("2023-09-12 22:00")


def test_unknown_station_raises_data_error():
    with pytest.raises(ForecastDataError, match="Неизвестная станция"):
        predict.forecast("КС-99")


def test_missing_data_file_raises_data_error(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROCESSED_DATA_DIR", tmp_path)

    with pytest.raises(ForecastDataError, match="Не найден файл"):
        predict.forecast("КС-15")


def test_missing_model_raises_data_error(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)

    with pytest.raises(ForecastDataError, match="Не найдена модель"):
        predict.forecast("КС-15")


def test_origin_outside_data_range_raises_data_error():
    with pytest.raises(ForecastDataError, match="вне диапазона"):
        predict.forecast("КС-15", "2030-01-01")


def test_origin_with_too_little_history_raises_data_error(frame):
    early = frame.index[MIN_HISTORY_STEPS - 1]

    with pytest.raises(ForecastDataError, match="Недостаточно истории"):
        predict.forecast("КС-15", early)


def test_gap_in_recent_history_raises_data_error(frame):
    gapped = frame.copy()
    gapped.iloc[4990:5001, gapped.columns.get_loc("P_in")] = np.nan

    with pytest.raises(ForecastDataError, match="пропуски"):
        predict.forecast_from_frame("КС-19", gapped, gapped.index[5000])


def test_plot_is_a_png():
    png = plots.plot_forecast(predict.forecast("КС-17", "2023-09-12 22:00"))

    assert png.startswith(b"\x89PNG")
