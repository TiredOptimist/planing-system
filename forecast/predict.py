import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from forecast import config, data, train
from forecast.features import MIN_HISTORY_STEPS, build_features
from forecast.metrics import mape

DEFAULT_HISTORY_DAYS = 3


class ForecastDataError(Exception):
    pass


@dataclass(frozen=True)
class ForecastResult:
    station: str
    origin: pd.Timestamp
    hourly: pd.DataFrame
    history: pd.DataFrame
    actual: pd.DataFrame
    mape: dict
    elapsed_seconds: float


@lru_cache(maxsize=None)
def cached_model(station, target):
    try:
        return train.load_model(station, target)
    except FileNotFoundError as error:
        raise ForecastDataError(f"Не найдена модель {target} для станции {station}") from error


def load_station_frame(station):
    if station not in config.STATIONS:
        raise ForecastDataError(f"Неизвестная станция: {station}")
    try:
        return data.load_processed(station)
    except FileNotFoundError as error:
        raise ForecastDataError(f"Не найден файл с историческими данными станции {station}") from error


def resolve_origin(frame, origin):
    if origin is None:
        return len(frame) - 1
    stamp = pd.Timestamp(origin).floor(f"{config.STEP_HOURS}h")
    if stamp < frame.index[0] or stamp > frame.index[-1]:
        raise ForecastDataError(
            f"Дата {stamp:%Y-%m-%d %H:%M} вне диапазона данных "
            f"({frame.index[0]:%Y-%m-%d} – {frame.index[-1]:%Y-%m-%d})"
        )
    return frame.index.get_loc(stamp)


def features_at(frame, position):
    if position < MIN_HISTORY_STEPS:
        needed_hours = MIN_HISTORY_STEPS * config.STEP_HOURS
        raise ForecastDataError(f"Недостаточно истории: до выбранной даты нужно не менее {needed_hours} часов данных")
    window = frame.iloc[position - MIN_HISTORY_STEPS: position + 1]
    row = build_features(window).iloc[[-1]]
    if not np.isfinite(row.to_numpy()).all() or not np.isfinite(window[list(config.TARGETS)].iloc[-1]).all():
        raise ForecastDataError("В истории перед выбранной датой есть пропуски, прогноз построить нельзя")
    return row


def predict_steps(station, target, features, base):
    payload = cached_model(station, target)
    return train.predict(payload["model"], features[list(payload["columns"])].to_numpy(), np.array([base]))[0]


def to_hourly(origin, anchors, steps):
    index = pd.date_range(origin, periods=config.HORIZON_STEPS + 1, freq=f"{config.STEP_HOURS}h")
    hourly_index = pd.date_range(origin, periods=config.HORIZON_HOURS + 1, freq="h")
    hourly = {}
    for target in config.TARGETS:
        series = pd.Series(np.concatenate([[anchors[target]], steps[target]]), index=index)
        hourly[target] = series.reindex(hourly_index).interpolate(method="time")
    table = pd.DataFrame(hourly).iloc[1:]
    table["is_interpolated"] = ~table.index.isin(index)
    table.index.name = "DateTime"
    return table


def forecast_from_frame(station, frame, origin=None, history_days=DEFAULT_HISTORY_DAYS):
    started = time.perf_counter()
    position = resolve_origin(frame, origin)
    features = features_at(frame, position)
    anchors = {target: float(frame[target].iloc[position]) for target in config.TARGETS}
    steps = {target: predict_steps(station, target, features, anchors[target]) for target in config.TARGETS}
    origin_stamp = frame.index[position]

    actual = frame.iloc[position + 1: position + 1 + config.HORIZON_STEPS]
    predicted = pd.DataFrame(steps, index=pd.date_range(origin_stamp, periods=config.HORIZON_STEPS + 1, freq=f"{config.STEP_HOURS}h")[1:])
    errors = {
        target: mape(actual[target], predicted.loc[actual.index, target], exclude=actual["is_filled"])
        for target in config.TARGETS
    } if len(actual) else {}

    history_steps = history_days * 24 // config.STEP_HOURS
    return ForecastResult(
        station=station,
        origin=origin_stamp,
        hourly=to_hourly(origin_stamp, anchors, steps),
        history=frame[list(config.TARGETS)].iloc[max(0, position + 1 - history_steps): position + 1],
        actual=actual[list(config.TARGETS)],
        mape=errors,
        elapsed_seconds=time.perf_counter() - started,
    )


def forecast(station, origin=None, history_days=DEFAULT_HISTORY_DAYS):
    return forecast_from_frame(station, load_station_frame(station), origin, history_days)
