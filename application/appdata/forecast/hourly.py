"""Почасовые данные ТЗ3. Верхняя граница каждого периода исключается."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from forecast.config import ROOT, STATIONS

SOURCE = Path(os.environ["TZ3_DATA"]) if "TZ3_DATA" in os.environ else next(
    ROOT.parent.glob("Проект создание системы планирования*"), ROOT.parent / "missing")
TEST = pd.Timestamp("2023-12-01")
START = pd.Timestamp("2021-01-01")
TRAIN_END = pd.Timestamp("2023-06-24")
VALID = pd.date_range("2023-11-01", "2023-11-23")
TARGETS = ("in", "out")
SENSORS = ("P_in", "P_out", "Tnv", "Schema1", "Schema2", "GPAinwork")
EXTERNAL = ("network_P_in", "network_Qh", "weather_T")
OUT = ROOT / "reports" / "tz3"
MODEL = ROOT / "models" / "tz3.joblib"


def read(path, end, time="DateTime", decimal=","):
    frame = pd.read_csv(path, sep=";", decimal=decimal, na_values="NULL")
    stamp = pd.to_datetime(frame.pop(time), format="ISO8601")
    if stamp.isna().any():
        raise ValueError(f"Пустая дата в {path.name}")
    frame.index = stamp
    return frame.loc[frame.index < end].sort_index()


def observed(frame, index):
    return frame.groupby(level=0).last().reindex(index, method="ffill", tolerance=pd.Timedelta(hours=5))


def network(index, end):
    rows = []
    for path in sorted((SOURCE / "ГРС").glob("*.csv")):
        raw = read(path, end)
        if "Qh" not in raw:
            continue
        data = raw[["P_in", "Qh"]].apply(pd.to_numeric, errors="coerce")
        rows.append(observed(data, index))
    if not rows:
        raise ValueError("Нет данных ГРС")
    return pd.concat(rows).groupby(level=0).median().add_prefix("network_")


def load(end=TEST):
    index = pd.date_range(START, end, freq="h", inclusive="left")
    frames = {}
    for station in STATIONS:
        raw = read(SOURCE / f"{station}P_in_out.csv", end)
        frames[station] = observed(raw[list(SENSORS)].apply(pd.to_numeric, errors="coerce"), index)
    for target in TARGETS:
        path = SOURCE / "Автоплан давление" / f"P_{target}_Plan_Fact.csv"
        facts = read(path, end, "Data", ".")
        for obj, station in enumerate(STATIONS, 1):
            values = facts.loc[facts.Object == obj, "P_Fact"]
            if values.index.has_duplicates or not values.index.equals(values.index.floor("h")):
                raise ValueError(f"Необходимо проверить часовые метки {station}")
            if values.empty or not np.isfinite(values).any():
                raise ValueError(f"Нет P_Fact для {station}")
            frames[station][target] = values.where((values > 0) & np.isfinite(values))
    return frames


def inputs(frame, target, days):
    # P_Fact за 23:00 и за 00:00 дублирует один замер почти во всей истории.
    # До подтверждения времени публикации исключаем пограничную пару.
    last = days - pd.Timedelta(hours=1)
    pressure_end = last - pd.Timedelta(hours=1)
    history = frame[target].ffill(limit=5)
    base = history.reindex(pressure_end).to_numpy()
    features = frame.loc[:, [*SENSORS, *EXTERNAL]].reindex(last).reset_index(drop=True)
    for column in ("P_in", "P_out"):
        features[column] = features[column].where(features[column] > 0)
    features["spread"] = (frame["out"] - frame["in"]).reindex(pressure_end).to_numpy()
    features["hourly"] = base
    features["weekday"] = days.day_of_week
    features["month"] = days.month
    for lag in (1, 3, 6, 12, 24, 48, 168):
        features[f"delta{lag}"] = history.shift(lag).reindex(pressure_end).to_numpy() - base
    for size in (6, 24, 168):
        features[f"mean{size}"] = history.rolling(size).mean().reindex(pressure_end).to_numpy() - base
    sequence = np.stack([history.shift(i).reindex(pressure_end).to_numpy() - base
                         for i in reversed(range(24))], axis=1)
    return features, sequence, base


def matrix(values, days):
    return np.stack([values.reindex(days + pd.Timedelta(hours=h)).to_numpy()
                     for h in range(24)], axis=1)




def weather(index, end):
    # Региональная температура по трём пунктам, без привязки к конкретной КС.
    values = []
    for city in ("Акъяр", "златоуст", "магнитогорск"):
        raw = pd.read_excel(SOURCE / "weather" / f"{city}.xlsx", usecols="B:C")
        stamps = pd.to_datetime(raw.iloc[:, 0], dayfirst=True, format="mixed")
        temp = pd.Series(pd.to_numeric(raw.iloc[:, 1], errors="coerce").to_numpy(), index=stamps)
        values.append(observed(temp[temp.index < end].dropna(), index))
    return pd.concat(values, axis=1).median(axis=1).rename("weather_T")

