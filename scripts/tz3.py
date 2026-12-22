"""Локальная подготовка, проверка и отдельная приёмка."""
import argparse
import os
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from forecast.hourly import (SOURCE, START, TEST, OUT, TARGETS, VALID, MODEL, STATIONS,
                             load, network, matrix, weather)
from forecast.daymodel import fit, predict


def prepare(end):
    frames = load(end)
    area = network(next(iter(frames.values())).index, end)
    area = area.join(weather(area.index, end))
    return {station: frame.join(area) for station, frame in frames.items()}


def feeder_totals(station, end):
    """Почасовой префикс исходных выгрузок, строго до end."""
    folder = SOURCE / "Автоплан"
    directory = pd.read_csv(folder / "Фидеры.csv", sep=";", dtype={"ID": str}).set_index("ID")
    if not directory.index.is_unique:
        raise ValueError("Повтор ID в справочнике фидеров")
    expected = pd.date_range(START, end, freq="h", inclusive="left")
    totals = {}
    columns = None
    for kind in ("План", "Факт"):
        path = folder / f"{station} {kind} по фидерам.csv"
        frame = pd.read_csv(path, sep=";", decimal=",", na_values="NULL", nrows=len(expected),
                            index_col="Data", parse_dates=["Data"])
        if not frame.index.equals(expected):
            raise ValueError(f"Неполный календарь фидеров {station}, {kind}")
        if columns is not None and set(frame.columns) != set(columns):
            raise ValueError(f"Разные наборы фидеров плана и факта {station}")
        columns = frame.columns
        if not columns.isin(directory.index).all() or not directory.loc[columns, "Name"].str.contains("СД", na=False).all():
            raise ValueError(f"Проверьте назначение фидеров {station}")
        totals[kind] = frame.sum(axis=1, min_count=len(columns))
    return pd.DataFrame(totals), list(columns)


def energy(days):
    index = pd.date_range(days[0], periods=len(days)*24, freq="h")
    result = []
    for station in STATIONS:
        totals, _ = feeder_totals(station, index[-1] + pd.Timedelta(hours=1))
        plan, fact = totals.loc[index, "План"], totals.loc[index, "Факт"]
        ok = plan.notna() & fact.notna()
        total = fact[ok].sum()
        delta = (plan[ok] - fact[ok]).abs().sum()
        result.append([station, ok.sum(), plan[ok].sum(), total, delta, 100*delta/total if total else np.nan])
    return pd.DataFrame(result, columns=["station","hours","plan","fact","absolute_error","WAPE"])


def classify_mode(state, previous):
    # Учитываем пуск или останов на границе суток и сохраняем наблюдаемые
    # переключения даже в дни с частично пропущенными показаниями.
    known = state[np.isfinite(state)]
    if (known == 0).any() and (known > 0).any():
        return "смена"
    if np.isfinite(previous) and np.isfinite(state[0]) and (previous > 0) != (state[0] > 0):
        return "смена"
    if len(known) < len(state):
        return "нет данных"
    return "работают" if state[0] > 0 else "стоят"


def evaluate(frames, models, days, folder):
    folder.mkdir(exist_ok=True, parents=True)
    daily, hourly = [], []
    for station, frame in frames.items():
        modes = matrix(frame.GPAinwork, days)
        previous = frame.GPAinwork.reindex(days - pd.Timedelta(hours=1)).to_numpy()
        for target in TARGETS:
            model = models[station, target]
            predictions = predict(model, frame, target, days)
            truth = matrix(frame[target], days)
            naive = matrix(frame[target], days - pd.Timedelta(days=1))
            predictions["naive"] = naive
            for i, day in enumerate(days):
                state = modes[i]
                group = classify_mode(state, previous[i])
                actual = truth[i]
                valid = np.isfinite(actual)
                common = valid & np.isfinite(naive[i])
                if not common.any():
                    raise ValueError(f"Нет пар для сравнения {station} {day}")
                row = dict(station=station, target=target, date=day, mode=group,
                           mode_hours=np.isfinite(state).sum(),
                           winner=model["winner"], hours=valid.sum(), pairs=common.sum())
                for name in ("naive","boost","echo","last","selected"):
                    row[name] = 100*np.mean(abs(predictions[name][i,common]/actual[common]-1))
                row["mape"] = 100*np.mean(abs(predictions["selected"][i,valid]/actual[valid]-1))
                row["mae"] = np.mean(abs(predictions["selected"][i,valid]-actual[valid]))
                row["covered"] = ((actual >= predictions["low"][i]) & (actual <= predictions["high"][i])).sum()
                row["bad"] = row["mape"] > 5
                daily.append(row)
                hourly.append(pd.DataFrame(dict(station=station, target=target,
                    time=pd.date_range(day, periods=24, freq="h"), fact=actual,
                    **{k:v[i] for k,v in predictions.items()})))
    table = pd.DataFrame(daily)
    series = table.groupby(["station","target"]).mean(numeric_only=True)
    consumption = energy(days)
    for name, data in {"daily":table, "hourly":pd.concat(hourly), "series":series.reset_index(),
            "energy":consumption, "regimes":table.groupby(["station","target","mode"]).mape.agg(["size","mean"]).reset_index()}.items():
        data.to_csv(folder / (name+".csv"), index=False, encoding="utf-8-sig")
    print(series[["naive","boost","echo","last","selected","mape","mae"]].round(3))
    print(table[["naive","boost","echo","last","selected","mape","mae","bad"]].mean())
    print("wins", (series.selected < series.naive).sum(), "coverage",table.covered.sum()/table.hours.sum())
    print(consumption)
    checks = pd.DataFrame([
        ("Средний MAPE, %", table.mape.mean(), "<=", 2),
        ("Максимальный MAPE ряда, %", series.mape.max(), "<=", 3),
        ("Доля суток выше 5 %, %", 100*table.bad.mean(), "<=", 8),
        ("Выигрыш в рядах", int((series.selected < series.naive).sum()), ">=", 6),
        ("Средний выигрыш, п.п.", table.naive.mean()-table.selected.mean(), ">", 0),
        ("Покрытие, %", 100*table.covered.sum()/table.hours.sum(), ">=", 80)
    ], columns=["Показатель","Значение","Условие","Порог"])
    checks.to_csv(folder / "checks.csv", index=False, encoding="utf-8-sig")


@threadpool_limits.wrap(limits=1)
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train","refit","validate","accept","forecast"])
    parser.add_argument("--day", type=pd.Timestamp)
    args = parser.parse_args()
    if args.action == "forecast":
        day = args.day
        if day is None or day != day.normalize() or day < VALID[0] or TEST <= day < pd.Timestamp("2024-01-01"):
            parser.error("Укажите --day ГГГГ-ММ-ДД после 31.10.2023 вне закрытого декабря")
        from app.tz3 import render_rows
        data = joblib.load(MODEL)
        data["frames"] = prepare(day)
        rows = render_rows(data, "Все", str(day.date()), day)
        OUT.mkdir(exist_ok=True, parents=True)
        rows.to_csv(OUT / f"forecast-{day.date()}.csv", index=False, sep=";", encoding="utf-8-sig")
        return
    if args.action == "accept":
        models = joblib.load(MODEL)["models"]
        frames = prepare(pd.Timestamp("2024-01-01"))
        evaluate(frames, models, pd.date_range(TEST, periods=31), OUT / "accept")
        return
    if args.action in ("train", "refit"):
        frames = prepare(TEST) if args.action == "train" else joblib.load(MODEL)["frames"]
        expected = pd.date_range(START, TEST, freq="h", inclusive="left")
        if set(frames) != set(STATIONS) or any(not f.index.equals(expected) for f in frames.values()):
            raise ValueError("Проверьте календарь снимка разработки")
        models = {}
        for station, frame in frames.items():
            for target in TARGETS:
                print(station, target, frame[target].isna().sum(), flush=True)
                models[station,target] = fit(frame, target)
        tmp = MODEL.with_suffix(".tmp")
        joblib.dump(dict(models=models, frames=frames), tmp, compress=3)
        evaluate(frames, models, VALID, OUT / "validation")
        os.replace(tmp, MODEL)
        return
    bundle = joblib.load(MODEL)
    evaluate(bundle["frames"], bundle["models"], VALID, OUT / "validation")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, TypeError) as error:
        raise SystemExit(f"Проверьте входные файлы и версию модели. {error}") from error


