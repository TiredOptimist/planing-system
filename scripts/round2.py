"""Сравнение на снимке разработки. Рабочая модель открывается только для чтения."""
import hashlib
import json
import platform

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from forecast.config import ROOT
from forecast.daymodel import expand, predict, reservoir
from forecast.hourly import (MODEL, OUT, START, TEST, TRAIN_END, VALID, STATIONS,
                             TARGETS, inputs, matrix)
from scripts.tz3 import classify_mode

DEST = OUT / "round2"
TRAIN = pd.date_range("2021-01-09", TRAIN_END, inclusive="left")
DEV = pd.date_range("2023-07-01", "2023-10-24")
DAYS = DEV.append(VALID)
CALIBRATION = (DAYS >= "2023-09-01") & (DAYS <= "2023-10-24")
METHODS = ("current", "enhanced", "naive")
EXPECTED_MODEL = "6b23d5f4a57c7361d1f2c2ecaf4df7823c6d4c5bccbf929a12101c047af038c5"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def regime_inputs(frame, days):
    # Давление и состояние оборудования на общей границе 22:00.
    end = days - pd.Timedelta(hours=2)
    gpa = frame.GPAinwork
    running = gpa.gt(0).astype(float).where(gpa.notna())
    spread = frame["out"] - frame["in"]
    indicators = {
        "running_24": running.rolling(24).mean(),
        "running_72": running.rolling(72).mean(),
        "changes_72": running.diff().abs().rolling(72).sum(),
        "gpa_delta_6": gpa.diff(6),
        "spread_delta_6": spread.diff(6),
        "spread_delta_24": spread.diff(24),
        "spread_std_24": spread.rolling(24).std(),
        "qh_delta_6": frame.network_Qh.diff(6),
    }
    return pd.DataFrame(indicators).reindex(end).reset_index(drop=True)


def enhanced_forecast(frame, target, model, extra):
    # Одна проверка расширенного набора с тем же семейством и настройками.
    days = TRAIN.append(DAYS)
    original, sequence, base = inputs(frame, target, days)
    features = original.join(extra)
    y = matrix(frame[target], TRAIN)
    n = len(TRAIN)
    keep = np.isfinite(y).all(axis=1) & np.isfinite(base[:n])
    fit_rows = features.iloc[:n].loc[keep]
    cols = fit_rows.columns[fit_rows.isna().mean() <= 0.5]
    median = fit_rows[cols].median()
    scale = StandardScaler().fit(fit_rows[cols].fillna(median))
    x = scale.transform(features[cols].fillna(median))
    residual = y[keep] - base[:n][keep, None]
    estimator = clone(model[model["winner"]])
    if model["winner"] == "echo":
        x = np.column_stack((x, reservoir(sequence)))
        estimator.fit(x[:n][keep], residual)
        delta = estimator.predict(x[n:])
    else:
        estimator.fit(expand(x[:n][keep]), residual.ravel())
        delta = estimator.predict(expand(x[n:])).reshape(-1, 24)
    return delta + base[n:, None], list(cols), int(keep.sum())


def describe_day(frame, day, state, previous):
    transitions = np.flatnonzero(np.diff(np.r_[previous, state] > 0))
    changes = [f"{h:02d}:00={int(state[h])}" for h in transitions]
    t = day - pd.Timedelta(hours=2)
    first = frame.loc[t, "out"] - frame.loc[t, "in"]
    return dict(previous=previous, changes=" ".join(changes), spread_22=first,
                running_hours=int((state > 0).sum()))


def evaluate(station, frame, models, settings):
    extra = regime_inputs(frame, TRAIN.append(DAYS))
    states = matrix(frame.GPAinwork, DAYS)
    previous = frame.GPAinwork.reindex(DAYS - pd.Timedelta(hours=1)).to_numpy()
    rows, events = [], []
    for target in TARGETS:
        model = models[station, target]
        current = predict(model, frame, target, DAYS)
        enriched, cols, count = enhanced_forecast(frame, target, model, extra)
        settings[f"{station}/{target}"] = dict(
            winner=model["winner"], train_days=count, features=list(model["columns"]),
            enhanced_features=cols, parameters=model[model["winner"]].get_params())
        fact = matrix(frame[target], DAYS)
        predictions = {
            "current": current["selected"],
            "enhanced": enriched,
            "naive": matrix(frame[target], DAYS - pd.Timedelta(days=1)),
        }
        widths = {}
        for name, values in predictions.items():
            error = abs(fact[CALIBRATION] - values[CALIBRATION])
            widths[name] = np.nanquantile(error, .90, axis=0, method="higher")
            if name != "naive" and not np.isfinite(values).all():
                raise ValueError(f"Прогноз неполон: {station} {target}")
        np.testing.assert_allclose(widths["current"], model["width"])
        settings[f"{station}/{target}"]["half_widths"] = {k:v.tolist() for k,v in widths.items()}
        for i, day in enumerate(DAYS):
            mode = classify_mode(states[i], previous[i])
            common = np.isfinite(fact[i]) & np.isfinite(predictions["naive"][i])
            if not common.any():
                raise ValueError("Нет общих часов")
            row = dict(period="development" if day in DEV else "november",
                       station=station, date=day, target=target, mode=mode, hours=int(common.sum()))
            for name, forecasts in predictions.items():
                absolute = abs(forecasts[i] - fact[i])
                row[name] = np.mean(absolute[common] / fact[i, common]) * 100
                row[name + "_hits"] = int((absolute[common] <= widths[name][common]).sum())
                row[name + "_width_sum"] = 2 * widths[name][common].sum()
            rows.append(row)
            if mode == "смена":
                info = describe_day(frame, day, states[i], previous[i])
                for h in range(24):
                    events.append(dict(**row, **info, hour=h, gpa=states[i,h], actual=fact[i,h],
                                       **{k+"_pressure": v[i,h] for k,v in predictions.items()}))
    return rows, events


def summarize(table, keys):
    rows = []
    for labels, block in table.groupby(keys):
        if not isinstance(labels, tuple):
            labels = (labels,)
        count = block.hours.sum()
        for method in METHODS:
            rows.append(dict(zip(keys, labels), method=method, series_days=len(block), hours=count,
                             mape=block[method].mean(), over5=(block[method] > 5).sum(),
                             coverage=100*block[method+"_hits"].sum()/count,
                             mean_width=block[method+"_width_sum"].sum()/count))
    return pd.DataFrame(rows)


def verify(table):
    prior = pd.read_csv(OUT / "audit/by_day.csv", parse_dates=["date"])
    keys = ["station", "date", "target", "mode", "hours"]
    matched = table.merge(prior, on=keys, validate="one_to_one", suffixes=("", "_ref"))
    if len(matched) != len(prior) or len(matched) != len(table):
        raise ValueError("Даты или маски изменились")
    np.testing.assert_allclose(matched.current, matched.selected)
    np.testing.assert_allclose(matched.naive, matched.naive_ref)
    november = table[table.period == "november"]
    original = pd.read_csv(OUT / "validation/daily.csv", parse_dates=["date"])
    compared = november.merge(original, on=keys, validate="one_to_one")
    assert len(compared) == 184
    np.testing.assert_array_equal(compared.current_hits, compared.covered)


@threadpool_limits.wrap(limits=1)
def main():
    if digest(MODEL) != EXPECTED_MODEL:
        raise ValueError("Снимок первого раунда изменился")
    bundle = joblib.load(MODEL)
    calendar = pd.date_range(START, TEST, freq="h", inclusive="left")
    settings, rows, events = {}, [], []
    for station in STATIONS:
        frame = bundle["frames"][station]
        if not frame.index.equals(calendar):
            raise ValueError("Нарушена граница разработки")
        scores, details = evaluate(station, frame, bundle["models"], settings)
        rows.extend(scores)
        events.extend(details)
    table = pd.DataFrame(rows)
    verify(table)
    switches = table[table["mode"] == "смена"]
    events_table = pd.DataFrame(events)
    # Состояние после выпуска доступно только при разборе ошибок.
    events_table["mode_differs"] = (events_table.gpa > 0) != (events_table.previous > 0)
    for method in METHODS:
        events_table[method + "_ape"] = 100 * abs(
            events_table[method + "_pressure"] / events_table.actual - 1)
    by_state = events_table.groupby("mode_differs", as_index=False).agg(
        hours=("hour", "size"), current=("current_ape", "mean"),
        enhanced=("enhanced_ape", "mean"), naive=("naive_ape", "mean"),
        error_sum=("current_ape", "sum"))
    by_state["error_share"] = by_state.error_sum / by_state.error_sum.sum()
    event_means = events_table.groupby(["date","station","changes"], as_index=False).agg(
        previous=("previous","first"), running_hours=("running_hours","first"),
        spread_22=("spread_22","first"), current=("current","mean"),
        enhanced=("enhanced","mean"), naive=("naive","mean"))
    event_means["gain_pp"] = event_means.current - event_means.enhanced
    event_means["gain_without_event_pp"] = (
        (event_means.gain_pp.sum() - event_means.gain_pp) / (len(event_means) - 1))
    reports = {
        "daily": table,
        "switch_hours": events_table,
        "events": event_means,
        "state_change": by_state,
        "periods": summarize(table, ["period"]),
        "modes": summarize(table, ["period","mode"]),
        "series": summarize(table, ["period","station","target"]),
        "switch_series": summarize(switches, ["station","target"]),
    }
    DEST.mkdir(exist_ok=True, parents=True)
    for name, data in reports.items():
        data.to_csv(DEST / f"{name}.csv", encoding="utf-8-sig", index=False, float_format="%.9f")
    context = dict(python=platform.python_version(), training=[str(TRAIN[0]),str(TRAIN[-1])],
                   snapshot_sha256=EXPECTED_MODEL, reservoir=dict(seed=42, units=32, radius=0.85),
                   imputation="training median", scaler="StandardScaler", max_missing_fraction=0.5,
                   history_ffill_limit=5, features_cutoff_hour=23, enhanced_cutoff_hour=22,
                   selection=["2023-07-01","2023-08-24"], calibration=["2023-09-01","2023-10-24"],
                   validation=[str(VALID[0]),str(VALID[-1])], pressure_hour=22,
                   interval=0.90, quantile_method="higher", series=settings)
    (DEST / "settings.json").write_text(json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8")
    files = [MODEL, ROOT/"requirements.txt", ROOT/"forecast/config.py", ROOT/"forecast/hourly.py",
             ROOT/"forecast/daymodel.py", ROOT/"scripts/tz3.py", ROOT/"scripts/audit_tz3.py",
             ROOT/"scripts/round2.py", ROOT/"app/tz3.py", ROOT/"app/templates/tz3.html",
             ROOT/"tests/test_round2.py", ROOT/"tests/test_tz3.py",
             OUT/"audit/by_day.csv", OUT/"audit/feeders.csv", OUT/"validation/daily.csv",
             OUT/"validation/hourly.csv", DEST/"settings.json", *[DEST/f"{name}.csv" for name in reports]]
    (DEST / "SHA256SUMS").write_text("".join(
        f"{digest(path)}  {path.relative_to(ROOT).as_posix()}\n" for path in files), encoding="utf-8")
    print(reports["periods"].to_string(index=False))
    print(reports["modes"].to_string(index=False))


if __name__ == "__main__":
    main()
