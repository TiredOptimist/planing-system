"""Диагностика на сохранённом снимке разработки и префиксе истории фидеров."""
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from forecast.daymodel import predict
from forecast.hourly import MODEL, OUT, START, TEST, TARGETS, STATIONS, VALID, matrix
from scripts.tz3 import classify_mode, feeder_totals


def regime_errors(station, frame, models, days):
    states = matrix(frame.GPAinwork, days)
    previous = frame.GPAinwork.reindex(days - pd.Timedelta(hours=1)).to_numpy()
    modes = [classify_mode(row, prev) for row, prev in zip(states, previous)]
    for target in TARGETS:
        model = models[station, target]
        result = predict(model, frame, target, days)
        fact = matrix(frame[target], days)
        naive = matrix(frame[target], days - pd.Timedelta(days=1))
        valid = np.isfinite(fact) & np.isfinite(naive)
        errors = {}
        for method, forecast in (("selected", result["selected"]), ("naive", naive)):
            errors[method] = 100 * np.nanmean(np.where(valid, abs(forecast / fact - 1), np.nan), axis=1)
        yield pd.DataFrame(dict(station=station, target=target, date=days, mode=modes,
                                hours=valid.sum(axis=1), **errors))


def feeders(station, frame):
    totals, ids = feeder_totals(station, TEST)
    actual = totals["Факт"]
    known = actual.notna() & frame.GPAinwork.notna()
    matches = (actual[known] > 0) == (frame.GPAinwork[known] > 0)
    nov = totals.loc[VALID[0]:VALID[-1]+pd.Timedelta(hours=23)]
    paired = totals.dropna()
    volume = paired["Факт"].sum()
    delta = (paired["План"] - paired["Факт"]).abs().sum()
    return dict(station=station, ids=" ".join(ids), active_hours=(actual > 0).sum(),
                WAPE=100 * delta / volume if volume else np.nan,
                missing=actual.isna().sum(), last_positive=actual[actual > 0].last_valid_index(),
                joint_hours=len(matches), equal_state=matches.sum(),
                nov_zeros=nov["Факт"].eq(0).sum(), nov_missing=nov["Факт"].isna().sum(),
                nov_gpa_missing=frame.GPAinwork.loc[nov.index].isna().sum())


@threadpool_limits.wrap(limits=1)
def main():
    data = joblib.load(MODEL)
    frames = data["frames"]
    expected = pd.date_range(START, TEST, freq="h", inclusive="left")
    if set(frames) != set(STATIONS) or any(not f.index.equals(expected) for f in frames.values()):
        raise ValueError("Нарушена граница снимка разработки")
    folder = OUT / "audit"
    folder.mkdir(exist_ok=True)
    metadata = []
    summaries = []
    days = pd.date_range("2023-07-01", "2023-10-24")
    for station, frame in frames.items():
        summaries.extend(regime_errors(station, frame, data["models"], days))
        summaries.extend(regime_errors(station, frame, data["models"], VALID))
        for target in TARGETS:
            valid = frame[target].dropna()
            midnight = valid[valid.index.hour == 0]
            prev = valid.shift(freq="h").reindex(midnight.index)
            aligned = valid[(valid.index.hour % 2 == 0) & (valid.index.hour != 0)]
            differences = {other: (aligned-f["P_"+target].reindex(aligned.index)).abs().mean()
                           for other, f in frames.items()}
            metadata.append(dict(station=station, target=target, missing=len(frame)-len(valid),
                                 boundary_pairs=prev.count(), repeats=(prev == midnight).sum(),
                                 **differences))
    regimes = pd.concat(summaries, ignore_index=True)
    regimes.insert(0, "period", np.where(regimes.date < VALID[0], "development", "validation"))
    overview = regimes.groupby(["period", "mode"]).agg(
        series_days=("date","size"), mean_mape=("selected","mean"), naive=("naive","mean"),
        over_five=("selected", lambda x: (x > 5).sum()))
    electricity = pd.DataFrame([feeders(s, f) for s, f in frames.items()])
    ids = electricity.ids.str.split().explode()
    if ids.duplicated().any():
        raise ValueError("Повторное использование фидера на разных станциях")
    for name, result in (("pressure", pd.DataFrame(metadata)), ("feeders", electricity),
                         ("modes", overview.reset_index()), ("by_day", regimes)):
        result.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(overview)
    print(regimes[regimes["mode"] == "смена"].to_string(index=False))
    print(electricity.to_string(index=False))
    print(pd.DataFrame(metadata).to_string(index=False))


if __name__ == "__main__":
    main()
