import joblib
import numpy as np
import pandas as pd

from forecast.config import ROOT
from forecast.hourly import MODEL, TARGETS, inputs
from scripts.round2 import DEST, EXPECTED_MODEL, digest, regime_inputs


def test_cutoffs_on_switch_days():
    assert digest(MODEL) == EXPECTED_MODEL
    frames = joblib.load(MODEL)["frames"]
    events = pd.read_csv(DEST / "events.csv", parse_dates=["date"])
    assert len(events) == 9 and events.date.nunique() == 8
    for row in events.itertuples():
        day = pd.DatetimeIndex([row.date])
        frame = frames[row.station]
        truncated = frame.loc[frame.index < row.date].copy()
        truncated.loc[row.date - pd.Timedelta(hours=1), list(TARGETS)] = np.nan
        pd.testing.assert_frame_equal(regime_inputs(frame, day), regime_inputs(truncated, day))
        for target in TARGETS:
            original = inputs(frame, target, day)
            limited = inputs(truncated, target, day)
            for x, y in zip(original, limited):
                np.testing.assert_allclose(x, y, equal_nan=True)


def test_paired_results():
    hourly = pd.read_csv(DEST / "switch_hours.csv")
    assert len(hourly) == 9 * 2 * 24
    assert not hourly.duplicated(["date", "station", "target", "hour"]).any()
    for method in ("current", "enhanced", "naive"):
        error = 100 * abs(hourly[method + "_pressure"] / hourly.actual - 1)
        daily = error.groupby([hourly.date, hourly.station, hourly.target]).transform("mean")
        np.testing.assert_allclose(daily, hourly[method], atol=1e-7)
    reference = pd.read_csv(DEST / "daily.csv")
    nov = reference[reference.period == "november"]
    assert len(nov) == 184 and nov.hours.sum() == 4416
    assert nov["mode"].ne("смена").all()


def test_integrity():
    for line in (DEST / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        checksum, path = line.split("  ", 1)
        assert digest(ROOT / path) == checksum, path

