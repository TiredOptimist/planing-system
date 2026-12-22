import pandas as pd
import pytest

from forecast import config, data


def make_raw(rows):
    return pd.DataFrame(rows, columns=["DateTime", "P_in", "P_out", "GPAinwork", "Tnv"]).assign(
        DateTime=lambda f: pd.to_datetime(f["DateTime"])
    )


def test_load_raw_parses_decimal_comma_and_null(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RAW_DATA_DIR", tmp_path)
    (tmp_path / "КС-00P_in_out.csv").write_text(
        "﻿ObjectID;DateTime;P_in;P_out;T_in;T_out;Tnv;T_avo;E;6p;PNA;GPAinwork;20kp;Schema1;Schema2\n"
        "1;2021-01-01 02:00:00;38,9;NULL;13;29;-9;NULL;1;0;0;2;0;21;0\n",
        encoding="utf-8",
    )

    frame = data.load_raw("КС-00")

    assert frame.loc[0, "P_in"] == 38.9
    assert pd.isna(frame.loc[0, "P_out"])
    assert frame["DateTime"].iloc[0] == pd.Timestamp("2021-01-01 02:00:00")


def test_clean_builds_regular_grid_and_fills_short_gap():
    raw = make_raw([
        ("2021-01-01 00:00", 40.0, 41.0, 1, 0),
        ("2021-01-01 06:00", 42.0, 43.0, 1, 0),
    ])

    cleaned = data.clean(raw)

    assert list(cleaned.index) == list(pd.date_range("2021-01-01", periods=4, freq="2h"))
    assert cleaned.loc["2021-01-01 02:00", "P_in"] == 40.0
    assert cleaned["is_filled"].tolist() == [False, True, True, False]


def test_clean_marks_nonpositive_pressure_as_filled():
    raw = make_raw([
        ("2021-01-01 00:00", 40.0, 41.0, 1, 0),
        ("2021-01-01 02:00", 0.0, 41.0, 1, 0),
        ("2021-01-01 04:00", 41.0, 41.5, 1, 0),
    ])

    cleaned = data.clean(raw)

    assert (cleaned[list(config.TARGETS)] > 0).all().all()
    assert cleaned["is_filled"].tolist() == [False, True, False]


def test_clean_keeps_long_gap_as_nan():
    raw = make_raw([
        ("2021-01-01 00:00", 40.0, 41.0, 1, 0),
        ("2021-01-02 00:00", 42.0, 43.0, 1, 0),
    ])

    cleaned = data.clean(raw)

    assert cleaned["P_in"].isna().sum() == 8
    assert not cleaned.loc["2021-01-01 08:00":"2021-01-01 22:00", "is_filled"].any()


def test_clean_removes_duplicates_and_sorts():
    raw = make_raw([
        ("2021-01-01 02:00", 41.0, 41.0, 1, 0),
        ("2021-01-01 00:00", 40.0, 40.0, 1, 0),
        ("2021-01-01 00:00", 99.0, 99.0, 1, 0),
    ])

    cleaned = data.clean(raw)

    assert cleaned["P_in"].tolist() == [40.0, 41.0]


@pytest.mark.parametrize("station", config.STATIONS)
def test_processed_files_are_regular_and_positive(station):
    frame = data.load_processed(station)

    assert (frame.index.to_series().diff().dropna() == pd.Timedelta(hours=config.STEP_HOURS)).all()
    assert (frame[list(config.TARGETS)].dropna() > 0).all().all()
