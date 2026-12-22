import csv
import io
import re
import time
import numpy as np
import pandas as pd
import pytest
from app.tz3 import bundle, create_app, table
from forecast.hourly import MODEL, TEST, VALID, OUT, STATIONS, TARGETS, inputs
from forecast.daymodel import predict
from scripts.tz3 import classify_mode, feeder_totals


def test_cutoff_and_future():
    data = bundle(MODEL.stat().st_mtime_ns)
    for station in STATIONS:
        frame = data["frames"][station]
        assert frame.index.max() < TEST and frame.index.is_unique
        assert frame.index.equals(pd.date_range("2021-01-01", TEST, inclusive="left", freq="h"))
        for target in TARGETS:
            day = VALID[9:10]
            before = inputs(frame, target, day)
            altered = frame.copy().astype(float)
            altered.loc[day[0]:] = 900
            altered.loc[day[0] - pd.Timedelta(hours=1), list(TARGETS)] = 999
            altered["P_Plan"] = 100
            altered["feeder_fact"] = 100
            after = inputs(altered, target, day)
            for x, y in zip(before, after):
                np.testing.assert_allclose(x, y, equal_nan=True)
            altered.loc[:day[0], target] = np.nan
            with pytest.raises(ValueError):
                predict(data["models"][station,target], altered, target, day)


def test_midnight_and_partial_switches():
    assert classify_mode(np.ones(24), 0) == "смена"
    assert classify_mode(np.array([np.nan, 0, 1]), 0) == "смена"
    assert classify_mode(np.array([np.nan, 0, 0]), 0) == "нет данных"
    assert classify_mode(np.array([1, 2, 1]), 1) == "работают"


def test_feeder_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.tz3.SOURCE", tmp_path)
    folder = tmp_path / "Автоплан"
    folder.mkdir()
    (folder / "Фидеры.csv").write_text("ID;Name\n1;СД1\n2;СД2\n", encoding="utf-8")
    for kind, number in (("План", 1), ("Факт", 2)):
        (folder / f"КС-15 {kind} по фидерам.csv").write_text(
            f"Data;{number}\n2021-01-01 00:00:00;0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Разные наборы"):
        feeder_totals("КС-15", pd.Timestamp("2021-01-01 01:00"))


def test_validation_baseline_and_interval():
    data = bundle(MODEL.stat().st_mtime_ns)
    rows = pd.read_csv(OUT / "validation" / "hourly.csv", parse_dates=["time"])
    for (station, target), block in rows.groupby(["station", "target"]):
        frame = data["frames"][station]
        expected = frame[target].reindex(block.time - pd.Timedelta(days=1))
        np.testing.assert_allclose(block.naive, expected)
        np.testing.assert_allclose(block.fact, frame[target].reindex(block.time))
        assert (block.low <= block.selected).all() and (block.selected <= block.high).all()
        model = data["models"][station,target]
        calibration = pd.date_range("2023-09-01", "2023-10-24")
        forecasts = predict(model, frame, target, calibration)["selected"]
        actual = frame.loc["2023-09-01":"2023-10-24", target].to_numpy().reshape(-1, 24)
        widths = np.nanquantile(abs(actual - forecasts), 0.9, axis=0, method="higher")
        np.testing.assert_allclose(model["width"], widths)
        np.testing.assert_allclose((block.high - block.low) / 2, np.tile(widths, len(VALID)))


def test_web():
    client = create_app().test_client()
    for station in (*STATIONS, "Все"):
        params = dict(station=station, day="2023-11-12")
        html = client.get("/", query_string=params).get_data(as_text=True)
        rows = re.findall("<tr>(.*?)</tr>",html)[1:]
        values = [re.findall("<td>(.*?)</td>", row) for row in rows]
        result = client.get("/download.csv", query_string=params)
        downloaded = list(csv.reader(io.StringIO(result.data.decode("utf-8-sig")), delimiter=";"))
        assert len(values) == (96 if station == "Все" else 24)
        assert values == downloaded[1:]
        assert values[0][2] == "00:00" and values[-1][2] == "23:00"
        assert client.get("/plot.png", query_string=params).data.startswith(b"\x89PNG")
    for args in ({"station":"bad"}, {"day":"2023-11-31"}, {"day":"2023-12-01"}):
        response = client.get("/download.csv", query_string=args)
        assert response.status_code == 400 and b"<table" not in response.data


def test_speed_and_parity():
    actual = pd.read_csv(OUT / "validation" / "hourly.csv", parse_dates=["time"])
    assert len(actual) == 23*24*8
    for day in ("2023-11-02", "2023-11-11", "2023-11-22"):
        for name in (*STATIONS, "Все"):
            bundle.cache_clear()
            start = time.perf_counter()
            result = table(name, day)
            elapsed = time.perf_counter() - start
            print(day, name, round(elapsed, 4))
            assert elapsed < (60 if name == "Все" else 10)
            for station, group in result.groupby("КС"):
                for target, label in zip(TARGETS, ["Вход", "Выход"]):
                    subset = actual[(actual.station == station) & (actual.time.dt.normalize() == day)
                                    & (actual.target == target)]
                    np.testing.assert_allclose(group[label].astype(float), subset.selected, atol=.00051)



def test_local_server():
    from threading import Thread
    from urllib.request import build_opener, ProxyHandler
    from werkzeug.serving import make_server

    server = make_server("127.0.0.1", 0, create_app())
    thread = Thread(target=server.serve_forever)
    thread.start()
    try:
        local = build_opener(ProxyHandler({}))
        with local.open(f"http://127.0.0.1:{server.server_port}/", timeout=15) as page:
            assert page.status == 200 and page.read().count(b"<td>") == 24*9
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
