from urllib.parse import urlencode

import pandas as pd
from flask import Flask, Response, render_template, request
from werkzeug.exceptions import HTTPException

from forecast import config, plots, predict
from forecast.predict import ForecastDataError
from forecast.split import chronological_split

UNEXPECTED_ERROR_MESSAGE = "Внутренняя ошибка приложения. Подробности записаны в журнал сервера."


def parse_origin(raw):
    if not raw:
        return None
    try:
        return pd.Timestamp(raw)
    except ValueError as error:
        raise ForecastDataError("Некорректная дата прогноза") from error


def run_forecast(args):
    station = args.get("station", "")
    return predict.forecast(station, parse_origin(args.get("origin", "")))


def selectable_range():
    try:
        frame = predict.load_station_frame(config.STATIONS[0])
    except ForecastDataError:
        return None
    bounds = chronological_split(len(frame))
    return frame.index[bounds.test_start], frame.index[-1]


def table_rows(result):
    rows = []
    for stamp, row in result.hourly.iterrows():
        measured = result.actual.loc[stamp] if stamp in result.actual.index else None
        rows.append({
            "time": stamp,
            "p_in": row["P_in"],
            "p_out": row["P_out"],
            "interpolated": bool(row["is_interpolated"]),
            "actual_in": None if measured is None else measured["P_in"],
            "actual_out": None if measured is None else measured["P_out"],
        })
    return rows


def create_app():
    app = Flask(__name__)

    def render_page(status=200, **context):
        page = {
            "stations": config.STATIONS,
            "station": request.args.get("station", ""),
            "origin": request.args.get("origin", ""),
            "bounds": selectable_range(),
            **context,
        }
        return render_template("index.html", **page), status

    @app.get("/")
    def index():
        if not request.args.get("station"):
            return render_page()
        try:
            result = run_forecast(request.args)
        except ForecastDataError as error:
            return render_page(error=str(error))
        plot_query = urlencode({"station": result.station, "origin": request.args.get("origin", "")})
        return render_page(result=result, rows=table_rows(result), plot_query=plot_query)

    @app.get("/plot.png")
    def plot():
        try:
            result = run_forecast(request.args)
        except ForecastDataError as error:
            return Response(str(error), status=400, mimetype="text/plain")
        return Response(plots.plot_forecast(result), mimetype="image/png")

    @app.errorhandler(Exception)
    def unexpected(error):
        if isinstance(error, HTTPException):
            return error
        app.logger.exception("Unhandled error")
        return render_page(status=500, error=UNEXPECTED_ERROR_MESSAGE)

    return app
