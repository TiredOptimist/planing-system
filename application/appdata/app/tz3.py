from functools import lru_cache
from io import BytesIO
from datetime import date
import joblib
import pandas as pd
from flask import Flask, Response, render_template, request
from matplotlib.figure import Figure
from threadpoolctl import threadpool_limits
from forecast.hourly import MODEL, STATIONS, TARGETS, VALID
from forecast.daymodel import predict


@lru_cache(maxsize=1)
def bundle(version):
    return joblib.load(MODEL)


@threadpool_limits.wrap(limits=1)
def table(station, day):
    if station not in (*STATIONS, "Все"):
        raise ValueError("Необходимо выбрать станцию из списка")
    try:
        stamp = pd.Timestamp(date.fromisoformat(day))
    except (ValueError, TypeError):
        raise ValueError("Необходимо указать дату в формате ГГГГ-ММ-ДД") from None
    if stamp not in VALID:
        raise ValueError("Доступны даты с 1 по 23 ноября 2023 года")
    data = bundle(MODEL.stat().st_mtime_ns)
    return render_rows(data, station, day, stamp)


def render_rows(data, station, day, stamp):
    rows = []
    for name in STATIONS if station == "Все" else [station]:
        frame = data["frames"][name]
        result = pd.DataFrame({"КС": name, "Дата": day, "Час": [f"{h:02d}:00" for h in range(24)]})
        for target, label in zip(TARGETS, ["Вход", "Выход"]):
            values = predict(data["models"][name,target], frame, target, pd.DatetimeIndex([stamp]))
            for key, suffix in (("selected",""), ("low"," мин"), ("high"," макс")):
                result[label + suffix] = [f"{v:.3f}" for v in values[key][0]]
        rows.append(result)
    return pd.concat(rows, ignore_index=True)


def chart(rows):
    groups = list(rows.groupby("КС"))
    fig = Figure(figsize=(10, 3 * len(groups)), layout="constrained")
    for pos, (name, group) in enumerate(groups, 1):
        ax = fig.add_subplot(len(groups), 1, pos)
        for label, color in zip(["Вход", "Выход"], ["#006a72", "#ba4913"]):
            ax.plot(range(24), group[label].astype(float), color=color, label=label)
            ax.fill_between(range(24), group[label+" мин"].astype(float).to_numpy(),
                            group[label+" макс"].astype(float).to_numpy(), color=color, alpha=.13)
        ax.set(title=name, ylabel="Давление", xlabel="Час", xticks=range(0,24,2))
        ax.legend()
        ax.grid(alpha=.2)
    stream = BytesIO()
    fig.savefig(stream, format="png")
    return stream.getvalue()


def create_app():
    app = Flask(__name__)

    @app.get("/")
    @app.get("/download.csv")
    @app.get("/plot.png")
    def index():
        station = request.args.get("station", STATIONS[0])
        day = request.args.get("day", "2023-11-01")
        error = None
        rows = None
        try:
            rows = table(station, day)
        except ValueError as exc:
            error = str(exc)
        except (OSError, KeyError, EOFError):
            error = "Необходимо проверить подготовленные данные и повторить обучение по инструкции."
        if rows is not None:
            if request.path == "/download.csv":
                return Response(rows.to_csv(index=False, sep=";").encode("utf-8-sig"),
                                mimetype="text/csv", headers={"Content-Disposition":f"attachment; filename=forecast-{day}.csv"})
            if request.path == "/plot.png":
                return Response(chart(rows), mimetype="image/png")
        return render_template("tz3.html", stations=(*STATIONS, "Все"), station=station,
                               day=day, rows=rows, error=error), 400 if error else 200

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5033, threaded=False)

