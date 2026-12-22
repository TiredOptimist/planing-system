"""Локальный прогноз по загруженной истории. Файлы остаются в памяти процесса."""
from source_folder import assemble
from werkzeug.datastructures import FileStorage
import base64, secrets
from matplotlib.figure import Figure
import csv
import hashlib
import io
import sys
import webbrowser
from datetime import date
from live_input import single, workbook, combine, join, dates

import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, render_template, abort
from threadpoolctl import threadpool_limits
from werkzeug.serving import make_server

from app.tz3 import chart, render_rows
from forecast.hourly import MODEL, STATIONS, TARGETS, SENSORS, EXTERNAL, observed

CHECKSUM = "6b23d5f4a57c7361d1f2c2ecaf4df7823c6d4c5bccbf929a12101c047af038c5"
H = pd.Timedelta(hours=1)
FACT = [f"P_{t}_Plan_Fact.csv" for t in TARGETS]
KS = [f"{s}P_in_out.csv" for s in STATIONS]
EXTRA = "external.csv"


def models():
    raw = MODEL.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CHECKSUM:
        raise ValueError("Нарушена контрольная сумма модели")
    return joblib.load(io.BytesIO(raw))["models"]


def read(file, time, columns, obj=None):
    name = file.filename
    try:
        stream = io.TextIOWrapper(file.stream, encoding="utf-8-sig", newline="")
        reader = csv.reader(stream, delimiter=";", strict=True)
        header = next(reader, [])
        if len(set(header)) != len(header) or not set([time, *columns]) <= set(header):
            raise ValueError(f"{name}. Необходимо проверить заголовок и разделитель. Нужны {time}, {', '.join(columns)}")
        rows = []
        for i, row in enumerate(reader, 2):
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"{name}. Неверное число полей в строке {i}")
            rows.append(row)
        f = pd.DataFrame(rows, columns=header)
        stamp = pd.to_datetime(f[time], format="ISO8601", errors="coerce", utc=False)
    except (UnicodeError, csv.Error, pd.errors.ParserError):
        raise ValueError(f"{name}. Необходимо проверить кодировку UTF-8 и формат CSV") from None
    if f.empty or stamp.isna().any() or stamp.dt.tz is not None or not stamp.equals(stamp.dt.floor("h")):
        raise ValueError(f"{name}. Нужны местные даты с целым часом без часового пояса")
    if obj and "ObjectID" in f and not f.ObjectID.eq(str(obj)).all():
        raise ValueError(f"{name}. Ожидался ObjectID {obj}")
    nums = {}
    for c in columns:
        x = f[c].str.strip().replace(["", "NULL"], pd.NA)
        y = pd.to_numeric(x.str.replace(",", ".", regex=False), errors="coerce").astype(float)
        if (x.notna() & ~np.isfinite(y)).any():
            raise ValueError(f"{name}. Необходимо проверить числа в {c}")
        nums[c] = y.to_numpy()
    return pd.DataFrame(nums, index=pd.DatetimeIndex(stamp)).sort_index()


def parse(files):
    by_name = {f.filename: f for f in files}
    if len(files) != len(by_name):
        raise ValueError("Каждый файл необходимо выбрать один раз")
    missing = set(FACT + KS) - by_name.keys()
    if missing:
        raise ValueError("Необходимо добавить " + ", ".join(sorted(missing)))
    if by_name.keys() - set(FACT + KS + [EXTRA]):
        raise ValueError("Допускаются только файлы из списка")
    facts, sensors = {}, {}
    for name, target in zip(FACT, TARGETS):
        f = read(by_name[name], "Data", ["Object", "P_Fact"])
        if not f.Object.isin(range(1, 5)).all():
            raise ValueError(f"{name}. Object должен быть от 1 до 4")
        for i, s in enumerate(STATIONS, 1):
            v = f.loc[f.Object == i, "P_Fact"]
            if v.empty or v.index.has_duplicates:
                raise ValueError(f"{name}. {s}. Нет ряда или повторяется час")
            facts[s, target] = v.where(v > 0)
    for s, name, obj in zip(STATIONS, KS, [2010, 6010, 7010, 9010]):
        f = read(by_name[name], "DateTime", SENSORS, obj)
        if f.index.has_duplicates:
            raise ValueError(f"{name}. Повторяется час")
        sensors[s] = f
    ext = read(by_name[EXTRA], "DateTime", EXTERNAL) if EXTRA in by_name else None
    if ext is not None and ext.index.has_duplicates:
        raise ValueError("external.csv. Повторяется час")
    return facts, sensors, ext


def load_files(files, station, same):
    # При выборе папки браузер может отправить путь относительно её родителя.
    for item in files:
        item.filename = (item.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
        if not item.filename:
            raise ValueError("Необходимо выбрать файлы с непустыми именами")
    if len(files)==1:
        file = files[0]
        if file.filename.lower().endswith(".xlsx"):
            files = workbook(file, KS+FACT+[EXTRA])
        elif file.filename.lower().endswith(".csv"):
            return single(file, station, same)
    elif all(f.filename.lower().endswith(".csv") for f in files) and not any(
            f.filename in FACT+KS+[EXTRA] for f in files):
        parts = [single(f,station,same) for f in files]
        return combine([data for data,copy in parts]),any(copy for data,copy in parts)
    facts, sensors, ext = parse(files)
    return (facts,sensors,{s: (ext if ext is not None else pd.DataFrame(
        columns=EXTERNAL,index=pd.DatetimeIndex([]),dtype=float)) for s in sensors}), False


def prepare(data, day):
    facts, sensors, ext = data
    cut = day - 2*H
    idx = pd.date_range(cut - 168*H, day-H, freq="h")
    frames, notes = {}, []
    for s in sensors:
        # Измерения КС берём только до выпуска. Для P_Fact исключаем и 23:00.
        raw = sensors[s].loc[:day-H]
        if raw.empty or day-H-raw.index[-1] > 5*H:
            raise ValueError(f"{s}. Нужна телеметрия за 18:00–23:00 накануне")
        f = observed(raw, idx)
        last = f.iloc[-1]
        if not (last.P_in > 0 and last.P_out > 0 and last.GPAinwork >= 0 and last.GPAinwork.is_integer()):
            raise ValueError(f"{s}. Необходимо проверить последнее давление и число работающих ГПА")
        for t in TARGETS:
            v = facts[s,t].reindex(idx[:-1])
            if v.ffill(limit=5).isna().any():
                raise ValueError(f"{s}, {t}. Нужны 169 часов с {idx[0]:%d.%m.%Y %H:%M} по {cut:%d.%m.%Y %H:%M}. Необходимо проверить первый час и разрывы более 5 часов")
            if v.isna().any():
                notes.append(f"{s}, {t}. Пропусков P_Fact – {v.isna().sum()}. Использован перенос до пяти часов.")
            f[t] = v
        absent = [c for c in SENSORS if pd.isna(last[c]) and not (s=="КС-19" and c=="Schema2")]
        if absent:
            notes.append(f"{s}. Медианы обучения для {', '.join(absent)}.")
        recent = ext[s].loc[:day-H]
        f[list(EXTERNAL)] = pd.concat([observed(recent[c].dropna(),idx) for c in EXTERNAL],axis=1)
        absent = f.iloc[-1][list(EXTERNAL)].isna()
        if absent.any():
            notes.append(s+" – медианы обучения для "+", ".join(absent[absent].index)+". Точность отдельно не оценивалась.")
        frames[s] = f
    return frames, notes


def encode(raw):
    return base64.b64encode(raw).decode("ascii")


def graph(facts, rows, stamp, names):
    fig=Figure(figsize=(11,3.55*len(names)),layout="constrained")
    for pos,s in enumerate(names,1):
        ax=fig.add_subplot(len(names),1,pos)
        for t,label,color in zip(TARGETS,["Вход","Выход"],["#006a72","#ba4913"]):
            values=facts[s,t]
            if rows is None:
                ax.plot(range(-24,0),values.reindex(pd.date_range(stamp-24*H,periods=24,freq="h")),label=label,color=color)
                continue
            idx=pd.date_range(stamp-25*H,periods=24,freq="h")
            ax.plot(range(-25,-1),values.reindex(idx),color=color,alpha=.72,label=label+" · история")
            g=rows[rows["КС"]==s]
            ax.plot(range(24),g[label].astype(float),color=color,lw=2,label=label+" · прогноз")
            ax.fill_between(range(24),*[g[label+k].astype(float).to_numpy() for k in (" мин"," макс")],color=color,alpha=.12)
            actual=values.reindex(pd.date_range(stamp,periods=24,freq="h"))
            if actual.notna().any():
                ax.plot(range(24),actual,"o--",ms=3,color=color,label=label+" · факт")
        ticks=list(range(-24,0,4))
        if rows is not None:
            ticks += [0,4,8,12,16,20,23]
            ax.axvline(-.5,color="#617482",ls=":")
        ax.set_xticks(ticks,[str(i%24).zfill(2) for i in ticks])
        ax.set(title=s+"   |   "+(stamp-24*H).strftime("%d.%m.%Y")+("     /     "+stamp.strftime("%d.%m.%Y") if rows is not None else ""),ylabel="Давление",xlabel="Час")
        ax.legend(ncol=3,fontsize=8,loc="upper left")
        ax.margins(y=.25)
        ax.grid(alpha=.2)
    buf=io.BytesIO()
    fig.savefig(buf,format="png")
    return encode(buf.getvalue())


def subset(data,names):
    return ({k:v for k,v in data[0].items() if k[0] in names},
            *({s:g[s] for s in names} for g in data[1:]))


def create():
    app = Flask(__name__, template_folder="app/templates")
    app.config.update(MAX_CONTENT_LENGTH=256*1024**2, TRUSTED_HOSTS=["127.0.0.1","localhost"])
    fixed = models()
    state = {}

    @app.errorhandler(413)
    def too_large(e):
        return "Объём файлов превышает 256 МБ. Необходимо сократить период истории.", 413

    @app.route("/", methods=["GET","POST"])
    @threadpool_limits.wrap(limits=1)
    def page():
        ctx = dict(names=KS+FACT)
        if request.method == "POST":
            if request.headers.get("Sec-Fetch-Site") == "cross-site":
                abort(403)
            try:
                if request.form.get("key"):
                    if state.get("key")!=request.form["key"]:
                        raise ValueError("История изменилась. Загрузите файлы заново.")
                    data,floor,summary=state["payload"]
                elif "files" in request.files or "source" in request.files:
                    floor = None
                    summary = []
                    if "source" in request.files:
                        if "files" in request.files or request.form.get("usebase"):
                            raise ValueError("Исходную папку необходимо загрузить отдельно.")
                        merged_csv, summary = assemble(request.files.getlist("source"),parse,KS+FACT)
                        data,copied = single(FileStorage(io.BytesIO(merged_csv),filename="history.csv"),"",False)
                        ctx["history_csv"] = encode(merged_csv)
                    else:
                        files=request.files.getlist("files")
                        if len(files)==2 and {f.filename for f in files}==set(FACT):
                            facts={}
                            for file in files:
                                t=TARGETS[FACT.index(file.filename)]
                                frame=read(file,"Data",["Object","P_Fact"])
                                if not frame.Object.isin(range(1,7)).all():
                                    raise ValueError("Проверьте номера Object")
                                for i,name in enumerate(STATIONS,1):
                                    v=frame.loc[frame.Object==i,"P_Fact"]
                                    if v.index.has_duplicates:
                                        raise ValueError("Повтор часа "+name)
                                    if v.gt(0).any():
                                        facts[name,t]=v.where(v>0)
                            names=[s for s in STATIONS if all((s,t) in facts for t in TARGETS)]
                            if not names:
                                raise ValueError("Нет пар факта входа и выхода для одной станции")
                            end=max(v.last_valid_index() for v in facts.values()).normalize()+24*H
                            return render_template("live.html",names=KS+FACT,preview=graph(facts,None,end,names),until=end-24*H)
                        data,copied=load_files(files,request.form.get("station"),request.form.get("same"))
                    if request.form.get("usebase"):
                        basefiles = [f for f in request.files.getlist("base") if f.filename]
                        if not basefiles:
                            raise ValueError("Необходимо выбрать файлы базовой истории")
                        base, basecopy = load_files(basefiles,request.form.get("base_station"),request.form.get("base_same"))
                        merged = join(base,data)
                        floor = max(v.first_valid_index() for v in data[0].values())
                        data = merged
                        copied = copied or basecopy
                        summary.append("История дополнена. Новые факты по всем рядам доступны с "+floor.strftime("%d.%m.%Y %H:%M"))
                    if copied:
                        summary.append("По подтверждению пользователя P_in и P_out использованы как почасовой факт.")
                    state.clear()
                    state.update(payload=(data,floor,summary),key=secrets.token_hex(16),history_csv=ctx.get("history_csv"))
                else:
                    raise ValueError("Выберите файл или папку с измерениями")
                menus={}
                reasons=[]
                names=list(data[1])
                for name in (["Все"] if len(names)>1 else [])+names:
                    try:
                        menus[name]=dates(subset(data,names if name=="Все" else [name]),floor)
                    except ValueError as exc:
                        reasons.append(str(exc))
                if not menus:
                    raise ValueError(reasons[0])
                choice=request.form.get("choice",next(iter(menus)))
                if choice not in menus:
                    raise ValueError("Недостаточно данных для выбранной КС")
                options=menus[choice]
                day=request.form.get("day",options[-1]) if request.form.get("key") else options[-1]
                if day not in options:
                    raise ValueError("Выберите дату с достаточной историей")
                data=subset(data,names if choice=="Все" else [choice])
                stamp=pd.Timestamp(day)
                ctx.update(key=state["key"],menus=menus,choice=choice,options=options,history_csv=state["history_csv"])
                summary=list(summary)
                if reasons:
                    summary.append("Часть станций недоступна. "+reasons[0])
                if stamp < max(v.last_valid_index() for v in data[0].values()).normalize()+24*H and not request.form.get("key"):
                    summary.append("Для последних суток данных недостаточно. Показана последняя доступная дата.")
                frames, notes = prepare(data, stamp)
                ctx.update(day=day, label=stamp.strftime("%d.%m.%Y"),stations=list(frames))
                notes = summary+notes
                model = dict(models=fixed, frames=frames)
                rows = pd.concat([render_rows(model,s,day,stamp) for s in frames],ignore_index=True)
                ctx.update(notes=notes, image=graph(data[0],rows,stamp,list(frames)), rows=rows,
                           download=encode(rows.to_csv(index=False,sep=";").encode("utf-8-sig")))
            except (ValueError, OverflowError, csv.Error) as e:
                ctx["error"] = str(e)
        return render_template("live.html", **ctx), 400 if "error" in ctx else 200

    return app


if __name__ == "__main__":
    server = make_server("127.0.0.1",5035,create())
    url = "http://127.0.0.1:5035/"
    print(url,flush=True)
    if "--check" in sys.argv:
        server.server_close()
    else:
        if "--no-browser" not in sys.argv:
            webbrowser.open(url)
        server.serve_forever()
