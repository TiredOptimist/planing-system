"""Сборка почасового CSV из измерений проекта, без чтения путей клиента."""
import io
from zipfile import ZipFile
import pandas as pd
from forecast.hourly import STATIONS, SENSORS, observed

def temperature(file, index, end):
    try:
        with ZipFile(file.stream) as book:
            if sum(item.file_size for item in book.infolist()) > 128*1024**2:
                raise ValueError
        file.stream.seek(0)
        raw = pd.read_excel(file.stream,  engine="openpyxl")
        names = [str(x).strip().lower() for x in raw.columns[:3]]
        time = next(i for i,n in enumerate(names) if n.startswith("местное время") or n in ("datetime","дата и время","датавремя"))
        col = next(i for i,n in enumerate(names) if n in ("t","т","weather_t","температура","temperature","t, °c"))
        label = str(raw.columns[time]).strip()
        station = label.split(" в ",1)[-1] if " в " in label else file.filename
        dt = pd.to_datetime(raw.iloc[:,time], dayfirst=True, format="mixed", errors="coerce")
        iso = raw.iloc[:,time].astype(str).str.match(r"^\d{4}-\d\d-\d\d")
        dt.loc[iso] = pd.to_datetime(raw.iloc[:,time][iso], format="ISO8601", errors="coerce")
        values = pd.to_numeric(raw.iloc[:,col].astype(str).str.replace(",",".",regex=False),errors="coerce")
        temp = pd.Series(values.to_numpy(), index=dt)
        clean = temp[(temp.index < end) & temp.between(-95,65)].dropna()
        return station, observed(clean, index)
    except Exception as exc:
        raise ValueError(f"{file.filename}. Необходимо проверить столбцы времени и температуры на первом листе.") from exc


def add_weather(parts, index, end, ext, notes):
    books = [f for n,f in sorted(parts.items()) if n.endswith(".xlsx") and not n.startswith("~$")]
    series, labels, skipped = [], [], []
    for f in books:
        try:
            label, t = temperature(f,index,end)
        except ValueError as exc:
            skipped.append(str(exc))
            continue
        if not t.notna().any():
            skipped.append(f.filename+" – нет измерений за период")
            continue
        if any(t.equals(old) for old in series):
            skipped.append(f.filename+" – повтор измерений")
            continue
        series.append(t)
        labels.append(label)
    if series:
        ext["weather_T"] = pd.concat(series,axis=1).median(axis=1)
        notes.append(f"Погода. Книг получено – {len(books)}, уникальных рядов – {len(series)}. " + "Местное время в " + ", ".join(labels) + ".")

    if skipped:
        notes.append("Пропущены файлы. " + " · ".join(skipped))
    if not books:
        notes.append("В weather нет погодных XLSX. Использована медиана обучения.")


def assemble(files, parse, required):
    parts = {f.filename.casefold(): f for f in files}
    if len(parts) != len(files):
        raise ValueError("Повторяются имена файлов. Необходимо выбрать папку одного проекта.")
    missing = [n for n in required if n.casefold() not in parts]
    if missing:
        raise ValueError("Необходимо выбрать корневую папку проекта с файлами КС и папкой «Автоплан давление». Не найдены " + ", ".join(missing))
    source = []
    extra_objects = set()
    for name in required:
        f = parts[name.casefold()]
        f.filename = name
        if name.endswith("_Plan_Fact.csv"):
            table = pd.read_csv(f.stream, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False)
            if "Object" not in table:
                raise ValueError(f"{name}. Нет столбца Object.")
            extra = table.Object.isin(["5","6"])
            extra_objects.update(table.Object[extra])
            f.stream = io.BytesIO(table.loc[~extra].to_csv(index=False,sep=";").encode())
        source.append(f)
    facts, sensors, _ = parse(source)
    if any(v.last_valid_index() is None for v in facts.values()):
        raise ValueError("В исходных файлах отсутствуют фактические значения давления одной из КС.")
    end = max(v.last_valid_index() for v in facts.values()).normalize()+pd.Timedelta(days=1)
    index = pd.date_range(min(v.index.min() for v in facts.values()), end, freq="h", inclusive="left")
    ext = pd.DataFrame(index=index)
    notes = []
    if extra_objects:
        notes.append("В расчёт входят объекты 1–4. Исключены дополнительные объекты " + ", ".join(sorted(extra_objects)) + ".")
    stations = []
    for name, f in parts.items():
        if not name.startswith("grs-") or not name.endswith(".csv"):
            continue
        try:
            df = pd.read_csv(f.stream, sep=";", decimal=",", na_values="NULL")
            if "Qh" not in df:
                continue
            df.index = pd.to_datetime(df.DateTime, format="ISO8601")
            values = df.loc[df.index < end, ["P_in","Qh"]].apply(pd.to_numeric,errors="coerce")
            stations.append(observed(values, index))
        except Exception as exc:
            raise ValueError(f"{f.filename}. Необходимо проверить DateTime, P_in и Qh в файле ГРС.") from exc
    if stations:
        ext = pd.concat(stations).groupby(level=0).median().add_prefix("network_")
    else:
        notes.append("Нет измерений ГРС. Использованы медианы обучения.")
    add_weather(parts,index,end,ext,notes)
    rows = []
    for i, station in enumerate(STATIONS, 1):
        block = pd.DataFrame({"Object":i,"DateTime":index},index=index)
        for t in ("in","out"):
            block[f"P_{t}_Fact"] = facts[station,t].reindex(index)
        rows.append(block.join(sensors[station][list(SENSORS)]).join(ext))
    csv = pd.concat(rows).to_csv(index=False,sep=";",date_format="%Y-%m-%d %H:%M:%S").encode("utf-8-sig")
    notes.insert(0,f"Сводный CSV за период {index[0]:%d.%m.%Y} – {index[-1]:%d.%m.%Y}. Файлов ГРС с расходом газа – {len(stations)}.")
    return csv,notes
