"""Чтение файлов защиты. Объединение только по ключу станции и времени."""
import csv
import io
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import openpyxl
from werkzeug.datastructures import FileStorage
from forecast.hourly import STATIONS, SENSORS, EXTERNAL, TARGETS

H = pd.Timedelta(hours=1)


def workbook(file, names):
    try:
        with ZipFile(file.stream) as archive:
            if sum(x.file_size for x in archive.infolist()) > 128*1024**2:
                raise ValueError("Необходимо сократить книгу до нужного периода")
        book = openpyxl.load_workbook(file.stream, read_only=True, data_only=True, keep_links=False)
        files = []
        try:
            for name in names:
                key = Path(name).stem
                if key in book.sheetnames:
                    buf = io.StringIO()
                    csv.writer(buf, delimiter=";").writerows(book[key].values)
                    files.append(FileStorage(io.BytesIO(buf.getvalue().encode()),filename=name))
        finally:
            book.close()
        return files
    except Exception as exc:
        raise ValueError("Необходимо проверить XLSX. Нужна книга по образцу объёмом до 128 МБ после распаковки") from exc


def single(file, station, same):
    raw = file.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeError:
        text = raw.decode("cp1251")
    head = text.splitlines()[0] if text.strip() else ""
    rows = csv.reader(io.StringIO(text), delimiter=max(";\t,", key=head.count), strict=True)
    hdr = [x.strip() for x in next(rows, [])]
    values = [r for r in rows if r]
    if not values or len(set(hdr))!=len(hdr) or any(len(r)!=len(hdr) for r in values):
        raise ValueError("Необходимо проверить заголовок, разделитель и количество полей CSV")
    df = pd.DataFrame(values, columns=hdr).rename(columns={
        "КС":"Station","ДатаВремя":"DateTime","Data":"DateTime",
        "P_Fact_in":"P_in_Fact","P_Fact_out":"P_out_Fact"})
    if df.columns.duplicated().any():
        raise ValueError("Дублируются столбцы одинакового назначения")
    name = Path(file.filename or "CSV").name
    if ("P_Fact" in df and not {"P_in","P_out"}.intersection(df)) or (set(EXTERNAL).issubset(df) and "P_in" not in df):
        raise ValueError(f"{name} содержит только часть данных. Необходимо выбрать папку «Комплект CSV» целиком или один файл «ТЗ3 пример.csv» из папки «Примеры».")
    ids = []
    if "Station" in df:
        ids.append(df.Station.str.strip().replace({s[-2:]:s for s in STATIONS}))
    for c, keys in [("ObjectID",[2010,6010,7010,9010]),("Object",[1,2,3,4])]:
        if c in df:
            numbers = pd.to_numeric(df[c].str.strip(),errors="coerce")
            ids.append(numbers.map(dict(zip(keys,STATIONS))))
    if station:
        ids.append(pd.Series(station,index=df.index))
    if not ids or any(not x.isin(STATIONS).all() or not x.eq(ids[0]).all() for x in ids):
        raise ValueError("Необходимо указать КС или проверить соответствие Station, Object и ObjectID")
    df["Station"] = ids[0]
    required = {"DateTime","P_in","P_out","GPAinwork"}
    copy = same and not {"P_in_Fact","P_out_Fact"}.intersection(df)
    if not copy:
        required.update(["P_in_Fact","P_out_Fact"])
    if required-set(df):
        raise ValueError(f"{name}. Не хватает столбцов – "+", ".join(sorted(required-set(df)))+". Для отдельных файлов датчиков необходимо выбрать папку «Комплект CSV» целиком.")
    ru = df.DateTime.str.match(r"^\d{1,2}\.\d{1,2}\.\d{4}")
    if not (ru | df.DateTime.str.match(r"^\d{4}-\d\d-\d\d")).all():
        raise ValueError("Допустимы форматы ГГГГ-ММ-ДД ЧЧ:00 и ДД.ММ.ГГГГ ЧЧ:00")
    dt = pd.to_datetime(df.DateTime, format="mixed", errors="coerce")
    dt.loc[ru] = pd.to_datetime(df.DateTime[ru],dayfirst=True,format="mixed",errors="coerce")
    if dt.isna().any() or dt.dt.tz is not None or not dt.equals(dt.dt.floor("h")):
        raise ValueError("Нужно местное время с целым часом")
    df.index = dt
    if copy:
        for c in ["P_in","P_out"]:
            df[c+"_Fact"] = df[c]
    for c in [*SENSORS,*EXTERNAL,"P_in_Fact","P_out_Fact"]:
        if c not in df:
            df[c] = np.nan
        else:
            x = df[c].str.strip().replace(["","NULL"],pd.NA)
            y = pd.to_numeric(x.str.replace(",",".",regex=False),errors="coerce").astype(float)
            if (x.notna() & ~np.isfinite(y)).any():
                raise ValueError("Необходимо проверить числа в "+c)
            df[c] = y
    facts, sensors, ext = {}, {}, {}
    for s,g in df.sort_index().groupby("Station"):
        if g.index.has_duplicates:
            raise ValueError(s+" – повторяется час")
        sensors[s] = g[list(SENSORS)].dropna(subset=["P_in","P_out","GPAinwork"],how="all")
        if copy:
            # При общей колонке граница 22:00 действует и для датчика.
            sensors[s] = sensors[s].loc[sensors[s].index.hour != 23]
        for t in TARGETS:
            v = g["P_"+t+"_Fact"]
            facts[s,t] = v.where(v>0)
        ext[s] = g[list(EXTERNAL)]
    return (facts,sensors,ext),copy


def combine(parts):
    result=({},{},{})
    for data in parts:
        for target,source in zip(result,data):
            for key,b in source.items():
                if key not in target:
                    target[key]=b
                    continue
                a=target[key]
                if not a.index.intersection(b.index).empty:
                    label=f"{key[0]}, {key[1]}" if isinstance(key,tuple) else key
                    raise ValueError(label+" – повторяется час в нескольких CSV")
                target[key]=pd.concat([a,b]).sort_index()
    return result


def join(base, new):
    if set(base[1]) != set(new[1]):
        raise ValueError("Состав КС в истории и новой порции должен совпадать")
    result = []
    for i,(before,after) in enumerate(zip(base,new)):
        group = {}
        for key,a in before.items():
            b = after[key]
            if i==0:
                a,b = a.dropna(), b.dropna()
                if a.empty or b.empty or b.index[0]<=a.index[-1]:
                    raise ValueError(f"{key[0]}, {key[1]}. Нужны непустые непересекающиеся ряды факта")
            elif i==1 and (a.empty or b.empty or b.index[0]<=a.index[-1]):
                raise ValueError(key+" – необходимо проверить порядок и пересечение телеметрии")
            elif i==2:
                a,b = a.dropna(how="all"), b.dropna(how="all")
                if not a.empty and not b.empty and b.index[0]<=a.index[-1]:
                    raise ValueError(key+" – пересечение сводных измерений")
            group[key] = pd.concat([a,b])
        result.append(group)
    return tuple(result)


def dates(data, floor=None):
    facts,sensors,ext = data
    start = (max(v.index.min() for v in facts.values())+170*H).ceil("D")
    end = (min(v.index.max() for v in facts.values())+7*H).floor("D")
    if floor is not None:
        start = max(start,(floor+2*H).ceil("D"))
    if start>end or (end-start).days>3652:
        raise ValueError("Нужны 169 часов давления до 22:00 по всем рядам. Необходимо выбрать период до 10 лет")
    days = pd.date_range(start,end)
    idx = pd.date_range(start-170*H,end-2*H,freq="h")
    valid = np.ones(len(days),dtype=bool)
    for (s,t),v in facts.items():
        x = v.reindex(idx)
        ok = x.ffill(limit=5).notna().rolling(169).sum().eq(169) & x.shift(168).notna()
        valid &= ok.reindex(days-2*H).to_numpy()
        if not valid.any():
            raise ValueError(f"{s}, {t}. Нет общих дат с 169 часами истории. Необходимо проверить первый час и разрывы более пяти часов")
    for s,f in sensors.items():
        last = f.reindex(days-H,method="ffill",tolerance=5*H)
        valid &= ((last.P_in>0)&(last.P_out>0)&(last.GPAinwork>=0)&(last.GPAinwork%1==0)).to_numpy()
        if not valid.any():
            raise ValueError(s+" – необходимо проверить давление и ГПА за 18:00–23:00 накануне")
    return days[valid].strftime("%Y-%m-%d").tolist()
