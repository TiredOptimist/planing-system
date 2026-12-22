"""Проверка форматов на октябрьских копиях. Запуск из папки защиты."""
from pathlib import Path
import base64, re, csv, io
from live import create, KS, FACT, EXTRA

root = Path(__file__).resolve().parents[1]/"Примеры"
sample = root/"ТЗ3 пример.csv"
book = root/"ТЗ3 пример.xlsx"
folder = root/"Комплект CSV"
client=create().test_client()
client.application.testing=True

def upload(payload, base=None, **kw):
    def files(x):
        if isinstance(x,bytes):
            return [(io.BytesIO(x),"measure.csv")]
        result=[]
        for p in x:
            if isinstance(p,tuple):
                content,name=p
                result.append((io.BytesIO(content),name))
            else:
                result.append((io.BytesIO(p.read_bytes()),p.name))
        return result
    body=dict(files=files(payload),**kw)
    if base is not None:
        body.update(usebase="on",base=files(base))
    return client.post("/",data=body)

def result(r,n=96):
    html=r.get_data(as_text=True)
    assert r.status_code==200,html[-400:]
    blob=base64.b64decode(re.search('text/csv;base64,([^"]+)',html)[1])
    rows=list(csv.reader(io.StringIO(blob.decode("utf-8-sig")),delimiter=";"))
    assert len(rows)==n+1 and sum(rows,[])==re.findall('<t[dh]>(.*?)</t[dh]>',html)
    assert base64.b64decode(re.search('image/png;base64,([^"]+)',html)[1]).startswith(b"\x89PNG")
    assert 'name="day"' in html and 'name="choice"' in html
    assert '24 часа' in html and len({row[1] for row in rows[1:]})==1
    for station in {row[0] for row in rows[1:]}:
        assert [row[2] for row in rows[1:] if row[0]==station]==[f"{h:02d}:00" for h in range(24)]
    return rows, rows[1][1]

def reject(r):
    assert r.status_code==400 and b'text/csv;base64' not in r.data

raw=sample.read_bytes()
header,*lines=raw.decode("utf-8-sig").splitlines()
def part(ids="1234",lo="00",hi="99"):
    return ("\n".join([header]+[l for l in lines if l[0] in ids and lo<=l.split(";")[1][8:10]<=hi])).encode()

ref,forecast_date=result(upload(raw))
assert forecast_date=="2023-10-27"
for prefix in ("Комплект CSV/", "Папка\\Комплект CSV\\"):
    bundle=[((folder/n).read_bytes(),prefix.replace("\\","\\\\")+n) for n in [EXTRA]+FACT+KS]
    assert result(upload(bundle))[0]==ref
    reject(upload(bundle+[folder/EXTRA]))
print("Folder paths, 96 forecast rows and duplicate rejection OK", flush=True)
assert result(upload([sample]))[0]==ref
def check_layout(response):
    page = response.get_data(as_text=True)
    assert '<details><summary>Формат и глубина истории</summary>' in page
    assert 'name="demo"' not in page and 'Рассчитать на примере' not in page
check_layout(client.get("/"))
check_layout(upload([sample]))
for name in FACT+[EXTRA]:
    bad=upload([folder/name],same="on")
    reject(bad)
    check_layout(bad)
    assert name in bad.get_data(as_text=True) and "Комплект CSV" in bad.get_data(as_text=True)
print("Layout, named CSV and incomplete sets OK",flush=True)
print(ref[1][:3],flush=True)
assert ref==result(upload([book]))[0]==result(upload([folder/n for n in KS+FACT+[EXTRA]]))[0]
assert ref==result(upload(part(lo="25"),part(hi="24")))[0]
assert result(upload(part("1")),24)[0]==ref[:25]
assert result(upload(part("12")),48)[0]==ref[:49]
reject(upload(part(lo="25")))
reject(upload(part(lo="25"),part(hi="23")))
reject(upload(part(lo="25"),part(hi="25")))
reject(upload(part("1",lo="25"),part("2",hi="24")))
reject(upload(raw.replace(b"P_in_Fact",b"MISSING")))
reject(upload(part("1"),station="КС-16"))
reject(upload(b"bad",None))
reject(upload([sample.with_name("ТЗ3 пример.csv")],base=raw))
reject(upload(raw+ b"\n"+lines[0].encode()))
reject(client.post("/",data={"day":"2023-10-24"}))
earlier,short_date=result(upload(part(hi="25")))
assert short_date=="2023-10-26"
assert result(upload(raw,day="2023-10-24"))[0]==ref
print("Automatic dates 26/27 October, 24 hours per station OK",flush=True)
print("Three formats, split, 1/2/4 stations, 10 rejections, cutoff and exports OK")

def hourly(value):
    rows = ["Station;DateTime;P_in;P_out;GPAinwork"]
    for row in part("1").decode().splitlines()[1:]:
        _,dt,x,y,*rest = row.split(";")
        rows.append(f"КС-15;{dt};{value if dt=='2023-10-26 23:00:00' else x};{y};0")
    return "\n".join(rows).encode()
reject(upload(hourly(98)))
assert result(upload(hourly(98),same="on"),24)[0]==result(upload(hourly(99),same="on"),24)[0]
print("Explicit hourly confirmation and 23:00 cutoff OK")

assert result(upload(part("123")),72)[0]==ref[:73]
assert ref==result(upload([(part(lo="21"),"late.csv"),(part(hi="20"),"early.csv")]))[0]
assert result(upload([(part("1"),"ks15.csv"),(part("2"),"ks16.csv")]),48)[0]==ref[:49]
reject(upload([(part("1"),"first.csv"),(part("1"),"second.csv")]))
objects="\n".join([header]+[f"{l[0]}.0;{l[2:]}" for l in lines]).encode()
assert ref==result(upload(objects))[0]
object_ids={"1":"2010","2":"6010","3":"7010","4":"9010"}
id_header=header.replace("Object;","ObjectID;")
identifiers="\n".join([id_header]+[f"{object_ids[l[0]]}.0;{l[2:]}" for l in lines]).encode()
assert ref==result(upload(identifiers))[0]
print("Multiple compatible CSV, three stations and numeric identifiers OK")

def drop_hours(blob,hours):
    stamps={f"2023-10-20 {h:02d}:00:00" for h in hours}
    return "\n".join(l for l in blob.decode().splitlines() if l.split(";")[1] not in stamps).encode()
five=drop_hours(hourly(98),range(1,6))
six=drop_hours(hourly(98),range(1,7))
assert result(upload(five,same="on"),24)
reject(upload(six,same="on"))
def until(stamp):
    return "\n".join([header]+[l for l in lines if l.split(";")[1]<=stamp]).encode()
assert result(upload(part(lo="26"),base=until("2023-10-25 18:00:00")))
reject(upload(part(lo="26"),base=until("2023-10-25 17:00:00")))
print("Five-hour gaps accepted, six-hour gaps rejected in files and joined history")

values={(l.split(";")[0],l.split(";")[1]):l.split(";")[-3:] for l in lines}
filled=[]
sparse=[]
for l in lines:
    cells=l.split(";")
    if cells[1][11:13]=="23":
        previous=values[cells[0],cells[1][:10]+" 22:00:00"]
        filled.append(";".join(cells[:-3]+previous))
        sparse.append(";".join(cells[:-3]+["","",""]))
    else:
        filled.append(l)
        sparse.append(l)
filled="\n".join([header]+filled).encode()
sparse="\n".join([header]+sparse).encode()
assert result(upload(filled))[0]==result(upload(sparse))[0]
future=[]
for l in lines:
    cells=l.split(";")
    if cells[1]>="2023-10-26":
        cells[-3:]=["999","999","999"]
    future.append(";".join(cells))
from live import load_files,prepare
from werkzeug.datastructures import FileStorage
import pandas as pd
def historical_frames(blob):
    data,_=load_files([FileStorage(io.BytesIO(blob),filename="history.csv")],"",False)
    return prepare(data,pd.Timestamp("2023-10-26"))[0]
original=historical_frames(raw)
changed=historical_frames("\n".join([header]+future).encode())
for station in original:
    pd.testing.assert_frame_equal(original[station],changed[station])
print("Latest external observations and future cutoff OK")

# Исходная папка. Файлы станций и факта обязательны, внешние ряды необязательны.
def source_upload(names):
    return client.post("/",data={"source":[(io.BytesIO((folder/n).read_bytes()),n) for n in names]})
reject(source_upload(FACT))
source_page=source_upload(KS+FACT)
src_rows,src_date=result(source_page)
assert src_date==forecast_date
built=base64.b64decode(re.search("application/csv;base64,([^\"]+)",source_page.get_data(as_text=True))[1])
assert result(upload(built))[0]==src_rows
print("Source folder, missing files and reusable history CSV OK")

# Проверка после распаковки
pair=upload([folder/n for n in FACT])
assert pair.status_code==200 and "Два Plan_Fact" in pair.get_data(as_text=True) and b"text/csv;base64" not in pair.data
assert result(upload(part(lo="26"),part(hi="25")))[0]==ref
weather=(root/"Исходная папка/weather/Регион за октябрь.xlsx").read_bytes()
source=client.post("/",data={"source":[(io.BytesIO((folder/n).read_bytes()),n) for n in KS+FACT]+[(io.BytesIO(weather),"любое имя.xlsx")]})
assert "уникальных рядов – 1" in source.get_data(as_text=True)
result(source)
def choose(data,station,day):
    page=upload(data).get_data(as_text=True)
    key=re.search('name="key" value="([^"]+)',page)[1]
    return result(client.post("/",data=dict(key=key,choice=station,day=day)),24)[0]
assert choose(raw,"КС-15","2023-10-26")==earlier[:25]
print("Plan_Fact, weather, one-day update, station and date OK")
