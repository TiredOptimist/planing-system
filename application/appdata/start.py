import sys, os, threading, urllib.request, webbrowser, runpy
from pathlib import Path
from tempfile import TemporaryDirectory
app = Path(__file__).resolve().parent
sys.path.insert(0,str(app))
os.chdir(app)
def main():
    from live import create
    from werkzeug.serving import make_server
    with make_server('127.0.0.1',0,create(),threaded=False) as server:
        url=f'http://127.0.0.1:{server.server_port}/'
        if '--check' in sys.argv:
            threading.Thread(target=server.serve_forever,daemon=True).start()
            try:
                with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url,timeout=12) as r:
                    assert r.status==200
                print('Страница открывается. Выполняется проверка октябрьских примеров…',flush=True)
                runpy.run_path(str(app/'check_formats.py'),run_name='__main__')
                print('Проверка пройдена. Для показа необходимо выполнить файл «Запуск.cmd».')
            finally:
                server.shutdown()
        else:
            print('Адрес приложения в браузере:',url,'\nВо время работы приложения окно должно оставаться открытым. Остановка выполняется клавишами Ctrl+C.',flush=True)
            try:
                webbrowser.open_new_tab(url)
            except OSError:
                pass
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass

if __name__=='__main__':
    print("Загрузка модели…",flush=True)
    with TemporaryDirectory(ignore_cleanup_errors=True) as cache:
        os.environ['MPLCONFIGDIR']=cache
        os.environ['MPLBACKEND']='Agg'
        main()

