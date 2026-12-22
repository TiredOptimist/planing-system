@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "py=.venv\Scripts\python.exe"
if exist "%py%" goto run
set "py=..\.runtime\python.exe"
if exist "%py%" if exist "..\.runtime\.ready" (
    findstr.exe /x "bb87450a5781fd12f3b7cdac882dfafb0b10530ec699357b1f8ea8e24caea903" "..\.runtime\.ready" >nul && goto run
)

set "archive=%~dp0..\.runtime.zip"
if not exist "%archive%" (
    echo Архив .runtime.zip не найден. Создайте среду application\.venv по инструкции в README.md.
    exit /b 1
)
echo Подготовка среды из архива .runtime.zip...
certutil.exe -hashfile "%archive%" SHA256 | findstr.exe /i /x "bb87450a5781fd12f3b7cdac882dfafb0b10530ec699357b1f8ea8e24caea903" >nul
if errorlevel 1 (
    echo Не удалось подтвердить контрольную сумму архива. Проверьте версию приложения.
    exit /b 1
)
tar.exe -xf "%archive%" -C ".." .runtime || exit /b 1
if not exist "%py%" exit /b 1
>"..\.runtime\.ready" echo bb87450a5781fd12f3b7cdac882dfafb0b10530ec699357b1f8ea8e24caea903

:run
"%py%" -I -B -X utf8 appdata\start.py %*
exit /b %errorlevel%
