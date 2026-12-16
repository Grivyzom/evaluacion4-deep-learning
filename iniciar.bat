@echo off
rem Crea el entorno la primera vez y arranca el servicio en http://127.0.0.1:8000
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  py -3 -m venv .venv || python -m venv .venv || goto error
)
.venv\Scripts\python.exe -m pip install -q -r requirements.txt || goto error
echo.
echo Abra http://127.0.0.1:8000 en el navegador. Ctrl+C para detener.
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
goto :eof
:error
echo No se pudo preparar el entorno. Se requiere Python 3.12 o 3.13.
pause
exit /b 1
