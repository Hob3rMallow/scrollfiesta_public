@echo off
rem Start the reader-v2 ink annotator: a local web server (this window; close it or press Ctrl+C to stop) and the
rem browser on http://127.0.0.1:8765/ . Labels are saved as you paint, into workspace\labels.
rem   set ANNOTATOR_PORT=8766        if port 8765 is taken
rem   set FL10_CACHE_GB=4            view cache size (default: a quarter of this machine's memory, at most 24 GB)
setlocal
cd /d "%~dp0"
set "PY="
if exist "%~dp0python\venv.txt" set /p PY=<"%~dp0python\venv.txt"
if not defined PY goto no_setup
if not exist "%PY%" goto no_setup
set "PORT=%ANNOTATOR_PORT%"
if not defined PORT set "PORT=8765"
set "PYTHONPATH=%~dp0python\src"
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 4; Start-Process 'http://127.0.0.1:%PORT%/'"
echo Reader-v2 ink annotator on http://127.0.0.1:%PORT%/   (close this window to stop it)
"%PY%" "%~dp0scripts\first_letters\fl10_ink_explorer.py" --workspace "%~dp0workspace" --port %PORT%
echo.
echo The annotator server has stopped.
pause
exit /b 0

:no_setup
echo The Python environment is missing: run setup.bat first (README.md).
pause
exit /b 1
