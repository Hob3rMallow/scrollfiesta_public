@echo off
rem One-time setup of the reader-v2 ink annotator: a private Python environment (tools\bootstrap.py: python\.venv in
rem this folder, or %LOCALAPPDATA%\rv2a\venv when this folder's path is too long for PyTorch's files) with the
rem viewer's and the model's packages (tools\setup_env.py), then a check of the whole package (tools\verify_package.py).
rem Safe to run again. Needs Python 3.11-3.14 (3.12 recommended) and internet access for the downloads.
rem   set ANNOTATOR_TORCH=cpu    (or cu126 / cu130) to force a PyTorch build instead of the automatic choice
rem   set ANNOTATOR_NO_PAUSE=1   to skip the final "press any key" (scripts and agents)
setlocal
cd /d "%~dp0"
set "VPY="
if exist "%~dp0python\venv.txt" set /p VPY=<"%~dp0python\venv.txt"
if defined VPY if exist "%VPY%" goto have_venv
set "PYCMD="
for %%v in (3.12 3.13 3.14 3.11) do if not defined PYCMD py -%%v -c "import sys" >nul 2>&1 && set "PYCMD=py -%%v"
if not defined PYCMD python -c "import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 14) else 1)" >nul 2>&1 && set "PYCMD=python"
if not defined PYCMD goto no_python
%PYCMD% "%~dp0tools\bootstrap.py"
if errorlevel 1 goto fail
goto done
:have_venv
echo Python environment: %VPY%
"%VPY%" "%~dp0tools\setup_env.py"
if errorlevel 1 goto fail
:done
echo.
echo Setup complete. Start the annotator with start_annotator.bat
if not defined ANNOTATOR_NO_PAUSE pause
exit /b 0

:no_python
echo.
echo No Python 3.11 to 3.14 was found. Install Python 3.12 (64-bit), then run setup.bat again:
echo     winget install -e --id Python.Python.3.12
echo or, with the Python install manager:  py install 3.12
echo or use the installer from https://www.python.org/downloads/windows/
goto fail

:fail
echo.
echo SETUP FAILED: see the messages above and README.md, section "Troubleshooting".
if not defined ANNOTATOR_NO_PAUSE pause
exit /b 1
