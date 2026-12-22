@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "RUNNER=python"
if exist ".venv\Scripts\python.exe" set "RUNNER=.venv\Scripts\python.exe"
"%RUNNER%" -B -X utf8 chat14.py %*
if errorlevel 1 (
 echo Check dependencies and model files using setup14.py. See README.md or README_EN.md.
 pause
 exit /b 1
)
