@echo off
rem ur COMMAND ...  runs the urcell CLI from this repo's .venv on Windows (.\ur in PowerShell).
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo no .venv yet. Set it up with:  uv venv --python 3.12 .venv ^&^& uv pip install -e .[dev,vision]
  exit /b 1
)
set "PYTHONPATH=%~dp0;%PYTHONPATH%"
"%~dp0.venv\Scripts\python.exe" -m urcell %*
