@echo off
cd /d "%~dp0"
if exist "venv\Scripts\python.exe" (
  "venv\Scripts\python.exe" app.py
) else if exist "..\venv\Scripts\python.exe" (
  "..\venv\Scripts\python.exe" app.py
) else (
  echo venv not found. Create it first: python -m venv venv
  echo Then run: venv\Scripts\python.exe -m pip install -r requirements.txt
  pause
)
