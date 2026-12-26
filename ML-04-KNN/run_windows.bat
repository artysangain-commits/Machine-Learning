@echo off
setlocal
cd /d "%~dp0"
if not exist "_data\household_power_consumption.txt" (
  echo Missing _data\household_power_consumption.txt
  echo Download and extract the Kaggle dataset first. See _data\README.md
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" py -3 -m venv .venv
if errorlevel 1 exit /b %errorlevel%
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 exit /b %errorlevel%
".venv\Scripts\python.exe" KNN_main.py
pause
