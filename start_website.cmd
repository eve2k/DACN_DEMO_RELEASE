@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Xem README.md de cai dat moi truong Python truoc.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m src.api
pause
