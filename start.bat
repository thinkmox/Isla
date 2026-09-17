@echo off
rem ------------------------------------------------------------
rem Isla launcher - double-click to start the CLI chat.
rem Keeps the window open on errors so you can read the message.
rem ------------------------------------------------------------
setlocal
cd /d "%~dp0"

rem UTF-8 console + Python UTF-8 mode (Chinese input/output)
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

where python >nul 2>nul
if errorlevel 1 (
  echo [Isla] python not found in PATH.
  pause
  exit /b 1
)

if not exist config.json (
  echo [Isla] config.json not found in %CD%
  echo Create it first, e.g.:
  echo   {"provider": "deepseek", "model": "deepseek-v4-flash", "api_key": "sk-..."}
  pause
  exit /b 1
)

title Isla
python main.py

rem Keep the window open if the app exited with an error
if errorlevel 1 (
  echo.
  echo [Isla] exited with an error.
  pause
)
endlocal
