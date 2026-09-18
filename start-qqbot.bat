@echo off
rem ------------------------------------------------------------
rem Isla official QQBot launcher - double-click to start the bot.
rem Needs "qqbot_app_id" and "qqbot_client_secret" in config.json
rem (either empty = refuse to start). Both come from the Tencent
rem Open Platform bot console at q.qq.com. If the gateway is not
rem reachable yet, Isla keeps retrying every few seconds.
rem Keeps the window open on errors so you can read it.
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
  echo Add "qqbot_app_id" and "qqbot_client_secret" to config.json first, e.g.:
  echo   "qqbot_app_id": "1111222233",
  echo   "qqbot_client_secret": "your-app-secret"
  pause
  exit /b 1
)

title Isla QQBot
python main.py --qqbot

rem Keep the window open if the bot exited with an error
if errorlevel 1 (
  echo.
  echo [Isla QQBot] exited with an error.
  pause
)
endlocal
