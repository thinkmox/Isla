@echo off
rem ------------------------------------------------------------
rem Isla QQ Bot launcher - double-click to start the bot.
rem Needs "qq_ws_url" and "qq_bot_uin" in config.json (either
rem empty = refuse to start). NapCat must be reachable at the
rem ws:// address (e.g. ws://localhost:3001); if it is not up
rem yet, Isla keeps retrying every few seconds.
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
  echo Add "qq_ws_url" and "qq_bot_uin" to config.json first, e.g.:
  echo   "qq_ws_url": "ws://localhost:3001",
  echo   "qq_bot_uin": "123456789"
  pause
  exit /b 1
)

title Isla QQ
python main.py --qq

rem Keep the window open if the bot exited with an error
if errorlevel 1 (
  echo.
  echo [Isla QQ] exited with an error.
  pause
)
endlocal
