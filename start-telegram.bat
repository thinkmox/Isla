@echo off
rem ------------------------------------------------------------
rem Isla Telegram launcher - double-click to start the bot.
rem Needs "telegram_bot_token" in config.json (empty = refuse to
rem start). Keeps the window open on errors so you can read it.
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
  echo Add "telegram_bot_token" to config.json first, e.g.:
  echo   "telegram_bot_token": "123456:ABC-DEF..."
  pause
  exit /b 1
)

title Isla Telegram
python main.py --telegram

rem Keep the window open if the bot exited with an error
if errorlevel 1 (
  echo.
  echo [Isla Telegram] exited with an error.
  pause
)
endlocal
