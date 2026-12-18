@echo off
rem ------------------------------------------------------------
rem Isla one-click deploy - double-click to sync this checkout
rem (git HEAD) to the server and restart isla-qqbot.
rem Wraps automation/deploy.sh. bash is resolved from the Git for
rem Windows installation (via where git), NOT from PATH - PATH
rem "bash" can be WSL (System32\bash.exe), whose ssh has no key.
rem Targets (env vars):
rem   ISLA_DEPLOY_HOST  (required, e.g. user@your-server)
rem   ISLA_DEPLOY_DIR   (default /opt/isla)
rem 6 stages: remote backup -> git archive push -> VERSION ->
rem remote smoke+quick tests -> restart isla-qqbot -> health check.
rem The window stays open so you can read the full output.
rem ------------------------------------------------------------
setlocal
cd /d "%~dp0"

chcp 65001 >nul

where git >nul 2>nul
if errorlevel 1 (
  echo [deploy] git not found in PATH - install Git for Windows.
  pause
  exit /b 1
)

rem Resolve Git Bash from the git.exe location (avoid WSL bash on PATH)
set "BASH_EXE="
for /f "delims=" %%i in ('where git 2^>nul') do (
  if not defined BASH_EXE (
    for %%d in ("%%~dpi..") do (
      if exist "%%~fd\usr\bin\bash.exe" set "BASH_EXE=%%~fd\usr\bin\bash.exe"
      if not defined BASH_EXE if exist "%%~fd\bin\bash.exe" set "BASH_EXE=%%~fd\bin\bash.exe"
    )
  )
)
if not defined BASH_EXE (
  echo [deploy] Git Bash not found next to git.exe - reinstall Git for Windows.
  pause
  exit /b 1
)
for %%b in ("%BASH_EXE%") do set "BASH_DIR=%%~dpb"
set "PATH=%BASH_DIR%;%PATH%"
echo [deploy] bash: %BASH_EXE%

if not defined ISLA_DEPLOY_HOST (
  echo [deploy] ISLA_DEPLOY_HOST is not set ^(e.g. set ISLA_DEPLOY_HOST=user@your-server^).
  pause
  exit /b 1
)
set "TARGET_HOST=%ISLA_DEPLOY_HOST%"
if defined ISLA_DEPLOY_DIR (set "TARGET_DIR=%ISLA_DEPLOY_DIR%") else set "TARGET_DIR=/opt/isla (default)"
echo [deploy] host : %TARGET_HOST%
echo [deploy] dir  : %TARGET_DIR%
for /f "delims=" %%h in ('git rev-parse --short HEAD') do set "HEAD_SHORT=%%h"
echo [deploy] HEAD : %HEAD_SHORT% (git archive push)
echo [deploy] isla-qqbot will be RESTARTED on the server.
echo.
set "CONFIRM="
set /p CONFIRM=Deploy now? Type Y to continue, anything else cancels:
if /i not "%CONFIRM%"=="Y" (
  echo [deploy] cancelled - nothing was changed.
  pause
  exit /b 0
)

"%BASH_EXE%" automation/deploy.sh
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" (
  echo [deploy] FAILED rc=%RC% - server untouched or partially deployed,
  echo          see the stage output above. To restore the pre-deploy
  echo          backup, double-click rollback.bat
) else (
  echo [deploy] done: %HEAD_SHORT% deployed and healthy.
)
pause
endlocal
