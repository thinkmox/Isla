@echo off
rem ------------------------------------------------------------
rem Isla rollback - double-click to restore a pre-deploy backup
rem on the server and restart isla-qqbot.
rem Wraps automation/rollback.sh. bash is resolved from the Git
rem for Windows installation (via where git), NOT from PATH -
rem PATH "bash" can be WSL (System32\bash.exe), whose ssh has no
rem key. Targets (env vars):
rem   ISLA_DEPLOY_HOST  (required, e.g. user@your-server)
rem   ISLA_DEPLOY_DIR   (default /opt/isla)
rem Backups live at /tmp/isla-backup-*.tgz on the server (created
rem by deploy.bat / automation/deploy.sh stage 1).
rem ------------------------------------------------------------
setlocal
cd /d "%~dp0"

chcp 65001 >nul

where git >nul 2>nul
if errorlevel 1 (
  echo [rollback] git not found in PATH - install Git for Windows.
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
  echo [rollback] Git Bash not found next to git.exe - reinstall Git for Windows.
  pause
  exit /b 1
)
for %%b in ("%BASH_EXE%") do set "BASH_DIR=%%~dpb"
set "PATH=%BASH_DIR%;%PATH%"
echo [rollback] bash: %BASH_EXE%

if not defined ISLA_DEPLOY_HOST (
  echo [rollback] ISLA_DEPLOY_HOST is not set ^(e.g. set ISLA_DEPLOY_HOST=user@your-server^).
  pause
  exit /b 1
)
set "TARGET_HOST=%ISLA_DEPLOY_HOST%"
if defined ISLA_DEPLOY_DIR (set "TARGET_DIR=%ISLA_DEPLOY_DIR%") else set "TARGET_DIR=/opt/isla (default)"
echo [rollback] host : %TARGET_HOST%
echo [rollback] dir  : %TARGET_DIR%
echo [rollback] isla-qqbot will be STOPPED, restored, and STARTED.
echo.
echo Type Y  = restore the LATEST backup
echo Type a backup file name (e.g. isla-backup-20260920-030000.tgz)
echo          = restore that one
echo Anything else (or just Enter) = cancel
echo.
set "ANSWER="
set /p ANSWER=Your choice:
if /i "%ANSWER%"=="Y" (
  echo [rollback] using the latest backup.
  "%BASH_EXE%" automation/rollback.sh
) else if not "%ANSWER%"=="" (
  echo [rollback] using backup: %ANSWER%
  "%BASH_EXE%" automation/rollback.sh "%ANSWER%"
) else (
  echo [rollback] cancelled - nothing was changed.
  pause
  exit /b 0
)
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" (
  echo [rollback] FAILED rc=%RC% - see the stage output above.
) else (
  echo [rollback] done: server restored and healthy.
)
pause
endlocal
