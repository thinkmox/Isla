@echo off
rem ------------------------------------------------------------
rem Isla rollback - double-click to restore a pre-deploy backup
rem on the server and restart isla-qqbot.
rem Wraps automation/rollback.sh; needs Git Bash (bash) + ssh on
rem PATH. Targets (optional env overrides):
rem   ISLA_DEPLOY_HOST  (default user@your-server)
rem   ISLA_DEPLOY_DIR   (default /opt/isla)
rem Backups live at /tmp/isla-backup-*.tgz on the server (created
rem by deploy.bat / automation/deploy.sh stage 1).
rem ------------------------------------------------------------
setlocal
cd /d "%~dp0"

chcp 65001 >nul

where bash >nul 2>nul
if errorlevel 1 (
  echo [rollback] bash not found in PATH - install Git for Windows
  echo            and make sure its bin folder is on PATH.
  pause
  exit /b 1
)

if defined ISLA_DEPLOY_HOST (set "TARGET_HOST=%ISLA_DEPLOY_HOST%") else set "TARGET_HOST=user@your-server (default)"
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
  bash automation/rollback.sh
) else if not "%ANSWER%"=="" (
  echo [rollback] using backup: %ANSWER%
  bash automation/rollback.sh "%ANSWER%"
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
