@echo off
setlocal
cd /d "%~dp0"
set "READOUT_HOME=%~dp0"
set "PYTHONNOUSERSITE=1"
set "HF_HUB_OFFLINE=1"
set "HF_HUB_DISABLE_TELEMETRY=1"
echo ReadOut debug console. Log: "%~dp0readout.log"
"%~dp0runtime\python.exe" -m readout %*
echo.
echo Exit code %ERRORLEVEL%
pause
