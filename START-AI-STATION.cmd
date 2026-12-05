@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>nul
if %errorlevel%==0 (
  python run-station.py %*
  exit /b %errorlevel%
)
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 run-station.py %*
  exit /b %errorlevel%
)
echo Python 3.10+ not found on PATH. Install Python or run the packaged AI-Station.exe.
pause
exit /b 1
