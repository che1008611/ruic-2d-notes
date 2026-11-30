@echo off
setlocal
cd /d "%~dp0"

set "PORT=8796"
set "PAGE=http://127.0.0.1:%PORT%/avatar.html"

where node >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Node.js not found in PATH. Install Node.js first.
  pause
  exit /b 1
)

call :portcheck
if not errorlevel 1 goto open

echo Starting RuiC-2D server on port %PORT% ...
start "RuiC-2D server" cmd /k node server.mjs

for /l %%i in (1,1,25) do (
  ping -n 2 127.0.0.1 >nul
  call :portcheck
  if not errorlevel 1 goto open
)

echo [ERROR] Server did not answer on port %PORT%.
echo Check the "RuiC-2D server" window for details.
pause
exit /b 1

:open
start "" "%PAGE%"
exit /b 0

:portcheck
powershell -NoProfile -Command "if(Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction SilentlyContinue){exit 0}else{exit 1}" >nul 2>&1
exit /b %errorlevel%
