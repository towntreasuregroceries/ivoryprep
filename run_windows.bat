@echo off
REM ===================================================================
REM  IvoryPrep - one-click local backend (Windows)
REM
REM  Double-click this file.
REM    * First run installs everything into .venv (a few GB, be patient).
REM    * It builds the player if dist\ is missing (needs Node.js).
REM    * It starts the server and opens http://localhost:8000 for you.
REM
REM  PC ONLY: nothing else to do - the browser window that opens is the
REM           app, already connected to this server.
REM  PHONE:   use the "HTTPS URL" it prints (requires cloudflared).
REM ===================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo.
echo   IvoryPrep local backend
echo   -----------------------

where python >nul 2>nul
if errorlevel 1 (
  echo   [x] Python not found on PATH.
  echo       Install Python 3.11 from python.org and tick "Add python.exe to PATH".
  echo.
  pause
  exit /b 1
)

REM ---------- 1. Python environment ----------
if not exist ".venv\Scripts\python.exe" (
  echo   First run - creating .venv and installing packages.
  echo   This downloads a few GB ^(torch cu118^) and takes a while. Be patient.
  echo.
  python -m venv .venv || goto :fail
  call ".venv\Scripts\activate.bat"
  python -m pip install --upgrade pip
  echo.
  echo   Installing torch with CUDA 11.8 wheels ^(GTX 10-series / Pascal^)...
  python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118 || goto :fail
  echo.
  echo   Installing the rest of the pipeline...
  python -m pip install -r backend\requirements-local.txt || goto :fail
) else (
  call ".venv\Scripts\activate.bat"
)

python -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 (
  echo.
  echo   [!] torch cannot see your GPU - it will run on the CPU instead: correct,
  echo       just much slower. To fix, reinstall with:
  echo       pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
  echo.
)

where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo   [!] ffmpeg is missing - install it with:  winget install Gyan.FFmpeg
  echo       ^(then close and reopen this window^)
  echo.
)

REM ---------- 2. Build the player if it isn't built ----------
if not exist "piano-practice-pwa\dist\index.html" (
  where npm >nul 2>nul
  if errorlevel 1 (
    echo   [!] The player isn't built yet and Node.js is missing.
    echo       Either install Node.js ^(https://nodejs.org^) and run this file again,
    echo       or skip this: open the hosted player instead -
    echo       https://towntreasuregroceries.github.io/ivoryprep/
    echo       and paste the URL printed below into its Server URL box.
    echo.
  ) else (
    echo   Building the player once ^(npm install + build^)...
    pushd piano-practice-pwa
    call npm install --silent || goto :buildfail
    call npm run build || goto :buildfail
    popd
    echo   Player built.
    echo.
  )
)

REM ---------- 3. Start the server ----------
set APP_ARG=
if exist "piano-practice-pwa\dist\index.html" set APP_ARG=--app piano-practice-pwa\dist

set TUNNEL_ARG=
set OPEN_ARG=
if exist "piano-practice-pwa\dist\index.html" set OPEN_ARG=--open

where cloudflared >nul 2>nul
if errorlevel 1 (
  echo   [i] cloudflared not installed - no phone URL this time.
  echo       PC only: that's fine, the player opens by itself.
  echo       For the phone: winget install Cloudflare.cloudflared
  echo.
) else (
  set TUNNEL_ARG=--tunnel
)

echo   Starting. Keep this window open while you practise.
echo.
python backend\serve.py %TUNNEL_ARG% %APP_ARG% %OPEN_ARG% %*
echo.
echo   Server stopped.
pause
exit /b 0

:buildfail
popd
echo.
echo   [x] Building the player failed. Scroll up for the npm error.
echo       The server was not started.
echo.
pause
exit /b 1

:fail
echo.
echo   [x] Install failed - scroll up for the error. Nothing was started.
echo.
pause
exit /b 1
