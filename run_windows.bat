@echo off
REM ===================================================================
REM  IvoryPrep - one-click local backend (Windows)
REM
REM  Double-click this file.
REM    * Repairs/installs the Python packages on every run (fast when fine).
REM    * Builds the player if dist\ is missing (needs Node.js).
REM    * Starts the server and opens http://localhost:8000 for you.
REM
REM  PC ONLY: nothing else to do - the browser window that opens is the
REM           app, already connected to this server.
REM  PHONE:   use the "HTTPS URL" it prints (needs cloudflared).
REM ===================================================================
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
REM NOTE: never skip this just because .venv exists. A half-finished install
REM (torch done, the rest missing) is exactly how "No module named fastapi"
REM happened before. pip is idempotent, so re-running is cheap when it is fine.
if not exist ".venv\Scripts\python.exe" (
  echo   Creating .venv ...
  python -m venv .venv || goto :fail
)

call ".venv\Scripts\activate.bat" || goto :fail
python -m pip install --upgrade pip --quiet

python -c "import torch" >nul 2>nul
if errorlevel 1 (
  echo   Installing torch with CUDA 11.8 wheels ^(GTX 10-series / Pascal^).
  echo   This is a few GB - the first run takes a while. Be patient.
  python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118 || goto :fail
)

echo   Checking the pipeline packages ^(numpy, fastapi, librosa, transkun, demucs...^)
python -m pip install -r backend\requirements-local.txt --quiet || goto :fail

python -c "import numpy, fastapi, uvicorn, librosa, pretty_midi, imageio_ffmpeg" >nul 2>nul
if errorlevel 1 (
  echo.
  echo   [x] The pipeline packages did not install correctly.
  echo       Run this by hand to see the real error:
  echo         .venv\Scripts\activate
  echo         pip install -r backend\requirements-local.txt
  echo.
  pause
  exit /b 1
)

REM A package in requirements-local.txt can quietly replace the CUDA torch build with
REM the CPU one. If that happened, put the CUDA wheels back once and re-check.
python -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 (
  echo   [i] torch can't see the GPU right now - repairing the CUDA build once.
  python -m pip install --force-reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu118 || goto :fail
)

python -c "import torch; print('  GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
python -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 (
  echo.
  echo   [warn] Still CPU only. Transcription works but is slow. Check the GPU driver,
  echo          and that this is the .venv python: .venv\Scripts\python -c "import torch"
  echo.
)

REM ffmpeg: serve.py bundles one from the imageio-ffmpeg wheel if nothing is on PATH.
where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo   [i] No system ffmpeg - the bundled one will be used automatically.
  echo       ^(Optional: winget install Gyan.FFmpeg for the system build.^)
  echo.
)

REM ---------- 2. Build the player if it isn't built ----------
if not exist "piano-practice-pwa\dist\index.html" (
  where npm >nul 2>nul
  if errorlevel 1 (
    echo   [i] The player isn't built and Node.js is missing, so the server will run
    echo       without it. Two options:
    echo         * install Node.js from https://nodejs.org and run this file again, or
    echo         * open https://towntreasuregroceries.github.io/ivoryprep/ and paste
    echo           the URL printed below into its Server URL box.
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

set OPEN_ARG=
if exist "piano-practice-pwa\dist\index.html" set OPEN_ARG=--open

set TUNNEL_ARG=
where cloudflared >nul 2>nul
if errorlevel 1 (
  echo   [i] cloudflared not installed - no phone URL this run. PC only is unaffected.
  echo       For the phone later: winget install Cloudflare.cloudflared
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
