@echo off
REM ===================================================================
REM  IvoryPrep - one-click local GPU backend (Windows)
REM  Double-click this file. First run installs everything, afterwards
REM  it just starts the server and prints the URL to paste into the app.
REM  By default it also serves the player, so http://localhost:8000
REM  works on the PC itself with no extra setup.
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

if not exist ".venv\Scripts\python.exe" (
  echo   First run - creating .venv and installing packages.
  echo   This downloads a few GB ^(torch cu118^) and takes a while. Be patient.
  echo.
  python -m venv .venv || goto :fail
  call ".venv\Scripts\activate.bat"
  python -m pip install --upgrade pip
  echo.
  echo   Installing torch with Pascal/CUDA 11.8 wheels ^(GTX 10-series^)...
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
  echo   [!] torch cannot see your GPU. Transcription will still work on the CPU,
  echo       just slowly. Reinstall with:
  echo       pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
  echo.
)

where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo   [!] ffmpeg is not on PATH - install it with:  winget install Gyan.FFmpeg
  echo       ^(close and reopen this window afterwards^)
  echo.
)

where cloudflared >nul 2>nul
if errorlevel 1 (
  echo   [!] cloudflared is not on PATH, so no public HTTPS URL.
  echo       Phone on the same Wi-Fi can still use http://^<this-pc-ip^>:8000
  echo       Install it with:  winget install Cloudflare.cloudflared
  echo.
)

REM Serve the built player too, if it exists (single origin = works on the PC
REM and on the phone's LAN address without mixed-content problems).
set APP_ARG=
if exist "piano-practice-pwa\dist\index.html" set APP_ARG=--app piano-practice-pwa\dist

echo   Starting server. Keep this window open while you practise.
echo   Paste the "HTTPS URL" below into the app when it appears.
echo.
python backend\serve.py --tunnel %APP_ARG% %*
echo.
echo   Server stopped.
pause
exit /b 0

:fail
echo.
echo   [x] Install failed - scroll up for the error. Nothing was started.
echo.
pause
exit /b 1
