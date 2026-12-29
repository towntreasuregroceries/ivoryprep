@echo off
REM ===================================================================
REM  IvoryPrep - one-click local backend (Windows)
REM
REM  Double-click this file.
REM    * Picks a Python that has prebuilt wheels (3.12 or 3.11).
REM      Python 3.13+ would need Microsoft C++ Build Tools to compile
REM      'ncls' (a transkun dependency), so we avoid it.
REM    * If you only have 3.13/3.14 but torch already works there, it
REM      keeps that environment and uses the ByteDance engine instead
REM      of downloading torch again.
REM    * Repairs/installs packages on every run (fast when fine).
REM    * Builds the player if dist\ is missing (needs Node.js).
REM    * Starts the server and opens http://localhost:8000 for you.
REM ===================================================================
cd /d "%~dp0"

REM Keep model weights (and the ByteDance checkpoint) inside the repo folder.
set "IVORYPREP_MODEL_DIR=%CD%\backend\models"

echo.
echo   IvoryPrep local backend
echo   -----------------------

where python >nul 2>nul
if errorlevel 1 (
  where py >nul 2>nul
  if errorlevel 1 (
    echo   [x] No Python found. Install Python 3.12 from python.org
    echo       and tick "Add python.exe to PATH", then run this file again.
    echo.
    pause
    exit /b 1
  )
)

set "MODE=full"
set "PYEXE="

REM ---------- 1. Which Python? ----------
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys;raise SystemExit(0 if sys.version_info[:2] in ((3,11),(3,12)) else 1)" >nul 2>nul
  if not errorlevel 1 (
    echo   Using existing .venv ^(supported Python^).
    goto :venv_ready
  )
  ".venv\Scripts\python.exe" -c "import torch" >nul 2>nul
  if not errorlevel 1 (
    echo   Existing .venv is on Python 3.13+ but torch already works there.
    echo   Keeping it and using the ByteDance engine ^(no big re-download^).
    set "MODE=safe"
    goto :venv_ready
  )
  echo   Existing .venv uses a Python version without prebuilt wheels - recreating.
  rmdir /s /q .venv
)

where py >nul 2>nul
if not errorlevel 1 (
  py -3.12 -c "import sys" >nul 2>nul
  if not errorlevel 1 (
    set "PYEXE=py -3.12"
    goto :make_venv
  )
  py -3.11 -c "import sys" >nul 2>nul
  if not errorlevel 1 (
    set "PYEXE=py -3.11"
    goto :make_venv
  )
)

python -c "import sys;raise SystemExit(0 if sys.version_info[:2] in ((3,11),(3,12)) else 1)" >nul 2>nul
if not errorlevel 1 (
  set "PYEXE=python"
  goto :make_venv
)

echo.
echo   [!] No Python 3.11/3.12 found.
echo       The best engine ^(Transkun V2^) needs one, because its 'ncls'
echo       dependency only ships prebuilt wheels for 3.11 and 3.12.
echo.
set "INSTALLPY="
set /p "INSTALLPY=  Install Python 3.12 now with winget? [y/N] "
if /i not "%INSTALLPY%"=="y" (
  echo.
  echo   Nothing changed. Install Python 3.12 from python.org and re-run this file.
  echo.
  pause
  exit /b 1
)
winget install -e --id Python.Python.3.12 --accept-source-agreements --accept-package-agreements
where py >nul 2>nul
py -3.12 -c "import sys" >nul 2>nul
if errorlevel 1 (
  echo.
  echo   [x] winget did not make Python 3.12 available in this window.
  echo       Close this window, open a new one and run this file again.
  echo.
  pause
  exit /b 1
)
set "PYEXE=py -3.12"

:make_venv
echo   Creating .venv with %PYEXE% ...
%PYEXE% -m venv .venv || goto :fail

:venv_ready
if not exist ".venv\Scripts\python.exe" goto :fail
call ".venv\Scripts\activate.bat" || goto :fail
python -m pip install --upgrade pip --quiet

REM ---------- 2. torch ----------
python -c "import torch" >nul 2>nul
if errorlevel 1 (
  echo   Installing torch with CUDA 11.8 wheels ^(GTX 10-series / Pascal^).
  echo   A few GB - the first run takes a while. Be patient.
  python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118 || goto :fail
)

REM ---------- 2b. Optional Gemini key (chord-name polish) ----------
REM Stored in backend\.env, which is git-ignored. Never committed, never logged.
if exist "backend\.env" goto :key_done
where more >nul 2>nul
echo.
echo   Optional: a Google Gemini API key lets the server tidy chord names after
echo   transcription ^(Viterbi guesses like "Ab9/Db" get reviewed against the notes^).
echo   Get one at https://aistudio.google.com/apikey - leave blank to skip.
set "GKEY="
set /p "GKEY=  Paste Gemini key (blank to skip): "
if not defined GKEY goto :key_done
echo GEMINI_API_KEY=%GKEY%> "backend\.env"
echo   Saved to backend\.env ^(git-ignored^).
:key_done

REM ---------- 3. pipeline packages (never needs a C++ compiler) ----------
echo   Checking the pipeline packages ^(numpy, fastapi, librosa, demucs...^)
python -m pip install -r backend\requirements-local.txt --quiet || goto :fail

REM ---------- 4. Accuracy engine: Transkun V2 in its own Python 3.11 ----------
REM  Transkun's 'ncls' dependency publishes Windows wheels only up to CPython 3.11,
REM  so a 3.12/3.13 main venv can never install it (it tries to compile C++). We
REM  build a small dedicated environment that owns torch CUDA + transkun and drive
REM  its console script as a subprocess - same GPU, no compiler, no touching main.
REM  Costs ~2.5 GB once. Skip with:  set IVORYPREP_SKIP_TRANSKUN=1
if /I "%IVORYPREP_SKIP_TRANSKUN%"=="1" goto :transkun_done
python scripts\transkun_available.py >nul 2>nul
if not errorlevel 1 (
  echo   Accuracy engine ready ^(Transkun V2^).
  goto :transkun_done
)
py -3.11 -c "import sys" >nul 2>nul
if errorlevel 1 (
  echo   [i] Python 3.11 not found - that is what the GPU accuracy engine needs.
  echo       Install it once ^(30 seconds^), then re-run this file:
  echo         winget install -e --id Python.Python.3.11
  echo       ByteDance will be used until then.
  goto :transkun_done
)
echo.
echo   ================================================================
echo    Building the GPU accuracy engine - ONE TIME, about 2.5 GB.
echo    This is the model that uses your NVIDIA card for note accuracy.
echo.
echo    Expect 10-45 minutes. The big download is torch CUDA and pip may
echo    sit silently for long stretches - that is NOT a freeze, it is a
echo    2.4 GB wheel arriving. Progress bars will appear below.
echo.
echo    You can safely leave this window alone. If you must stop, press
echo    Ctrl+C and re-run this file later; pip keeps what it finished.
echo    Started at %TIME%.  Want to practise now instead?
echo      set IVORYPREP_SKIP_TRANSKUN=1   then re-run this file.
echo   ================================================================
echo.
py -3.11 -m venv .venv311
if errorlevel 1 goto :transkun_failed
".venv311\Scripts\python.exe" -m pip install --upgrade pip --quiet
if errorlevel 1 goto :transkun_failed
echo   [1/2] torch + torchaudio CUDA 11.8 ... %TIME%
".venv311\Scripts\python.exe" -m pip install torch torchaudio ^
  --index-url https://download.pytorch.org/whl/cu118 ^
  --progress-bar on --no-input --retries 5 --timeout 60
if errorlevel 1 goto :transkun_failed
echo   [2/2] Transkun V2 ... %TIME%
".venv311\Scripts\python.exe" -m pip install -r backend\requirements-transkun.txt ^
  --progress-bar on --no-input --retries 5 --timeout 60
if errorlevel 1 goto :transkun_failed
".venv311\Scripts\python.exe" -c "import torch;print('   engine torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"
if exist ".venv311\Scripts\transkun.exe" goto :transkun_ready
goto :transkun_failed
:transkun_ready
echo.
echo   GPU accuracy engine ready at %TIME% - Transkun V2 will be used for the next song.
echo.
goto :transkun_done
:transkun_failed
echo.
echo   [!] The GPU accuracy engine could not be installed - ByteDance still works.
echo       Nothing is broken; you lose accuracy, not features.
echo       Re-run this file to retry (finished downloads are cached), or skip it:
echo         set IVORYPREP_SKIP_TRANSKUN=1
if exist ".venv311" rmdir /s /q ".venv311"
:transkun_done

REM ---------- 4b. YouTube: solver scripts + a JS runtime ----------
REM 2026 YouTube needs a JavaScript engine to unscramble formats. Deno via the pip
REM extra is zero-config; Node 22+ also works and serve.py detects it. Non-fatal.
echo   Checking YouTube support ^(yt-dlp + JavaScript runtime^)...
python -m pip install --upgrade --quiet "yt-dlp[default]" || echo   [i] yt-dlp upgrade failed - links may fail until it is updated.
python -m pip install --quiet "yt-dlp[deno]" 2>nul || echo   [i] Deno extra unavailable - Node.js 22+ will be used if present.
python -c "import shutil,subprocess,sys; n=shutil.which('node'); print('   node:', (subprocess.run([n,'--version'],capture_output=True,text=True).stdout.strip() if n else 'not found'))"

REM ---------- 5. verify ----------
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

python scripts\transkun_available.py >nul 2>nul
if errorlevel 1 (
  if "%MODE%"=="full" (
    echo   [!] No Transkun engine found - falling back to ByteDance.
    set "MODE=safe"
  )
) else (
  python scripts\transkun_available.py
)

if "%MODE%"=="safe" (
  python -c "import piano_transcription_inference" >nul 2>nul
  if errorlevel 1 (
    echo   Installing the ByteDance piano engine...
    python -m pip install piano-transcription-inference --quiet || goto :fail
  )
  REM That package imports audioread without declaring it (librosa 0.10 dropped it),
  REM so verify the import really works and repair it instead of failing mid-song.
  python -c "import piano_transcription_inference" >nul 2>nul
  if errorlevel 1 (
    echo   Repairing the ByteDance engine dependencies ^(audioread^)...
    python -m pip install audioread torchlibrosa mido --quiet
  )
  python -c "import piano_transcription_inference" >nul 2>nul
  if errorlevel 1 (
    echo   [!] The ByteDance engine still cannot import. Run this to see why:
    echo         .venv\Scripts\python -c "import piano_transcription_inference"
  ) else (
    echo   ByteDance engine ready.
    echo   Fetching the 165 MB piano checkpoint now ^(one time^) so your first song
    echo   does not sit at a download screen.
    pushd backend
    python -c "import ivoryprep_pipeline as P; P.ensure_bytedance_checkpoint()"
    popd
    if errorlevel 1 (
      echo   [i] Checkpoint not downloaded ^(offline?^) - the server will retry on the
      echo       first song, with progress in this window.
    )
  )
)

REM A package can quietly replace the CUDA torch build with the CPU one.
python -c "import torch;raise SystemExit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 (
  echo   [i] torch can't see the GPU right now - repairing the CUDA build once.
  python -m pip install --force-reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu118 || goto :fail
)
python -c "import torch;print('  GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"

REM ---------- 6. Player ----------
REM Always rebuild: `git pull` changes piano-practice-pwa\src, and a stale dist
REM silently serves an old UI (that is how an already-fixed bug kept reappearing).
where npm >nul 2>nul
if errorlevel 1 (
  if exist "piano-practice-pwa\dist\index.html" (
    echo   [i] Node.js missing - serving the existing dist as-is ^(may be outdated^).
    echo       Install Node.js from https://nodejs.org to keep it in sync.
    echo.
  ) else (
    echo   [i] Player not built and Node.js missing - the server runs without it.
    echo       Install Node.js from https://nodejs.org and re-run, or open
    echo       https://towntreasuregroceries.github.io/ivoryprep/ and paste the URL
    echo       printed below into its Server URL box.
    echo.
  )
) else (
  echo   Building the player ^(npm install + build^)...
  pushd piano-practice-pwa
  call npm install --silent || goto :buildfail
  call npm run build || goto :buildfail
  popd
  echo   Player built.
  echo.
)

REM ---------- 7. Start ----------
set "APP_ARG="
set "OPEN_ARG="
if exist "piano-practice-pwa\dist\index.html" (
  set "APP_ARG=--app piano-practice-pwa\dist"
  set "OPEN_ARG=--open"
)

set "TUNNEL_ARG="
where cloudflared >nul 2>nul
if errorlevel 1 (
  echo   [i] cloudflared not installed - no phone URL this run. PC only is unaffected.
  echo       For the phone later: winget install Cloudflare.cloudflared
  echo.
) else (
  set "TUNNEL_ARG=--tunnel"
)

echo   Engine: %MODE% mode. Keep this window open while you practise.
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
