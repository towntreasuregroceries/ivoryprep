#!/usr/bin/env python3
"""IvoryPrep local GPU backend.

Runs the exact same transcription pipeline as the free Colab notebook, but on
your own machine (a GTX 1080 / 8 GB VRAM is plenty). The phone app talks to it
through the same four endpoints the Colab tunnel exposes, so nothing in the
player changes.

    python backend/serve.py                 # LAN only: http://<pc-ip>:8000
    python backend/serve.py --tunnel        # + public HTTPS URL for mobile data
    python backend/serve.py --app path/to/dist --tunnel
                                            # also serves the app itself, so the
                                            # phone can hit one origin

Why --tunnel exists: GitHub Pages is HTTPS, and browsers refuse to call a plain
http://192.168.x.x backend from an HTTPS page ("mixed content"). A Cloudflare
quick tunnel gives you an https:// URL that reaches this PC from anywhere.
"""

import argparse
import base64
import json
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import traceback
import uuid
import webbrowser
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = ROOT / 'models'
DEFAULT_WORK_DIR = Path(os.getenv('IVORYPREP_WORK_DIR', str(ROOT / 'work')))
API_VERSION = 16


# --------------------------------------------------------------------------- #
# Pipeline loading (heavy imports stay lazy so /health answers instantly)
# --------------------------------------------------------------------------- #

_PIPELINE: Any = None
_PIPELINE_ERROR: Optional[str] = None
_PIPELINE_LOCK = threading.Lock()
GEMINI_MODEL_CHAIN_FALLBACK = (
    'gemini-3.5-flash-lite', 'gemini-3.1-flash-lite', 'gemini-2.5-flash-lite'
)
CONFIG: Dict[str, str] = {
    'model': 'auto',
    'separator': 'htdemucs_6s',
    'song_type': 'auto',
    'bitrate': '128k',
}


def load_env_file(path: Path) -> list:
    """Read KEY=VALUE lines into os.environ (never overrides a real env var).

    Lets you keep GEMINI_API_KEY in backend/.env (git-ignored) instead of typing
    it into the launcher or committing it.
    """
    loaded = []
    try:
        lines = path.read_text(encoding='utf-8').splitlines()
    except OSError:
        return loaded
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, _, value = line.partition('=')
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if not key or not value:
            continue
        if os.environ.get(key):
            continue
        os.environ[key] = value
        loaded.append(key)
    return loaded


def configure(**kwargs: str) -> None:
    """Set pipeline options before/after load; the module reads them as globals."""
    for key, value in kwargs.items():
        if value is not None:
            CONFIG[key] = value
    if _PIPELINE is not None:
        _PIPELINE.MODEL = CONFIG['model']
        _PIPELINE.SEPARATOR = CONFIG['separator']
        _PIPELINE.SONG_TYPE = CONFIG['song_type']
        _PIPELINE.STEM_BITRATE = CONFIG['bitrate']


def apply_api_keys() -> None:
    """Push keys loaded from .env into the pipeline module after import."""
    if _PIPELINE is None:
        return
    key = os.getenv('GEMINI_API_KEY', '').strip()
    if key and not getattr(_PIPELINE, 'GEMINI_API_KEY', ''):
        _PIPELINE.GEMINI_API_KEY = key


def load_pipeline() -> Any:
    """Import ivoryprep_pipeline once (torch + librosa take a few seconds)."""
    global _PIPELINE, _PIPELINE_ERROR
    if _PIPELINE is not None:
        return _PIPELINE
    with _PIPELINE_LOCK:
        if _PIPELINE is not None:
            return _PIPELINE
        try:
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            import ivoryprep_pipeline as pipeline  # noqa: PLC0415

            configure(**CONFIG)
            _PIPELINE = pipeline
            apply_api_keys()
            _PIPELINE_ERROR = None
        except Exception as exc:  # pragma: no cover - depends on the machine
            _PIPELINE_ERROR = f'{type(exc).__name__}: {exc}'
            raise
        return _PIPELINE


def device_report() -> Dict[str, Any]:
    info: Dict[str, Any] = {'torch': None, 'cuda': False, 'gpu': None, 'vramGb': None}
    try:
        import torch  # noqa: PLC0415

        info['torch'] = torch.__version__
        info['cuda'] = bool(torch.cuda.is_available())
        if info['cuda']:
            info['gpu'] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info['vramGb'] = round(props.total_memory / 1024**3, 1)
    except Exception as exc:
        info['error'] = f'{type(exc).__name__}: {exc}'
    return info


TOOL_NOTES: Dict[str, str] = {}


def ensure_tools(work_dir: Path) -> Dict[str, str]:
    """Make ffmpeg and transkun discoverable, including from a bare `python serve.py`.

    - The venv's Scripts folder is prepended to PATH, so the `transkun` console
      script resolves even when the venv was never activated.
    - If ffmpeg is not on PATH, the imageio-ffmpeg wheel (a pip dependency) is
      copied into <work>/bin as `ffmpeg` and that folder is prepended. That means
      a fresh Windows install transcribes without a manual winget step.
    """
    notes: Dict[str, str] = {}

    exe_dir = Path(sys.executable).parent
    for candidate in (exe_dir, exe_dir / 'Scripts'):
        if candidate.is_dir() and str(candidate) not in os.environ.get('PATH', ''):
            os.environ['PATH'] = f"{candidate}{os.pathsep}{os.environ.get('PATH', '')}"

    if shutil.which('ffmpeg') is None:
        try:
            import imageio_ffmpeg  # noqa: PLC0415

            src = Path(imageio_ffmpeg.get_ffmpeg_exe())
            shim_dir = work_dir / 'bin'
            shim_dir.mkdir(parents=True, exist_ok=True)
            target = shim_dir / ('ffmpeg.exe' if os.name == 'nt' else 'ffmpeg')
            if not target.exists() or target.stat().st_size != src.stat().st_size:
                shutil.copy2(src, target)
            os.chmod(target, 0o755)
            os.environ['PATH'] = f"{shim_dir}{os.pathsep}{os.environ.get('PATH', '')}"
            notes['ffmpeg'] = f'bundled ({target})'
        except Exception as exc:
            notes['ffmpeg'] = f'missing ({type(exc).__name__}: {exc})'
    else:
        notes['ffmpeg'] = f'system ({shutil.which("ffmpeg")})'

    # Transkun may live in its own Python 3.11 env (.venv311) because `ncls` has
    # no wheels past cp311 on Windows. Ask the pipeline rather than guessing.
    transkun = None
    try:
        import ivoryprep_pipeline as pipeline_mod  # noqa: PLC0415

        transkun = pipeline_mod.transkun_exe()
        if transkun:
            engine_scripts = str(Path(transkun).parent)
            if engine_scripts not in os.environ.get('PATH', ''):
                os.environ['PATH'] = f"{engine_scripts}{os.pathsep}{os.environ.get('PATH', '')}"
    except Exception:
        transkun = shutil.which('transkun')
    notes['transkun'] = transkun or 'missing'
    if transkun is None:
        try:
            import transkun  # noqa: F401, PLC0415

            notes['transkun'] = 'importable, but no console script on PATH'
        except Exception:
            pass

    TOOL_NOTES.clear()
    TOOL_NOTES.update(notes)
    return notes


def available_engines() -> Dict[str, bool]:
    """Which transcription engines can actually run here."""
    import importlib.util  # noqa: PLC0415

    transkun_ok = False
    try:
        import ivoryprep_pipeline as pipeline_mod  # noqa: PLC0415

        transkun_ok = pipeline_mod.transkun_exe() is not None
    except Exception:
        transkun_ok = shutil.which('transkun') is not None
    if not transkun_ok:
        try:
            transkun_ok = importlib.util.find_spec('transkun') is not None
        except Exception:
            transkun_ok = False
    try:
        bytedance_ok = importlib.util.find_spec('piano_transcription_inference') is not None
    except Exception:
        bytedance_ok = False
    return {'transkun': transkun_ok, 'bytedance': bytedance_ok}


ENGINE_IMPORT_ERROR: Dict[str, str] = {}


def engine_import_error(model: str) -> Optional[str]:
    """Import the engine for real and return a short error message if it breaks.

    find_spec() only proves a package exists. piano_transcription_inference, for
    example, imports `audioread` without declaring it, so a job would fail minutes
    in with a plain ModuleNotFoundError. Importing once here turns that into a
    startup message with the exact pip command.
    """
    if model in ENGINE_IMPORT_ERROR:
        return ENGINE_IMPORT_ERROR[model] or None
    try:
        if model == 'bytedance':
            import piano_transcription_inference  # noqa: F401, PLC0415
        elif model in ('auto', 'hybrid', 'transkun', 'transkun_no_ext'):
            if not available_engines()['transkun']:
                import transkun  # noqa: F401, PLC0415
        ENGINE_IMPORT_ERROR[model] = ''
        return None
    except Exception as exc:
        ENGINE_IMPORT_ERROR[model] = f'{type(exc).__name__}: {exc}'
        return ENGINE_IMPORT_ERROR[model]


def pip_hint_for(missing: Optional[str]) -> str:
    known = {'audioread': 'audioread', 'torchlibrosa': 'torchlibrosa', 'mido': 'mido'}
    package = known.get(missing or '', missing or '')
    return f'pip install {package}' if package else 'pip install -r backend/requirements-local.txt'


def resolve_model(requested: str, engines: Dict[str, bool]) -> str:
    """Downgrade to an engine that exists instead of failing on the first song."""
    needs_transkun = requested in ('auto', 'hybrid', 'transkun', 'transkun_no_ext')
    if needs_transkun and not engines['transkun'] and engines['bytedance']:
        return 'bytedance'
    if requested == 'bytedance' and not engines['bytedance'] and engines['transkun']:
        return 'auto'
    return requested


def missing_tools() -> list[str]:
    missing = []
    if shutil.which('ffmpeg') is None:
        missing.append('ffmpeg')
    if not available_engines()['transkun']:
        missing.append('transkun')
    return missing


# --------------------------------------------------------------------------- #
# YouTube: yt-dlp needs a JavaScript runtime in 2026, and a flagged IP gets a
# bot check. Both are diagnosable, so say which one it is instead of "failed".
# --------------------------------------------------------------------------- #

YTDLP_LAST_ERROR: Dict[str, str] = {}


def ytdlp_version() -> Optional[str]:
    try:
        import yt_dlp  # noqa: PLC0415

        return str(getattr(yt_dlp.version, '__version__', 'unknown'))
    except Exception:
        return None


def detect_js_runtime() -> Optional[list]:
    """Return the yt-dlp --js-runtimes arguments for a usable JS engine."""
    scripts = Path(sys.executable).parent
    for exe in (scripts / 'deno.exe', scripts / 'deno'):
        if exe.exists():
            return ['--js-runtimes', f'deno:{exe}']
    if shutil.which('deno'):
        return ['--js-runtimes', 'deno']
    node = shutil.which('node')
    if node:
        try:
            out = subprocess.run([node, '--version'], capture_output=True, text=True, timeout=10)
            major = int(out.stdout.strip().lstrip('v').split('.')[0])
            if major >= 22:
                return ['--js-runtimes', f'node:{node}']
        except Exception:
            pass
    return None


def youtube_capabilities() -> Dict[str, Any]:
    runtime = detect_js_runtime()
    return {
        'ytdlp': ytdlp_version(),
        'jsRuntime': runtime[1] if runtime else None,
        'cookiesFile': bool(os.getenv('IVORYPREP_YTDLP_COOKIES', '').strip()),
    }


def classify_youtube_failure(stderr: str) -> tuple:
    """Map yt-dlp output to (retryable, message-with-fix)."""
    low = (stderr or '').lower()
    if 'sign in to confirm' in low or 'login_required' in low or 'not a bot' in low:
        return True, (
            'YouTube wants a signed-in session for this request (bot check). '
            'Options: pass cookies once - set IVORYPREP_YTDLP_COOKIES to a cookies.txt, or run '
            '`yt-dlp --cookies-from-browser firefox URL` - or transcribe the MP3 instead.'
        )
    if 'no supported javascript runtime' in low or 'n challenge solving failed' in low:
        return False, (
            'yt-dlp needs a JavaScript runtime for YouTube. Install Deno '
            '(`pip install "yt-dlp[default,deno]"`) or Node.js 22+ and restart the server.'
        )
    if 'http error 403' in low:
        return True, (
            'YouTube returned 403 (expired signature/cookies). Update yt-dlp '
            '(`pip install -U "yt-dlp[default]"`) and retry.'
        )
    if 'requested format is not available' in low:
        return True, 'That link has no audio-only format; retrying with a different selector.'
    if any(k in low for k in ('private video', 'video unavailable', 'members-only',
                              'sign in to confirm your age', 'removed by the uploader')):
        return False, 'That video is private, age-restricted, region-locked or deleted - nothing can download it.'
    if 'unsupported url' in low:
        return False, 'That is not a link yt-dlp recognises. Paste a YouTube video or playlist URL.'
    return False, 'YouTube download failed: ' + (stderr or '').strip().splitlines()[-1][:200]


def download_youtube_audio(url: str, work_dir: Path) -> Path:
    """Download a YouTube link to WAV, trying the workarounds that actually work."""
    work_dir.mkdir(parents=True, exist_ok=True)
    common = [
        '--no-playlist', '--no-progress', '--no-warnings',
        '-x', '--audio-format', 'wav', '--audio-quality', '0',
        '-f', 'bestaudio/best',
        '-o', str(work_dir / '%(title).60s.%(ext)s'),
    ]
    runtime = detect_js_runtime()
    if runtime:
        common += runtime

    attempts: list = []
    cookies_file = os.getenv('IVORYPREP_YTDLP_COOKIES', '').strip()
    if cookies_file:
        attempts.append(('cookies file', ['--cookies', cookies_file]))
    attempts.append(('default clients', []))
    attempts.append(('mweb/tv clients', ['--extractor-args', 'youtube:player_client=default,mweb,tv']))
    for browser in ('firefox', 'chrome', 'edge'):
        attempts.append((f'{browser} cookies', ['--cookies-from-browser', browser]))

    last_message = 'YouTube download failed.'
    for label, extra in attempts:
        print(f'[youtube] trying {label}…', flush=True)
        proc = subprocess.run(
            [sys.executable, '-m', 'yt_dlp', *common, *extra, url],
            capture_output=True, text=True,
        )
        wavs = sorted(work_dir.glob('*.wav'))
        if proc.returncode == 0 and wavs:
            YTDLP_LAST_ERROR.clear()
            print(f'[youtube] downloaded via {label}: {wavs[0].name}', flush=True)
            return wavs[0]

        stderr = (proc.stderr or '') + (proc.stdout or '')
        retryable, last_message = classify_youtube_failure(stderr)
        print(f'[youtube] {label} failed: {last_message}', flush=True)
        if not retryable:
            break
    YTDLP_LAST_ERROR.clear()
    YTDLP_LAST_ERROR.update({'detail': last_message, 'url': url})
    raise RuntimeError(last_message)


# --------------------------------------------------------------------------- #
# Job store — one GPU job at a time, results kept in memory
# --------------------------------------------------------------------------- #

JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()
JOB_QUEUE: 'queue.Queue[tuple[str, Path, str]]' = queue.Queue()


def _set_job(job_id: str, **fields: Any) -> None:
    with JOBS_LOCK:
        JOBS.setdefault(job_id, {}).update(fields)


def _get_job(job_id: str) -> Dict[str, Any]:
    with JOBS_LOCK:
        return dict(JOBS.get(job_id) or {})


def new_job() -> str:
    job_id = uuid.uuid4().hex[:12]
    _set_job(job_id, status='running', startedAt=time_now())
    return job_id


def time_now() -> float:
    import time  # noqa: PLC0415

    return time.time()


def transcribe_audio(job_id: str, audio_path: Path, title: str) -> None:
    """Stems -> de-reverb -> Transkun -> SongData + backing track (+ piano stem)."""
    try:
        pipeline = load_pipeline()
        work = DEFAULT_WORK_DIR / job_id
        work.mkdir(parents=True, exist_ok=True)
        print(f'[job {job_id}] {audio_path.name} -> {work}', flush=True)

        mp3_orig = pipeline.to_mp3(audio_path, work / 'original.mp3', CONFIG['bitrate'])
        resolved = (
            pipeline.detect_song_type(audio_path)
            if CONFIG['song_type'] == 'auto'
            else CONFIG['song_type']
        )
        sep_used = 'none'
        piano_mp3: Optional[Path] = None
        if resolved == 'full_band' and CONFIG['model'] != 'yourmt3':
            raw_tx, _, _, sep_used = pipeline.separate_full_band(
                audio_path, work, separator=CONFIG['separator']
            )
            try:
                piano_mp3 = pipeline.to_mp3(raw_tx, work / 'isolated_piano.mp3', CONFIG['bitrate'])
            except Exception:
                piano_mp3 = None
        else:
            raw_tx = audio_path

        tx_wav = pipeline.normalize_wav_44k(raw_tx, work / 'tx_input_44k.wav')
        if hasattr(pipeline, 'LAST_TRANSCRIPTION_REPORT'):
            pipeline.LAST_TRANSCRIPTION_REPORT.clear()
        song = pipeline.transcribe_to_song_json(
            tx_wav, audio_path, work, title, CONFIG['model'], resolved, sep_used=sep_used
        )

        result: Dict[str, Any] = {
            'song': song,
            'detectedMode': resolved,
            'engine': f"local-{CONFIG['model']}",
            'bandAudioBase64': base64.b64encode(mp3_orig.read_bytes()).decode('ascii'),
            'report': dict(getattr(pipeline, 'LAST_TRANSCRIPTION_REPORT', {}) or {}),
        }
        if piano_mp3 is not None and piano_mp3.exists():
            result['pianoAudioBase64'] = base64.b64encode(piano_mp3.read_bytes()).decode('ascii')

        _set_job(job_id, status='done', result=result, finishedAt=time_now())
        rep = result.get('report') or {}
        print(
            f"[job {job_id}] done — {len(song['notes'])} notes at {song['bpm']} BPM ({resolved}, "
            f"separator={sep_used})",
            flush=True,
        )
        if rep:
            print(
                f"[job {job_id}] report: source={rep.get('sourceStem')} "
                f"rms={rep.get('pianoRms')} notes/s={rep.get('notesPerSecond')} "
                f"polyphonyRemoved={rep.get('polyphonyRemoved')} handMoves={rep.get('handMoves')} "
                f"maxSimultaneous={rep.get('maxSimultaneous')}",
                flush=True,
            )
    except Exception as exc:
        detail = f'{type(exc).__name__}: {exc}'
        if isinstance(exc, ModuleNotFoundError) and exc.name:
            hint = pip_hint_for(exc.name)
            detail += f' — this engine needs a package that is not installed. Fix: {hint}'
            print(f'[job {job_id}] missing package "{exc.name}" — fix: {hint}', flush=True)
        print(f'[job {job_id}] failed: {detail}', flush=True)
        traceback.print_exc()
        _set_job(job_id, status='error', detail=detail, finishedAt=time_now())


def worker_loop() -> None:
    while True:
        job_id, path, title = JOB_QUEUE.get()
        try:
            transcribe_audio(job_id, path, title)
        finally:
            JOB_QUEUE.task_done()


# --------------------------------------------------------------------------- #
# HTTP API — identical contract to the Colab tunnel / Modal app
# --------------------------------------------------------------------------- #

def build_app(static_dir: Optional[Path] = None):
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: PLC0415
    from fastapi.middleware.cors import CORSMiddleware  # noqa: PLC0415
    from fastapi.staticfiles import StaticFiles  # noqa: PLC0415
    from pydantic import BaseModel  # noqa: PLC0415

    api = FastAPI(title='IvoryPrep local GPU backend', version=str(API_VERSION))
    api.add_middleware(
        CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*']
    )

    class UrlReq(BaseModel):
        url: str
        song_type: str = 'auto'

    @api.get('/health')
    def health() -> Dict[str, Any]:
        return {
            'ok': True,
            'version': API_VERSION,
            'engine': 'local-gpu',
            'ready': _PIPELINE is not None,
            'pipelineError': _PIPELINE_ERROR,
            'missingTools': missing_tools(),
            'engines': available_engines(),
            'engineError': ENGINE_IMPORT_ERROR.get(CONFIG['model']) or None,
            'youtube': {**youtube_capabilities(), 'lastError': YTDLP_LAST_ERROR.get('detail')},
            'gemini': {
                'enabled': bool(os.getenv('GEMINI_API_KEY', '').strip()),
                'models': (_PIPELINE.GEMINI_MODEL_CHAIN if _PIPELINE is not None
                           else list(GEMINI_MODEL_CHAIN_FALLBACK)),
                'last': (getattr(_PIPELINE, 'GEMINI_LAST_STATUS', {}) if _PIPELINE else {}),
            },
            'tools': dict(TOOL_NOTES),
            'device': device_report(),
            'model': CONFIG['model'],
            'separator': CONFIG['separator'],
            'songType': CONFIG['song_type'],
            'colabTunnel': False,
            'localServer': True,
            'modes': ['auto', 'full_band', 'full_mix', 'solo_piano'],
        }

    @api.post('/transcribe-file-async')
    async def transcribe_file_async(
        file: UploadFile = File(...), song_type: str = Form('auto')
    ):
        if song_type and song_type != 'auto':
            configure(song_type=song_type)
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail='Uploaded audio file is empty.')
        job_id = new_job()
        suffix = Path(file.filename or 'upload.mp3').suffix or '.mp3'
        upload_path = DEFAULT_WORK_DIR / f'{job_id}_upload{suffix}'
        upload_path.parent.mkdir(parents=True, exist_ok=True)
        upload_path.write_bytes(raw)
        JOB_QUEUE.put((job_id, upload_path, Path(file.filename or 'song').stem))
        return {'jobId': job_id, 'status': 'queued'}

    @api.post('/transcribe-async')
    def transcribe_url_async(req: UrlReq):
        url = (req.url or '').strip()
        if not url:
            raise HTTPException(status_code=400, detail='Missing url.')
        job_id = new_job()

        def download_then_transcribe() -> None:
            work = DEFAULT_WORK_DIR / job_id
            work.mkdir(parents=True, exist_ok=True)
            try:
                wav_path = download_youtube_audio(url, work)
                transcribe_audio(job_id, wav_path, wav_path.stem)
            except Exception as exc:
                _set_job(job_id, status='error', detail=str(exc))

        threading.Thread(target=download_then_transcribe, daemon=True).start()
        return {'jobId': job_id, 'status': 'queued'}

    @api.get('/jobs/{job_id}')
    def job_status(job_id: str) -> Dict[str, Any]:
        job = _get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail='Unknown job id (server restarted?)')
        return job

    if static_dir is not None and static_dir.exists():
        api.mount('/', StaticFiles(directory=str(static_dir), html=True), name='app')
        print(f'Serving the player too: {static_dir}')

    return api


# --------------------------------------------------------------------------- #
# Startup helpers
# --------------------------------------------------------------------------- #

def lan_addresses() -> list[str]:
    addrs: set[str] = set()
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.connect(('8.8.8.8', 80))
        addrs.add(probe.getsockname()[0])
        probe.close()
    except Exception:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith('127.'):
                addrs.add(ip)
    except Exception:
        pass
    return sorted(addrs)


def start_tunnel(port: int) -> Optional[str]:
    exe = shutil.which('cloudflared')
    if exe is None:
        print(
            '\n[!] cloudflared not found, so no public HTTPS URL.\n'
            '    Install it (winget install Cloudflare.cloudflared) or download\n'
            '    cloudflared-windows-amd64.exe and add it to PATH, then re-run with --tunnel.\n'
        )
        return None
    proc = subprocess.Popen(
        [exe, 'tunnel', '--url', f'http://localhost:{port}'],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print('Starting Cloudflare quick tunnel…', flush=True)
    for _ in range(120):
        line = proc.stdout.readline() if proc.stdout else ''
        if not line:
            break
        match = re.search(r'https://[a-zA-Z0-9-]+\.trycloudflare\.com', line)
        if match:
            return match.group(0)
    return None


def main(argv: Optional[list[str]] = None) -> int:
    global DEFAULT_WORK_DIR

    try:  # keep progress visible even when output is redirected to a file
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    parser = argparse.ArgumentParser(description='IvoryPrep local GPU transcription backend')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--model', default='auto',
                        choices=['auto', 'hybrid', 'transkun', 'transkun_no_ext', 'bytedance', 'yourmt3'])
    parser.add_argument('--separator', default='htdemucs_6s', choices=['htdemucs_6s', 'bs_roformer_sw'])
    parser.add_argument('--song-type', default='auto', choices=['auto', 'solo_piano', 'full_band'])
    parser.add_argument('--bitrate', default='128k', choices=['96k', '128k', '192k'])
    parser.add_argument('--model-dir', default=str(DEFAULT_MODEL_DIR))
    parser.add_argument('--work-dir', default=str(DEFAULT_WORK_DIR))
    parser.add_argument('--app', default=None, help='path to the built PWA (piano-practice-pwa/dist)')
    parser.add_argument('--tunnel', action='store_true', help='expose an https:// trycloudflare URL')
    parser.add_argument('--open', action='store_true',
                        help='open the player in the default browser once the server is up')
    args = parser.parse_args(argv)

    os.environ.setdefault('IVORYPREP_MODEL_DIR', str(Path(args.model_dir).resolve()))
    DEFAULT_WORK_DIR = Path(args.work_dir).resolve()
    os.environ.setdefault('IVORYPREP_WORK_DIR', str(DEFAULT_WORK_DIR))
    DEFAULT_WORK_DIR.mkdir(parents=True, exist_ok=True)

    configure(
        model=args.model, separator=args.separator,
        song_type=args.song_type, bitrate=args.bitrate,
    )
    configure(**CONFIG)

    env_file = ROOT / '.env'
    loaded = load_env_file(env_file)
    if loaded:
        print(f"  .env       : loaded {', '.join(loaded)} from {env_file}")

    ensure_tools(DEFAULT_WORK_DIR)
    device = device_report()

    engines = available_engines()
    effective_model = resolve_model(CONFIG['model'], engines)
    if effective_model != CONFIG['model']:
        print(f"  [i] model '{CONFIG['model']}' is unavailable here -> using '{effective_model}'")
        configure(model=effective_model)
    print('=' * 64)
    print('IvoryPrep local backend')
    print(f"  torch      : {device.get('torch') or 'not installed'}")
    print(f"  cuda       : {device.get('cuda')}  {device.get('gpu') or ''} {device.get('vramGb') or ''}")
    print(f"  model      : {CONFIG['model']}   separator: {CONFIG['separator']}")
    print(f"  work dir   : {DEFAULT_WORK_DIR}")
    print(f"  engines    : transkun={'yes' if engines['transkun'] else 'no'} "
          f"bytedance={'yes' if engines['bytedance'] else 'no'}")

    engine_error = engine_import_error(CONFIG['model'])
    if engine_error:
        print(f"  [WARN] engine '{CONFIG['model']}' cannot load: {engine_error}")
        fallback = 'bytedance' if CONFIG['model'] != 'bytedance' else 'auto'
        print(f"         trying '{fallback}' instead")
        configure(model=fallback)
    yt = youtube_capabilities()
    if yt['ytdlp'] is None:
        print('  youtube    : yt-dlp not installed (pip install "yt-dlp[default]")')
    else:
        rt = yt['jsRuntime'] or 'NONE (install Deno or Node 22+)'
        print(f"  youtube    : yt-dlp {yt['ytdlp']} · js runtime {rt}")
    gemini_key = os.getenv('GEMINI_API_KEY', '').strip()
    if gemini_key:
        chain = os.getenv('GEMINI_MODEL') or ', '.join(GEMINI_MODEL_CHAIN_FALLBACK)
        print(f"  gemini     : enabled ({chain}) - chord polish after transcription")
    else:
        print('  gemini     : disabled (optional) - put GEMINI_API_KEY=... in backend/.env')
    print(f"  ffmpeg     : {TOOL_NOTES.get('ffmpeg', '?')}")
    print(f"  transkun   : {TOOL_NOTES.get('transkun', '?')}")
    tools = missing_tools()
    if 'ffmpeg' in tools:
        print('  [WARN] no ffmpeg — fix: pip install imageio-ffmpeg (or winget install Gyan.FFmpeg)')
    if not engines['transkun'] and not engines['bytedance']:
        print('  [WARN] no transcription engine installed yet — install one:')
        print('         pip install transkun                      (best; Python 3.11/3.12)')
        print('         pip install piano-transcription-inference (any Python, no compiler)')
    elif not engines['transkun']:
        if engine_import_error(CONFIG['model']):
            print("  [WARN] no working engine — install the missing package shown above")
        else:
            print('  [i] Transkun V2 not installed here — the ByteDance engine will be used.')
    print('=' * 64)

    threading.Thread(target=worker_loop, daemon=True).start()

    static_dir = None
    if args.app:
        static_dir = Path(args.app).resolve()
        if not static_dir.exists():
            print(f'[!] --app path does not exist: {static_dir} (skipping)')
            static_dir = None

    api = build_app(static_dir)

    print(f'  localhost  : http://localhost:{args.port}')
    if static_dir is not None:
        print(f'  PC only    : just open http://localhost:{args.port} — player AND API, no tunnel')
    else:
        for ip in lan_addresses():
            print(f'  LAN URL    : http://{ip}:{args.port}')

    if args.tunnel:
        url = start_tunnel(args.port)
        if url:
            print('\n' + '=' * 64)
            print('HTTPS URL (works on mobile data) — paste into IvoryPrep:')
            print(f'   {url}')
            print('   drawer -> Advanced: live server transcription -> Server URL')
            print('=' * 64 + '\n')

    missing_pkgs = []
    for module in ('fastapi', 'uvicorn'):
        try:
            __import__(module)
        except ImportError:
            missing_pkgs.append(module)
    if missing_pkgs:
        print(f"\n[x] Missing Python package(s): {', '.join(missing_pkgs)}")
        print('    Fix: pip install -r backend/requirements-local.txt')
        print('    (or just run run_windows.bat, which installs them into .venv)')
        return 1

    import uvicorn  # noqa: PLC0415

    if args.open:
        target = f'http://localhost:{args.port}'
        threading.Timer(1.5, lambda: webbrowser.open(target)).start()

    uvicorn.run(api, host=args.host, port=args.port, log_level='warning')
    return 0


if __name__ == '__main__':
    sys.exit(main())
