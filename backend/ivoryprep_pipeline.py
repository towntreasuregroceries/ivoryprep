"""IvoryPrep neural piano-transcription pipeline.

This module is the *single source of truth* for the transcription stack. It is
loaded verbatim by the Colab notebook (section 5) and imported by the local GPU
server (``backend/serve.py``), so a phone talking to Colab and a phone talking to
your own PC get byte-identical results.

Pipeline: ffmpeg normalise -> (optional) BS-RoFormer/demucs stem separation ->
de-reverb -> Transkun V2 (+ optional ByteDance fusion) -> PM2S tempo/meter/key ->
pedal sustain -> hand split -> Viterbi chords -> SongData JSON.

Environment overrides
---------------------
IVORYPREP_MODEL_DIR    where model weights live (default /content/ivoryprep/models)
IVORYPREP_WORK_DIR     scratch space (default /content/ivoryprep/work)
IVORYPREP_TRANSKUN_DIR Transkun V2 Aug weights+conf directory
IVORYPREP_YOURMT3_DIR  YourMT3+ checkout (optional)
PM2S_ENABLED           1/0, disable the PM2S tempo/meter/key head
GEMINI_API_KEY         optional; only used for symbolic chord polish

Generated from IvoryPrep_0Bob_Pipeline.ipynb cell "5. Helper Functions".
Regenerate with: python3 scripts/sync_pipeline_module.py
"""
import hashlib, json, math, os, re, shutil, subprocess, sys, urllib.error, urllib.request
from pathlib import Path
import librosa, numpy as np, pretty_midi, torch

MODEL_ROOT = Path(os.getenv('IVORYPREP_MODEL_DIR', '/content/ivoryprep/models'))
WORK_ROOT = Path(os.getenv('IVORYPREP_WORK_DIR', '/content/ivoryprep/work'))

TRANSKUN_V2_AUG_DIR = Path(os.getenv('IVORYPREP_TRANSKUN_DIR', str(MODEL_ROOT / 'transkun_v2_aug')))
TRANSKUN_V2_AUG_SHA256 = '8bd6b4b5ddf9ce8c5f296a57859eec9f166cd337c35245ec2a2576d90be68c4c'
YOURMT3_DIR = Path(os.getenv('IVORYPREP_YOURMT3_DIR', str(MODEL_ROOT / 'YourMT3')))

# Defaults for the values the notebook defines in its settings cell (2) and its
# file-handling cell (8). Without them the module is unusable outside Colab:
# transcribe_to_song_json() calls slugify() on its first line, so a missing
# definition fails a job *after* the expensive separation + transcription work.
STEM_BITRATE = os.getenv('IVORYPREP_BITRATE', '128k')
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY', '')
SAVE_TO_GOOGLE_DRIVE = False  # Colab-only convenience; never set by the server


def slugify(name: str) -> str:
    """Short, filesystem-safe song slug (identical to the notebook's version)."""
    s = re.sub(r'[^a-zA-Z0-9]+', '-', name.lower()).strip('-')
    return s[:64] or 'song'


# Optional upgrades (all guarded; the pipeline auto-falls back when absent)
DEREVERB_MODEL = 'dereverb_echo_mbr_fused'
PM2S_ENABLED = os.getenv('PM2S_ENABLED', '1').strip().lower() not in ('0', 'false', 'off')

def to_mp3(src: Path, dst: Path, bitrate: str = '128k') -> Path:
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(src), '-b:a', bitrate, str(dst)], check=True)
    return dst

def normalize_wav_44k(src: Path, dst: Path) -> Path:
    subprocess.run([
        'ffmpeg', '-y', '-loglevel', 'error', '-i', str(src),
        '-ar', '44100', '-ac', '2', '-sample_fmt', 's16', str(dst)
    ], check=True)
    return dst

def find_v2_aug():
    if not TRANSKUN_V2_AUG_DIR.exists():
        return None
    pts = sorted(TRANSKUN_V2_AUG_DIR.rglob('*.pt'))
    confs = sorted(TRANSKUN_V2_AUG_DIR.rglob('*.conf'))
    if not pts or not confs:
        return None
    for pt in pts:
        h = hashlib.sha256()
        with pt.open('rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                h.update(chunk)
        if h.hexdigest() == TRANSKUN_V2_AUG_SHA256:
            local = sorted(pt.parent.glob('*.conf'))
            return pt, (local[0] if local else confs[0])
    return None

def detect_song_type(audio_path: Path):
    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    win_len = min(len(y), int(20 * sr))
    if len(y) > win_len:
        hop = max(1, int(2 * sr))
        best_pos, best_rms = 0, -1.0
        for pos in range(0, len(y) - win_len + 1, hop):
            seg = y[pos:pos + win_len]
            rms = float(np.sqrt(np.mean(seg * seg)))
            if rms > best_rms:
                best_rms, best_pos = rms, pos
        clip = y[best_pos:best_pos + win_len]
    else:
        clip = y
    y_harm, y_perc = librosa.effects.hpss(clip)
    perc_ratio = float(np.sqrt(np.mean(y_perc * y_perc))) / (
        float(np.sqrt(np.mean(y_harm * y_harm))) + float(np.sqrt(np.mean(y_perc * y_perc))) + 1e-8
    )
    flatness = float(np.median(librosa.feature.spectral_flatness(y=clip)))
    chosen = 'full_band' if (perc_ratio >= 0.28 or flatness >= 0.012) else 'solo_piano'
    print(f'Auto-detected mode: {chosen} (perc_ratio={perc_ratio:.3f}, flatness={flatness:.5f})')
    return chosen

def _run_bs_roformer_sw_6stem(norm_wav: Path, sep_root: Path):
    """Run BS-RoFormer-SW (6-stem: vocals, drums, bass, guitar, piano, other)."""
    in_dir = sep_root / 'roformer_in'
    out_dir = sep_root / 'roformer_sw'
    shutil.rmtree(in_dir, ignore_errors=True)
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(norm_wav, in_dir / norm_wav.name)
    print('Running BS-RoFormer-SW 6-stem separation (cleaner piano stem)...')
    r = subprocess.run([
        'bs-roformer-infer',
        '--input_folder', str(in_dir),
        '--output_folder', str(out_dir),
    ])
    if r.returncode != 0:
        return None
    # Locate piano stem written by bs-roformer-infer
    stem_files = list(out_dir.rglob('*.wav'))
    piano_cands = [p for p in stem_files if 'piano' in p.stem.lower()]
    if not piano_cands:
        return None
    stem_map = {}
    for s in ('piano', 'other', 'bass', 'guitar', 'drums', 'vocals'):
        matches = [p for p in stem_files if s in p.stem.lower() and 'instrumental' not in p.stem.lower()]
        if matches:
            stem_map[s] = matches[0]
    print('BS-RoFormer-SW stems ready:', sorted(stem_map.keys()))
    return stem_map

def separate_full_band(audio_path: Path, song_out: Path, separator: str = 'bs_roformer_sw'):
    sep_root = song_out / 'stems'
    sep_root.mkdir(parents=True, exist_ok=True)
    norm_wav = normalize_wav_44k(audio_path, song_out / 'input_44k.wav')
    stem_map = None
    sep_used = 'htdemucs_6s'

    if separator == 'bs_roformer_sw':
        try:
            stem_map = _run_bs_roformer_sw_6stem(norm_wav, sep_root)
            if stem_map and 'piano' in stem_map:
                sep_used = 'BS-RoFormer-SW'
        except Exception as exc:
            print(f'BS-RoFormer-SW skipped ({exc}); falling back to htdemucs_6s.')

    if stem_map is None:
        device_flag = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f'Running htdemucs_6s 6-stem separation on {device_flag}...')
        subprocess.run(['demucs', '-n', 'htdemucs_6s', '--shifts', '0', '-d', device_flag, '-o', str(sep_root), str(norm_wav)], check=True)
        stem_dir = sep_root / 'htdemucs_6s' / norm_wav.stem
        stem_map = {p.stem.lower(): p for p in stem_dir.glob('*.wav')}

    piano_wav = stem_map.get('piano')
    other_wavs = [p for k, p in stem_map.items() if k != 'piano' and p.exists()]
    piano_mp3 = to_mp3(piano_wav, song_out / 'isolated_piano.mp3', STEM_BITRATE) if piano_wav and piano_wav.exists() else None
    band_mp3 = song_out / 'band_minus_piano.mp3'
    if other_wavs:
        inputs = []
        for ow in other_wavs:
            inputs += ['-i', str(ow)]
        filt = f'amix=inputs={len(other_wavs)}:normalize=0'
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', *inputs, '-filter_complex', filt, '-b:a', STEM_BITRATE, str(band_mp3)], check=True)

    # De-reverb the extracted piano stem: hall/live tails make Transkun hear
    # decaying chords as new note attacks or C7 shimmer.
    if piano_wav and piano_wav.exists():
        dereverb_out = dereverb_wav(piano_wav, song_out / 'piano_dereverb.wav')
        if dereverb_out is not None:
            piano_wav = dereverb_out
            print('De-reverb pass applied to piano stem.')

    # Feed Transkun the clean piano stem as the primary (usually sole) source.
    # Blending other.wav/bass.wav feeds vocals/choir/pads/cymbals into Transkun
    # (trained strictly on solo acoustic piano) -> machine-gun slivers & hallucinated chords.
    # A tiny rescue blend is kept only when the splitter muted the keys entirely.
    weights = [('piano', 1.0)]
    if piano_wav and wav_rms(piano_wav) < 0.008:
        for rescue_name, rescue_gain in (('other', 0.12), ('bass', 0.08)):
            if rescue_name in stem_map and stem_map[rescue_name].exists():
                weights.append((rescue_name, rescue_gain))
    weighted = [(stem_map[n], g) for n, g in weights if n in stem_map and stem_map[n].exists()]
    if len(weighted) > 1:
        harm_wav = song_out / 'harmonic_mix.wav'
        cmd = ['ffmpeg', '-y', '-loglevel', 'error']
        parts, labels = [], []
        for i, (wp, g) in enumerate(weighted):
            cmd += ['-i', str(wp)]
            parts.append(f'[{i}:a]volume={g}[s{i}]')
            labels.append(f'[s{i}]')
        fc = ';'.join(parts) + f";{''.join(labels)}amix=inputs={len(weighted)}:normalize=0:dropout_transition=0,alimiter=limit=0.98:level=disabled[out]"
        cmd += ['-filter_complex', fc, '-map', '[out]', '-ar', '44100', '-ac', '2', '-sample_fmt', 's16', str(harm_wav)]
        subprocess.run(cmd, check=True)
        LAST_TRANSCRIPTION_REPORT.update({
            'sourceStem': 'rescue blend (piano + other + bass)',
            'pianoRms': round(wav_rms(piano_wav), 4) if piano_wav and piano_wav.exists() else None,
            'stemCount': len(stem_map),
        })
        return harm_wav, piano_mp3, band_mp3, sep_used
    LAST_TRANSCRIPTION_REPORT.update({
        'sourceStem': 'isolated piano stem' if piano_wav and piano_wav.exists() else 'normalised input',
        'pianoRms': round(wav_rms(piano_wav), 4) if piano_wav and piano_wav.exists() else None,
        'stemCount': len(stem_map),
    })
    return (piano_wav if piano_wav and piano_wav.exists() else norm_wav), piano_mp3, band_mp3, sep_used

_REPO_ROOT = Path(__file__).resolve().parent.parent

# Transkun's `ncls` dependency publishes Windows wheels only up to CPython 3.11,
# so a machine whose main venv is 3.12/3.13 cannot install it in-process. The
# launcher therefore builds a small dedicated environment (.venv311) with torch
# CUDA + transkun, and we drive its console script as a subprocess. That keeps
# the GPU accuracy engine available without touching the main interpreter.
ENGINE_VENV_NAMES = (
    os.getenv('IVORYPREP_ENGINE_VENV', '').strip(),
    '.venv311',
    '.venv312',
)


def transkun_exe() -> 'str | None':
    """Absolute path to a runnable `transkun` console script, or None."""
    candidates = []
    explicit = os.getenv('IVORYPREP_TRANSKUN_EXE', '').strip()
    if explicit:
        candidates.append(Path(explicit))
    for name in ENGINE_VENV_NAMES:
        if not name:
            continue
        scripts = _REPO_ROOT / name / ('Scripts' if os.name == 'nt' else 'bin')
        candidates.append(scripts / ('transkun.exe' if os.name == 'nt' else 'transkun'))
    found = shutil.which('transkun')
    if found:
        candidates.append(Path(found))
    for cand in candidates:
        try:
            if cand.exists():
                return str(cand)
        except OSError:
            continue
    return None


def transkun_python() -> 'str | None':
    """Interpreter of the engine venv (used for `python -m transkun` fallbacks)."""
    exe = transkun_exe()
    if not exe:
        return None
    path = Path(exe)
    scripts = path.parent
    for name in ('python.exe', 'python'):
        cand = scripts / name
        if cand.exists():
            return str(cand)
    return None


def run_transkun(wav_path: Path, mid_path: Path, use_no_ext: bool = False):
    device_flag = 'cuda' if torch.cuda.is_available() else 'cpu'
    exe = transkun_exe() or 'transkun'
    if exe != 'transkun' and '.venv' in exe:
        print(f'Using the dedicated GPU engine environment: {Path(exe).parent.parent.name}')
    cmd = [exe, str(wav_path), str(mid_path), '--device', device_flag]
    v2_aug = None if use_no_ext else find_v2_aug()
    if v2_aug is not None:
        cmd += ['--weight', str(v2_aug[0]), '--conf', str(v2_aug[1])]
        label = 'Transkun V2 Aug'
        already_pedal_extended = True
    else:
        label = 'Transkun V2 No-Ext'
        already_pedal_extended = False
    LAST_TRANSCRIPTION_REPORT['engineEnv'] = (
        Path(exe).parent.parent.name if exe != 'transkun' and '.venv' in exe else 'main venv'
    )
    print(f'Running {label} on {device_flag}...')
    subprocess.run(cmd, check=True)
    return label, already_pedal_extended

BYTEDANCE_CKPT_NAME = 'CRNN_note_F1=0.9677_pedal_F1=0.9186.pth'
BYTEDANCE_CKPT_URL = (
    'https://zenodo.org/record/4034264/files/'
    'CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1'
)
BYTEDANCE_CKPT_MIN_BYTES = 160_000_000  # the package's own sanity threshold


def find_bytedance_checkpoint():
    """Locate the ByteDance weights: our model dir first, then the package default."""
    candidates = [
        MODEL_ROOT / 'bytedance' / BYTEDANCE_CKPT_NAME,
        Path(os.path.expanduser('~')) / 'piano_transcription_inference_data'
        / 'note_F1=0.9677_pedal_F1=0.9186.pth',
    ]
    for cand in candidates:
        try:
            if cand.exists() and cand.stat().st_size >= BYTEDANCE_CKPT_MIN_BYTES:
                return cand
        except OSError:
            continue
    return None


def ensure_bytedance_checkpoint() -> Path:
    """Download the ~165 MB ByteDance checkpoint with Python, not `wget`.

    piano_transcription_inference fetches its own weights via
    `os.system('wget -O ...')`, which does not exist on Windows, so the engine
    imported fine and then died with FileNotFoundError on the first song. We
    download it ourselves (cross-platform, one-time, cached in the model dir) and
    hand the path to PianoTranscription.
    """
    found = find_bytedance_checkpoint()
    if found is not None:
        return found

    dest = MODEL_ROOT / 'bytedance' / BYTEDANCE_CKPT_NAME
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + '.part')
    print(f'Downloading the ByteDance piano checkpoint (~165 MB, one time) to {dest}')

    done = {'bytes': 0}

    def _progress(block_count, block_size, total_size):
        done['bytes'] = block_count * block_size
        if total_size and total_size > 0:
            pct = min(100, int(done['bytes'] * 100 / total_size))
            step = pct // 20
            if step != done.get('step'):
                done['step'] = step
                print(f'  … {pct}% of {total_size / 1e6:.0f} MB', flush=True)

    try:
        urllib.request.urlretrieve(BYTEDANCE_CKPT_URL, tmp, reporthook=_progress)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            'Could not download the ByteDance piano checkpoint. '
            f'Grab it manually and save it as {dest}\n'
            f'  URL: {BYTEDANCE_CKPT_URL}\n'
            f'  reason: {type(exc).__name__}: {exc}'
        ) from exc

    if tmp.stat().st_size < BYTEDANCE_CKPT_MIN_BYTES:
        size = tmp.stat().st_size
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f'ByteDance checkpoint download is too small ({size} bytes, expected ~165 MB). '
            f'Delete it and retry, or download manually: {BYTEDANCE_CKPT_URL}'
        )
    os.replace(tmp, dest)
    print(f'Checkpoint saved: {dest}')
    return dest


def run_bytedance(wav_path: Path, mid_path: Path):
    from piano_transcription_inference import PianoTranscription, sample_rate
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    checkpoint = ensure_bytedance_checkpoint()
    print(f'Running ByteDance piano_transcription_inference on {device}...')
    audio, _ = librosa.load(str(wav_path), sr=sample_rate, mono=True)
    transcriptor = PianoTranscription(device=device, checkpoint_path=str(checkpoint))
    transcriptor.transcribe(audio, str(mid_path))
    return 'ByteDance', False

def run_yourmt3_piano(audio_path: Path, mid_path: Path):
    """Extract piano/keyboard tracks from a full-band mix via YourMT3+ Space."""
    if not (YOURMT3_DIR / 'app.py').exists():
        return None
    try:
        sys.path.insert(0, str(YOURMT3_DIR))
        sys.path.insert(0, str(YOURMT3_DIR / 'amt' / 'src'))
        import app as ymt3_app
        if hasattr(ymt3_app, 'transcribe'):
            out_mid = ymt3_app.transcribe(str(audio_path))
            if out_mid and Path(out_mid).exists():
                # Keep piano/keys programs (GM 0..7) if present; otherwise keep all non-drum tracks
                pm_in = pretty_midi.PrettyMIDI(str(out_mid))
                pm_out = pretty_midi.PrettyMIDI()
                keys = [i for i in pm_in.instruments if not i.is_drum and 0 <= i.program <= 7]
                chosen = keys if keys else [i for i in pm_in.instruments if not i.is_drum]
                if not chosen:
                    return None
                pm_out.instruments.extend(chosen)
                pm_out.write(str(mid_path))
                return 'YourMT3+', False
    except Exception as exc:
        print(f'YourMT3+ failed ({exc}); falling back to BS-RoFormer-SW + Hybrid.')
    return None

def dereverb_wav(src: Path, dst: Path, model: str = DEREVERB_MODEL) -> Path | None:
    """Optional de-reverb pass (python-audio-separator / UVR5 dereverb model).

    Reverb-drenched songs (live gospel, hall-recorded ballads) make Transkun hear
    decaying chords as new note attacks or C7 shimmer. Removing room/hall tails
    stops that. Returns None (no-op) when the package/model is unavailable.
    """
    try:
        from audio_separator.separator import Separator
    except Exception:
        return None
    try:
        sep = Separator(output_dir=str(dst.parent), output_format='wav')
        out_files = sep.separate(str(src), model_name=model)
        if not out_files:
            return None
        wavs = [Path(f) for f in out_files if str(f).lower().endswith('.wav')]
        if not wavs:
            return None
        if wavs[0] != dst:
            wavs[0].replace(dst)
        return dst
    except Exception as exc:
        print(f'De-reverb skipped ({exc}); keeping original piano stem.')
        return None


def wav_rms(path: Path) -> float:
    try:
        y, _ = librosa.load(str(path), sr=22050, mono=True)
        return float(np.sqrt(np.mean(y * y))) if len(y) else 0.0
    except Exception:
        return 0.0


def merge_retrigger_slivers(inst_notes: list[dict]) -> list[dict]:
    """Merge shattered sustained notes while preserving real re-strikes, grace notes & arpeggios.

    Transkun's No-Pedal-Ext checkpoint leaves key-lift offsets separate from CC64
    pedal events, so every sustained tail gets chopped into micro-retriggers.
    Rules:
      * Fragmented re-trigger (MERGE): same pitch, gap < 0.065s, and the second
        onset isn't clearly louder than the first (next.vel <= prev.vel + 10).
      * Real grace note (KEEP): different pitch, short duration (0.03-0.12s),
        immediately followed (< 0.04s) by a nearby target pitch that is equal/louder.
      * Real arpeggio (KEEP): different pitches in tight stagger (0.025-0.15s),
        sustained together via CC64.
    """
    by_pitch = {}
    for rn in inst_notes:
        by_pitch.setdefault(rn['pitch'], []).append(rn)

    merged = []
    for pitch_notes in by_pitch.values():
        pitch_notes.sort(key=lambda x: x['start'])

        # Step 1: Collapse rapid machine-gun stutter bursts (>= 3 hits, IOI <= 125ms).
        deburst = []
        i, n = 0, len(pitch_notes)
        while i < n:
            j = i + 1
            while j < n:
                ioi = pitch_notes[j]['start'] - pitch_notes[j - 1]['start']
                gap = pitch_notes[j]['start'] - pitch_notes[j - 1]['end']
                if ioi <= 0.125 and gap <= 0.085:
                    j += 1
                else:
                    break
            run_len = j - i
            if run_len >= 3:
                run = pitch_notes[i:j]
                vels = sorted(int(r['velocity']) for r in run)
                rep_vel = vels[min(len(vels) - 1, int(len(vels) * 0.65))]
                deburst.append({'pitch': run[0]['pitch'], 'start': run[0]['start'],
                                'end': max(r['end'] for r in run), 'velocity': rep_vel})
            else:
                deburst.extend(dict(r) for r in pitch_notes[i:j])
            i = j

        # Step 2: Pairwise merge of decaying same-pitch slivers.
        cur = dict(deburst[0])
        for nxt in deburst[1:]:
            gap = nxt['start'] - cur['end']
            is_decay_sliver = (
                gap <= 0.065
                and nxt['velocity'] <= cur['velocity'] + 10
                and (cur['end'] - cur['start'] < 0.25 or gap <= 0.03)
            )
            is_faint_echo = gap <= 0.03 and nxt['velocity'] < cur['velocity'] - 5
            if is_decay_sliver or is_faint_echo:
                cur['end'] = max(cur['end'], nxt['end'])
                cur['velocity'] = max(cur['velocity'], nxt['velocity'])
            else:
                merged.append(cur)
                cur = dict(nxt)
        merged.append(cur)

    merged.sort(key=lambda x: (x['start'], x['pitch']))
    return merged


def filter_bleed_shimmer(inst_notes: list[dict], min_vel: int = 18) -> list[dict]:
    """Kill low-confidence bleed & C7 shimmer while protecting real expression.

      * Drop isolated notes below velocity ~18-22, unless part of an active
        melodic/grace-note cluster (different-pitch neighbor within 0.15s).
      * Drop notes above C6 (84) / below E1 (28) shorter than 0.06s that are
        isolated (no neighbor within 0.15s) — one ghost overtone at C7 must never
        force the whole bar into 8va or phantom grace notes.
      * Explicitly tagged grace notes always survive.
    """
    if not inst_notes:
        return inst_notes
    ext = sorted(inst_notes, key=lambda x: x['start'])
    n = len(ext)
    kept = []
    for i, rn in enumerate(ext):
        p = rn['pitch']
        dur = rn['end'] - rn['start']
        vel = rn['velocity']
        if rn.get('isGrace'):
            kept.append(rn)
            continue
        has_neighbor = any(
            j != i
            and abs(ext[j]['start'] - rn['start']) <= 0.15
            and ext[j]['pitch'] != p
            for j in range(max(0, i - 6), min(n, i + 7))
        )
        if vel < min_vel and not has_neighbor:
            continue
        if (p >= 84 or p <= 28) and dur < 0.06 and not has_neighbor:
            continue
        kept.append(rn)
    return kept


def detect_time_signature_from_notes(notes: list[dict]) -> list[int]:
    """Detect compound triple feel (12/8) vs simple duple (4/4) from beat-fractional onsets."""
    if len(notes) < 20:
        return [4, 4]
    triple_hits = 0.0
    duple_hits = 0.0
    for n in notes:
        if n.get('isGrace'):
            continue
        frac = float(n['startBeat']) % 1.0
        if frac < 0.14 or frac > 0.86:
            continue
        w = max(0.2, float(n.get('velocity', 64)) / 100.0)
        d_triple = min(abs(frac - (1.0 / 3.0)), abs(frac - (2.0 / 3.0)))
        d_duple = min(abs(frac - 0.5), abs(frac - 0.25), abs(frac - 0.75))
        if d_triple <= 0.075 and d_triple < d_duple:
            triple_hits += w
        elif d_duple <= 0.075 and d_duple < d_triple:
            duple_hits += w
    total = triple_hits + duple_hits
    if total >= 8.0 and triple_hits > duple_hits * 1.45:
        return [12, 8]
    return [4, 4]


def make_beat_grid(beat_times_sec: list[float], audio_dur: float):
    """Build (bpm, sec_to_beat_fn, beat_times) from explicit beat timestamps (PM2S path)."""
    bt = sorted(float(t) for t in beat_times_sec if float(t) >= 0.0)
    if len(bt) < 2:
        dt = 60.0 / 100.0
        n = max(2, int(math.ceil(max(audio_dur, dt) / dt)) + 1)
        return 100, (lambda t: max(0.0, t / dt)), [round(i * dt, 4) for i in range(n)]
    diffs = [b - a for a, b in zip(bt, bt[1:])]
    diffs = [d for d in diffs if 0.05 < d < 3.0]
    med_dt = float(np.median(diffs)) if diffs else float(bt[-1] - bt[0]) / max(1, len(bt) - 1)
    bpm = max(40, min(220, round(60.0 / med_dt)))
    filled = [0.0] if bt[0] > 0.04 else [bt[0]]
    for t in bt:
        if t - filled[-1] < max(0.05, med_dt * 0.4):
            continue
        filled.append(t)
    target_end = max(audio_dur, filled[-1] + med_dt)
    while filled[-1] < target_end - 0.02:
        filled.append(filled[-1] + med_dt)
    def sec_to_beat(t: float) -> float:
        if t <= 0.0:
            return 0.0
        if t >= filled[-1]:
            return float(len(filled) - 1) + (t - filled[-1]) / med_dt
        lo = 0
        while lo < len(filled) - 2 and filled[lo + 1] <= t:
            lo += 1
        span = filled[lo + 1] - filled[lo]
        return lo + (t - filled[lo]) / span if span > 1e-9 else float(lo)
    return bpm, sec_to_beat, [round(float(x), 4) for x in filled]


_PM2S_KEY_NAMES = {
    'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3, 'E': 4, 'F': 5,
    'F#': 6, 'Gb': 6, 'G': 7, 'G#': 8, 'Ab': 8, 'A': 9, 'A#': 10, 'Bb': 10, 'B': 11,
}


def pm2s_analyze(mid_path: Path) -> dict | None:
    """Neural beat/downbeat/key/time-signature analysis via PM2S (ISMIR 2022).

    PM2S explicitly handles the 2x/0.5x tempo octave errors and 6/8-vs-4/4
    triplet-meter edge cases that trip heuristic tempo guessers. Returns a dict
    with bpm/timeSignature/keyPc/keyMinor/beatTimes, or None when unavailable.
    """
    if not PM2S_ENABLED:
        return None
    try:
        from pm2s import CRNNJointPM2S
        from pm2s.io.midi_read import read_note_sequence
        proc = CRNNJointPM2S(ticks_per_beat=480)
        note_seq = read_note_sequence(str(mid_path), 0, None)
        beats, downbeats, _hand, key_changes, time_sig = proc.get_score_features(note_seq)
        beats_arr = sorted(float(b) for b in beats if float(b) >= 0.0)
        if len(beats_arr) < 4:
            return None
        try:
            num, den = (int(x) for x in str(time_sig).split('/')[:2])
            time_signature = [num, den]
        except Exception:
            time_signature = [4, 4]
        key_pc, key_minor = 0, False
        if key_changes:
            first = key_changes[0]
            name = str(first[1] if isinstance(first, (tuple, list)) else first).strip()
            if name.endswith('m'):
                key_minor = True
                name = name[:-1]
            key_pc = _PM2S_KEY_NAMES.get(name, 0)
        bpm, _s2b, beat_times = make_beat_grid([round(b, 4) for b in beats_arr], beats_arr[-1] + 1.0)
        return {'bpm': bpm, 'timeSignature': time_signature, 'keyPc': int(key_pc),
                'keyMinor': bool(key_minor), 'beatTimes': beat_times}
    except Exception as exc:
        print(f'PM2S analysis skipped ({exc}); keeping librosa beat grid.')
        return None


def extract_pedal_intervals(control_changes, total_sec: float):
    cc64 = sorted((cc for cc in control_changes if getattr(cc, 'number', None) == 64), key=lambda c: c.time)
    raw_ivs = []
    down_at = None
    for cc in cc64:
        if cc.value >= 64 and down_at is None:
            down_at = float(cc.time)
        elif cc.value < 64 and down_at is not None:
            if cc.time > down_at + 0.02:
                raw_ivs.append((down_at, float(cc.time)))
            down_at = None
    if down_at is not None and total_sec > down_at + 0.02:
        raw_ivs.append((down_at, total_sec))
    # Only debounce sensor glitches (<= 15ms) so crisp re-pedals stay separate
    merged = []
    for s, e in raw_ivs:
        if merged and s - merged[-1][1] <= 0.015:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged

def merge_pedal_curves(primary_ivs, secondary_ivs):
    combined = sorted(list(primary_ivs) + list(secondary_ivs), key=lambda x: x[0])
    merged = []
    for s, e in combined:
        if merged and s - merged[-1][1] <= 0.015:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged

def load_notes_and_pedals(mid_path: Path, total_sec: float, min_vel: int = 8, min_dur: float = 0.018):
    pm = pretty_midi.PrettyMIDI(str(mid_path))
    notes, pedals = [], []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        pedals.extend(extract_pedal_intervals(inst.control_changes, total_sec))
        for n in inst.notes:
            dur = float(n.end) - float(n.start)
            vel = int(n.velocity)
            if vel < min_vel or dur < min_dur:
                continue
            notes.append({'pitch': int(n.pitch), 'start': float(n.start), 'end': float(n.end), 'velocity': vel})
    notes.sort(key=lambda x: (x['start'], x['pitch']))
    pedals = merge_pedal_curves(pedals, [])
    return notes, pedals

def fuse_transkun_and_bytedance(tk_notes, tk_pedals, bd_notes, bd_pedals, out_mid_path: Path):
    tol = 0.05
    bd_by_pitch = {}
    for idx, n in enumerate(bd_notes):
        bd_by_pitch.setdefault(n['pitch'], []).append((idx, n))
    bd_used = set()
    fused = []
    matched_count = 0
    dropped_ghosts = 0

    for tn in tk_notes:
        candidates = bd_by_pitch.get(tn['pitch'], [])
        best_pair = None
        best_dt = tol + 1.0
        for idx, bn in candidates:
            if idx in bd_used:
                continue
            dt = abs(bn['start'] - tn['start'])
            if dt <= tol and dt < best_dt:
                best_dt = dt
                best_pair = (idx, bn)
        if best_pair is not None:
            idx, bn = best_pair
            bd_used.add(idx)
            matched_count += 1
            fused.append({
                'pitch': tn['pitch'],
                'start': tn['start'],
                'end': max(tn['end'], bn['end']),
                'velocity': int(round(0.4 * tn['velocity'] + 0.6 * bn['velocity'])),
            })
        else:
            dur = tn['end'] - tn['start']
            # Keep short grace notes (18–55ms) & real inner voices; only drop ultra-faint uncorroborated ghosts
            if tn['velocity'] < 24 and dur < 0.045:
                dropped_ghosts += 1
                continue
            if tn['pitch'] >= 88 and tn['velocity'] < 35:
                dropped_ghosts += 1
                continue
            fused.append(dict(tn))

    for idx, bn in enumerate(bd_notes):
        if idx in bd_used:
            continue
        dur = bn['end'] - bn['start']
        if bn['velocity'] >= 42 and dur >= 0.08 and bn['pitch'] < 86:
            fused.append(dict(bn))
        else:
            dropped_ghosts += 1

    fused.sort(key=lambda x: (x['start'], x['pitch']))
    fused_pedals = merge_pedal_curves(bd_pedals, tk_pedals)
    print(f'Hybrid fusion: {matched_count} matched | {len(fused)} kept | {dropped_ghosts} ghosts dropped | {len(fused_pedals)} pedal segments')

    pm = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(program=0, name='Piano')
    for n in fused:
        piano.notes.append(pretty_midi.Note(
            velocity=max(1, min(127, int(n['velocity']))),
            pitch=int(n['pitch']),
            start=float(n['start']),
            end=max(float(n['start']) + 0.018, float(n['end'])),
        ))
    for p_start, p_end in fused_pedals:
        piano.control_changes.append(pretty_midi.ControlChange(number=64, value=127, time=float(p_start)))
        piano.control_changes.append(pretty_midi.ControlChange(number=64, value=0, time=float(p_end)))
    pm.instruments.append(piano)
    pm.write(str(out_mid_path))
    return fused, fused_pedals

def tag_grace_notes(raw_notes_sec):
    raw_notes_sec.sort(key=lambda x: (x['start'], x['pitch']))
    n = len(raw_notes_sec)
    for i, rn in enumerate(raw_notes_sec):
        dur = rn['end'] - rn['start']
        if not (0.015 <= dur <= 0.055):
            continue
        for j in range(i + 1, min(n, i + 8)):
            nxt = raw_notes_sec[j]
            gap = nxt['start'] - rn['start']
            if gap > 0.14:
                break
            if gap < 0.012:
                continue
            nxt_dur = nxt['end'] - nxt['start']
            if 1 <= abs(nxt['pitch'] - rn['pitch']) <= 4 and nxt_dur >= max(dur * 1.8, 0.09):
                rn['isGrace'] = True
                break

def apply_sustain_pedal(raw_notes_sec, pedal_intervals, already_pedal_extended: bool = False):
    catch_sec = 0.025
    by_pitch = {}
    for rn in raw_notes_sec:
        by_pitch.setdefault(rn['pitch'], []).append(rn)
    for pitch_notes in by_pitch.values():
        pitch_notes.sort(key=lambda x: x['start'])
        for idx, rn in enumerate(pitch_notes):
            sustain_end = rn['end']
            if not already_pedal_extended:
                for p_start, p_end in pedal_intervals:
                    if p_start <= sustain_end + catch_sec and p_end > sustain_end:
                        sustain_end = p_end
            if idx + 1 < len(pitch_notes):
                next_start = pitch_notes[idx + 1]['start']
                if sustain_end > next_start - 0.015:
                    sustain_end = max(rn['end'], next_start - 0.015)
            rn['sustain_end'] = min(sustain_end, rn['start'] + 12.0)

HAND_MAX_NOTES = 5      # five fingers
HAND_MAX_SPAN = 13      # octave + a fifth when a chord genuinely needs it


def _repair_hand_playability(events: list[dict], max_notes: int = HAND_MAX_NOTES,
                             max_span: int = HAND_MAX_SPAN, passes: int = 4):
    """Hand a note to the other hand whenever a hand would need six fingers or a stretch.

    The DP below reasons about one onset slice at a time, so it cannot see a note that
    is still *held* from earlier. That is how a part that looked fine became
    unplayable: the right hand ends up holding C6 from the previous chord while it is
    also asked to strike G4 - a twelfth inside one hand. This pass works on the real
    sounding set at each onset (held + new) and moves the most extreme note across
    when that keeps the receiving hand legal.
    """
    def start_t(ev: dict) -> float:
        return float(ev['startSec']) if 'startSec' in ev else float(ev['startBeat']) * 0.5

    def end_t(ev: dict) -> float:
        if 'startSec' in ev:
            return start_t(ev) + float(ev.get('sustainSec', ev.get('durationSec', 0.1)))
        return (float(ev['startBeat']) + float(ev.get('sustainBeats', ev.get('durationBeats', 0.25)))) * 0.5

    def span(group: list[dict]) -> int:
        return max(e['pitch'] for e in group) - min(e['pitch'] for e in group) if len(group) > 1 else 0

    def illegal(group: list[dict]) -> bool:
        return len(group) > max_notes or span(group) > max_span

    onsets = sorted({round(start_t(ev), 3) for ev in events})
    repairs = 0
    for _ in range(passes):
        changed = False
        for onset in onsets:
            sounding = [
                ev for ev in events
                if start_t(ev) <= onset + 1e-6 and end_t(ev) > onset + 1e-6
            ]
            for hand, other in (('R', 'L'), ('L', 'R')):
                group = [ev for ev in sounding if ev['hand'] == hand]
                mates = [ev for ev in sounding if ev['hand'] == other]
                if not illegal(group):
                    continue

                def can_accept(note: dict) -> bool:
                    trial = mates + [note]
                    return not illegal(trial)

                while illegal(group):
                    centre = sum(ev['pitch'] for ev in group) / len(group)
                    # Prefer moving the note that starts right now (the decision being
                    # made), then the furthest-from-centre held note.
                    candidates = sorted(
                        group,
                        key=lambda ev: (
                            0 if abs(start_t(ev) - onset) <= 0.05 else 1,
                            -abs(ev['pitch'] - centre),
                        ),
                    )
                    moved = False
                    for cand in candidates:
                        if can_accept(cand):
                            cand['hand'] = other
                            group.remove(cand)
                            mates.append(cand)
                            repairs += 1
                            changed = True
                            moved = True
                            break
                    if not moved or not group:
                        break
        if not changed:
            break

    # Second phase: undo hand crossings. When the right hand ends up below the left
    # (a classic DP artefact on melodies that dip under the accompaniment), swap the
    # offending notes if that keeps both hands legal.
    for onset in onsets:
        sounding = [
            ev for ev in events
            if start_t(ev) <= onset + 1e-6 and end_t(ev) > onset + 1e-6
        ]
        left = [ev for ev in sounding if ev['hand'] == 'L']
        right = [ev for ev in sounding if ev['hand'] == 'R']
        if not left or not right:
            continue
        low_r = min(right, key=lambda ev: ev['pitch'])
        high_l = max(left, key=lambda ev: ev['pitch'])
        if low_r['pitch'] >= high_l['pitch'] - 2:
            continue
        trial_l = [ev for ev in left if ev is not high_l] + [low_r]
        trial_r = [ev for ev in right if ev is not low_r] + [high_l]
        if not illegal(trial_l) and not illegal(trial_r):
            low_r['hand'], high_l['hand'] = 'L', 'R'
            repairs += 1

    return events, repairs


LAST_TRANSCRIPTION_REPORT: dict = {}

ONSET_TOLERANCE_SEC = 0.06


def limit_onset_polyphony(raw_notes: list[dict], max_simultaneous: int = 10):
    """Drop notes that a real piano could not sound at once.

    A solo-piano model fed a choir/organ/drum mix hallucinates wide clusters. A piano
    has ten fingers, so a 13-note onset is an artefact, not music - and it is also
    what makes the result unplayable. Keep the musically defensible subset
    (bass note, melody note, then loudest) and count what was discarded so the run
    stays honest instead of silently inventing or silently deleting.
    """
    if not raw_notes:
        return raw_notes, 0

    def t(n: dict) -> float:
        return float(n.get('start', n.get('startSec', n.get('startBeat', 0.0))))

    ordered = sorted(raw_notes, key=lambda n: (t(n), int(n['pitch'])))
    groups: list[list[dict]] = []
    for note in ordered:
        if groups and (t(note) - t(groups[-1][0])) <= ONSET_TOLERANCE_SEC:
            groups[-1].append(note)
        else:
            groups.append([note])

    kept: list[dict] = []
    removed = 0
    for group in groups:
        if len(group) <= max_simultaneous:
            kept.extend(group)
            continue
        by_pitch = sorted(group, key=lambda n: int(n['pitch']))
        chosen_ids = {id(by_pitch[0]), id(by_pitch[-1])}          # bass + melody
        for note in sorted(group, key=lambda n: -int(n.get('velocity', 0))):
            if len(chosen_ids) >= max_simultaneous:
                break
            chosen_ids.add(id(note))
        for note in group:
            if id(note) in chosen_ids:
                kept.append(note)
            else:
                removed += 1
    if removed:
        print(f'Polyphony cap: removed {removed} note(s) that would have needed more than '
              f'{max_simultaneous} fingers at once (model bleed, not music).')
    return kept, removed


def split_hands_dynamic(notes_raw: list[dict]) -> list[dict]:
    """Assign L/R hands via global Viterbi / DP ergonomic partitioning.

    Groups near-simultaneous onsets (<= 45ms) into chord slices and finds the
    globally lowest-cost sequence of contiguous L/R split points considering:
    - Anatomical hand span (octave comfortable, 9th-10th penalized, >10th extreme)
    - Chord cohesion (avoid slicing a tight playable triad across hands)
    - Max 5 fingers per hand
    - Hand continuity / movement speed (weighted inversely by time gap dt)
    - Held-note region protection (don't steal keys from an actively held hand)
    - Soft register preference (allows melody/bass to cross middle C naturally)
    """
    if not notes_raw:
        return []

    def _note_t(rn: dict) -> float:
        return float(rn["startSec"]) if "startSec" in rn else float(rn["startBeat"]) * 0.5

    def _note_end_t(rn: dict) -> float:
        if "startSec" in rn:
            return float(rn["startSec"]) + float(rn.get("durationSec", 0.1))
        return (float(rn["startBeat"]) + float(rn.get("durationBeats", 0.25))) * 0.5

    ordered = sorted(notes_raw, key=lambda x: (_note_t(x), x["pitch"]))

    # Group notes starting within 45ms into simultaneous onset clusters
    clusters: list[list[dict]] = []
    for rn in ordered:
        t = _note_t(rn)
        if clusters and (t - _note_t(clusters[-1][0])) <= 0.045:
            clusters[-1].append(rn)
        else:
            clusters.append([rn])
    for cl in clusters:
        cl.sort(key=lambda x: x["pitch"])

    def _span_cost(group: list[dict]) -> float:
        k = len(group)
        if k <= 1:
            return 0.0
        span = int(group[-1]["pitch"]) - int(group[0]["pitch"])
        cost = 0.0
        if k == 5:
            cost += 2.5
        elif k > HAND_MAX_NOTES:
            cost += 400.0 * (k - HAND_MAX_NOTES)  # a hand has five fingers
        if span <= 12:
            return cost
        if span <= HAND_MAX_SPAN:
            return cost + 1.8 * (span - 12)
        if span <= 16:
            return cost + 1.8 + 6.0 * (span - HAND_MAX_SPAN)
        return cost + 19.8 + 60.0 * (span - 16)

    def _emission_cost(lh: list[dict], rh: list[dict], full_span: int, full_len: int) -> float:
        cost = _span_cost(lh) + _span_cost(rh)

        if lh:
            lh_mid = sum(n["pitch"] for n in lh) / len(lh)
            lh_max = lh[-1]["pitch"]
            # Gentle register prior centered around C3-G3 (50-55), steeper above E4 (64)
            if lh_mid > 60:
                cost += (lh_mid - 60) * 0.9
            if lh_max > 64:
                cost += (lh_max - 64) * 1.4
            if lh_mid < 42:
                cost -= 0.4
        if rh:
            rh_mid = sum(n["pitch"] for n in rh) / len(rh)
            rh_min = rh[0]["pitch"]
            # Gentle register prior centered around C4-G5 (60-79), steeper below D3 (50)
            if rh_mid < 58:
                cost += (58 - rh_mid) * 0.9
            if rh_min < 52:
                cost += (52 - rh_min) * 1.4
            if rh_mid > 70:
                cost -= 0.4

        # Prefer keeping a tight, comfortable single-hand chord together
        if full_len >= 2 and full_len <= 4 and full_span <= 11:
            if lh and rh:
                cost += 2.2
            else:
                cost -= 0.8

        # Mild cue: louder upper melody usually belongs to the right hand
        if lh and rh:
            lh_vel = sum(n.get("velocity", 70) for n in lh) / len(lh)
            rh_vel = sum(n.get("velocity", 70) for n in rh) / len(rh)
            if rh_vel > lh_vel + 8:
                cost -= 0.6
        return cost

    # DP state: (lh_center, rh_center, lh_max_held, rh_min_held, split_idx)
    HOME_L = 50.0
    HOME_R = 67.0
    n_cl = len(clusters)
    dp_costs: list[list[float]] = []
    dp_back: list[list[int]] = []
    dp_state: list[list[tuple[float, float, float, float]]] = []

    for ci, cl in enumerate(clusters):
        k = len(cl)
        t_cur = _note_t(cl[0])
        full_span = int(cl[-1]["pitch"]) - int(cl[0]["pitch"])
        cur_costs: list[float] = []
        cur_back: list[int] = []
        cur_states: list[tuple[float, float, float, float]] = []

        dt = (t_cur - _note_t(clusters[ci - 1][0])) if ci > 0 else 1.0
        # Fast passages strongly resist sudden hand leaps; rests allow repositioning
        speed_w = min(2.2, 0.35 + 0.16 / max(0.06, dt))

        for split in range(k + 1):
            lh = cl[:split]
            rh = cl[split:]
            em = _emission_cost(lh, rh, full_span, k)

            if ci == 0:
                cur_costs.append(em)
                cur_back.append(-1)
                lc = (sum(n["pitch"] for n in lh) / len(lh)) if lh else HOME_L
                rc = (sum(n["pitch"] for n in rh) / len(rh)) if rh else HOME_R
                lmax = max((n["pitch"] for n in lh), default=-1.0)
                rmin = min((n["pitch"] for n in rh), default=200.0)
                cur_states.append((lc, rc, lmax, rmin))
                continue

            prev_cl = clusters[ci - 1]
            # Check highest pitch still held by LH and lowest pitch still held by RH
            prev_costs = dp_costs[ci - 1]
            prev_states = dp_state[ci - 1]
            best_c = float("inf")
            best_p = 0

            for pi, (plc, prc, plmax, prmin) in enumerate(prev_states):
                tc = 0.0
                # Jump costs (weighted by tempo/time gap)
                if lh:
                    lc_now = sum(n["pitch"] for n in lh) / len(lh)
                    tc += speed_w * 0.22 * abs(lc_now - plc)
                    # Penalize LH suddenly jumping over a sustained RH chord
                    if dt < 0.35 and prmin < 128 and lh[-1]["pitch"] > prmin + 2:
                        tc += 2.5
                if rh:
                    rc_now = sum(n["pitch"] for n in rh) / len(rh)
                    tc += speed_w * 0.22 * abs(rc_now - prc)
                    # Penalize RH diving under a sustained LH bass note
                    if dt < 0.35 and plmax >= 0 and rh[0]["pitch"] < plmax - 2:
                        tc += 2.5

                # Guard against handing off a single melody/bass line across hands on fast steps
                if dt < 0.22 and len(cl) == 1 and len(prev_cl) == 1:
                    prev_used_l = pi > 0
                    cur_used_l = split > 0
                    if prev_used_l != cur_used_l:
                        p_dist = abs(cl[0]["pitch"] - prev_cl[0]["pitch"])
                        if p_dist <= 5:
                            tc += 4.5

                total = prev_costs[pi] + tc + em
                if total < best_c:
                    best_c = total
                    best_p = pi

            # Compute updated hand positions (gently relax resting hand toward home)
            prev_lc, prev_rc, prev_lmax, prev_rmin = prev_states[best_p]
            relax = min(0.35, max(0.0, (dt - 0.5) * 0.2))
            if lh:
                lc_out = sum(n["pitch"] for n in lh) / len(lh)
                lmax_out = max(n["pitch"] for n in lh)
            else:
                lc_out = prev_lc + (HOME_L - prev_lc) * relax
                lmax_out = prev_lmax if any(_note_end_t(x) > t_cur + 0.04 for x in prev_cl[:best_p]) else -1.0
            if rh:
                rc_out = sum(n["pitch"] for n in rh) / len(rh)
                rmin_out = min(n["pitch"] for n in rh)
            else:
                rc_out = prev_rc + (HOME_R - prev_rc) * relax
                rmin_out = prev_rmin if any(_note_end_t(x) > t_cur + 0.04 for x in prev_cl[best_p:]) else 200.0

            cur_costs.append(best_c)
            cur_back.append(best_p)
            cur_states.append((lc_out, rc_out, lmax_out, rmin_out))

        dp_costs.append(cur_costs)
        dp_back.append(cur_back)
        dp_state.append(cur_states)

    # Backtrack globally optimal split sequence
    chosen_splits = [0] * n_cl
    last_idx = min(range(len(dp_costs[-1])), key=lambda i: dp_costs[-1][i])
    chosen_splits[-1] = last_idx
    for ci in range(n_cl - 1, 0, -1):
        last_idx = dp_back[ci][last_idx]
        chosen_splits[ci - 1] = last_idx

    # Flatten back with clean IDs and preserved exact timing fields
    out: list[dict] = []
    note_idx = 0
    for ci, cl in enumerate(clusters):
        split = chosen_splits[ci]
        for ni, rn in enumerate(cl):
            hand = "L" if ni < split else "R"
            dur_b = round(max(0.03, float(rn["durationBeats"])), 4)
            sus_b = round(max(dur_b, float(rn.get("sustainBeats", dur_b))), 4)
            evt: dict = {
                "id": f"n-{note_idx}",
                "pitch": int(rn["pitch"]),
                "startBeat": round(float(rn["startBeat"]), 4),
                "durationBeats": dur_b,
                "sustainBeats": sus_b,
                "velocity": int(rn["velocity"]),
                "hand": hand,
            }
            if "startSec" in rn:
                evt["startSec"] = round(float(rn["startSec"]), 4)
            if "durationSec" in rn:
                evt["durationSec"] = round(max(0.018, float(rn["durationSec"])), 4)
            if "sustainSec" in rn:
                evt["sustainSec"] = round(max(0.018, float(rn["sustainSec"])), 4)
            if rn.get("isGrace"):
                evt["isGrace"] = True
            out.append(evt)
            note_idx += 1
    out.sort(key=lambda x: (x.get("startSec", x["startBeat"]), x["pitch"]))
    out, repaired = _repair_hand_playability(out)
    LAST_TRANSCRIPTION_REPORT['handMoves'] = repaired
    if repaired:
        print(f'Hand playability: moved {repaired} note(s) across hands '
              f'(limit {HAND_MAX_NOTES} fingers / {HAND_MAX_SPAN} semitones per hand).')

    # Report what is still physically impossible instead of pretending it is fine.
    worst: dict = {}
    for onset in sorted({round(float(e.get('startSec', e['startBeat'] * 0.5)), 3) for e in out}):
        sounding = [
            e for e in out
            if float(e.get('startSec', e['startBeat'] * 0.5)) <= onset + 1e-6
            and float(e.get('startSec', e['startBeat'] * 0.5)) + float(e.get('sustainSec', e.get('durationSec', 0.1))) > onset + 1e-6
        ]
        for hand in ('L', 'R'):
            grp = [e for e in sounding if e['hand'] == hand]
            if len(grp) < 2:
                continue
            sp = max(g['pitch'] for g in grp) - min(g['pitch'] for g in grp)
            prev = worst.get(hand, (0, 0))
            worst[hand] = (max(prev[0], len(grp)), max(prev[1], sp))
    LAST_TRANSCRIPTION_REPORT['maxSimultaneous'] = max((v[0] for v in worst.values()), default=0)
    LAST_TRANSCRIPTION_REPORT['maxHandSpan'] = max((v[1] for v in worst.values()), default=0)
    for hand, (cnt, sp) in sorted(worst.items()):
        if cnt > HAND_MAX_NOTES or sp > HAND_MAX_SPAN:
            print(f'Hand split note: {hand} still needs {cnt} notes / {sp} semitones at once '
                  f'(source audio has a simultaneous stack wider than two hands - likely bleed)')
    for i, evt in enumerate(out):
        evt["id"] = f"n-{i}"
    return out

def build_beat_mapper(
    y, sr: int, audio_dur: float | None = None
):
    """Track real beat timestamps so chords/barlines follow rubato & tempo drift.

    Returns (median_bpm, sec_to_beat_fn, beat_times_sec).
    Always anchors beat 0 at t=0.0 with strictly increasing timestamps so intro
    notes are never clamped/piled onto beat 0 and the frontend can map
    beat <-> seconds with 0ms drift against ``original.mp3``.
    """
    import librosa
    import numpy as np

    dur = float(audio_dur if audio_dur is not None else (len(y) / float(sr) if sr else 0.0))

    def _linear_fallback(bpm_val: int):
        dt = 60.0 / max(40, min(220, bpm_val))
        n_beats = max(2, int(math.ceil(max(dur, dt) / dt)) + 1)
        bt_list = [round(i * dt, 4) for i in range(n_beats)]
        return bpm_val, (lambda t: max(0.0, t / dt)), bt_list

    try:
        tempo_est, beat_times = librosa.beat.beat_track(y=y, sr=sr, units="time")
        tempo_val = float(tempo_est[0] if hasattr(tempo_est, "__len__") else tempo_est) or 100.0
        raw_bt = np.asarray(beat_times, dtype=float)
        raw_bt = raw_bt[np.isfinite(raw_bt) & (raw_bt >= 0.0)]
        raw_bt = np.sort(raw_bt)
        if raw_bt.size >= 4:
            diffs = np.diff(raw_bt)
            diffs = diffs[(diffs > 0.22) & (diffs < 1.8)]
            if diffs.size >= 2:
                med_dt = float(np.median(diffs))
                bpm = max(40, min(220, round(60.0 / med_dt)))

                # Rebuild a clean, strictly monotonic beat grid:
                # 1) Back-fill beats smoothly before raw_bt[0] down to 0.0 (never clamp notes to beat 0!)
                filled: list[float] = []
                t_first = float(raw_bt[0])
                if t_first > 0.04:
                    prefix: list[float] = []
                    cur = t_first - med_dt
                    while cur > 0.04:
                        prefix.append(cur)
                        cur -= med_dt
                    prefix.reverse()
                    # Anchor beat 0 cleanly at 0.0s
                    filled.append(0.0)
                    for pt in prefix:
                        if pt - filled[-1] >= max(0.12, med_dt * 0.35):
                            filled.append(pt)
                else:
                    filled.append(0.0)

                # 2) Keep real detected beats, interpolating across dropped beats (>1.75× med_dt)
                #    and skipping glitch double-hits (<0.45× med_dt)
                for raw_t in raw_bt:
                    t = float(raw_t)
                    prev = filled[-1]
                    gap = t - prev
                    if gap < max(0.12, med_dt * 0.45):
                        continue
                    if gap > med_dt * 1.75:
                        n_sub = max(2, round(gap / med_dt))
                        step = gap / n_sub
                        for s_idx in range(1, n_sub):
                            filled.append(prev + s_idx * step)
                    filled.append(t)

                # 3) Extend cleanly past the end of the audio
                target_end = max(dur, filled[-1] + med_dt)
                while filled[-1] < target_end - 0.02:
                    filled.append(filled[-1] + med_dt)

                # Guarantee strictly monotonic float list
                bt_arr = np.asarray(filled, dtype=float)
                if bt_arr.size >= 2 and np.all(np.diff(bt_arr) > 0):
                    beat_idx = np.arange(bt_arr.size, dtype=float)
                    tail_dt = float(bt_arr[-1] - bt_arr[-2])

                    def sec_to_beat(t: float) -> float:
                        if t <= 0.0:
                            return 0.0
                        if t >= float(bt_arr[-1]):
                            return float(beat_idx[-1]) + (t - float(bt_arr[-1])) / tail_dt
                        return float(np.interp(t, bt_arr, beat_idx))

                    return bpm, sec_to_beat, [round(float(x), 4) for x in bt_arr]
        bpm = max(40, min(220, round(tempo_val)))
    except Exception:
        bpm = 100

    return _linear_fallback(bpm)

_KS_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
_KS_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
_CHORD_TEMPLATES = [
    ('', (0, 4, 7), 0.00), ('m', (0, 3, 7), 0.00),
    ('7', (0, 4, 7, 10), 0.05), ('maj7', (0, 4, 7, 11), 0.05), ('m7', (0, 3, 7, 10), 0.04),
    ('m7b5', (0, 3, 6, 10), 0.10), ('dim', (0, 3, 6), 0.09), ('dim7', (0, 3, 6, 9), 0.12),
    ('aug', (0, 4, 8), 0.13), ('sus4', (0, 5, 7), 0.09), ('sus2', (0, 2, 7), 0.12),
    ('7sus4', (0, 5, 7, 10), 0.12), ('6', (0, 4, 7, 9), 0.12), ('m6', (0, 3, 7, 9), 0.12),
    ('6/9', (0, 4, 7, 9, 2), 0.16), ('add9', (0, 2, 4, 7), 0.13),
    ('maj9', (0, 4, 7, 11, 2), 0.14), ('m9', (0, 3, 7, 10, 2), 0.13), ('9', (0, 4, 7, 10, 2), 0.13),
    ('m11', (0, 3, 7, 10, 2, 5), 0.19), ('11', (0, 4, 7, 10, 2, 5), 0.20),
    ('13', (0, 4, 7, 10, 2, 9), 0.20), ('7b9', (0, 4, 7, 10, 1), 0.22), ('7#9', (0, 4, 7, 10, 3), 0.22),
]
_NOTE_NAMES_SHARP = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
_NOTE_NAMES_FLAT = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B']
_PREFER_FLATS_MAJOR = {1, 3, 5, 6, 8, 10}

def _pearson(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = math.sqrt(sum((x - ma) ** 2 for x in a))
    db = math.sqrt(sum((y - mb) ** 2 for y in b))
    return -1.0 if da == 0 or db == 0 else num / (da * db)

def detect_key(notes, total_beats):
    if not notes:
        return 0, False
    hist = [0.0] * 12
    tail_start = max(0.0, float(total_beats) - 8.0)
    for n in notes:
        if n.get('isGrace'):
            continue
        w = max(0.06, float(n['durationBeats'])) * (max(10.0, float(n['velocity'])) / 100.0)
        if n['pitch'] < 55:
            w *= 1.35
        if n['startBeat'] >= tail_start:
            w *= 1.25
        hist[n['pitch'] % 12] += w
    best_score, best_key = -2.0, (0, False)
    for tonic in range(12):
        rot = [hist[(tonic + i) % 12] for i in range(12)]
        ms = _pearson(rot, _KS_MAJOR)
        if ms > best_score:
            best_score, best_key = ms, (tonic, False)
        ns = _pearson(rot, _KS_MINOR)
        if ns > best_score:
            best_score, best_key = ns, (tonic, True)
    return best_key

def _window_pc_profile(window_notes, win_start: float, win_end: float):
    pc_w, bass_w = [0.0] * 12, [0.0] * 12
    lowest = None
    for n in window_notes:
        if n.get('isGrace'):
            continue
        ns = float(n['startBeat'])
        nke = ns + max(0.05, float(n['durationBeats']))
        key_ov = max(0.0, min(win_end, nke) - max(win_start, ns))
        if ns >= win_start - 0.08:
            fresh = 1.0
            eff = max(0.18, min(win_end - win_start, float(n['durationBeats'])))
        else:
            age = win_start - ns
            fresh = math.exp(-age / 1.4) * (0.75 if key_ov > 0.1 else 0.30)
            eff = max(0.08, key_ov if key_ov > 0.0 else 0.25)
        w = eff * (max(8.0, float(n['velocity'])) / 100.0) * fresh
        if w <= 1e-4:
            continue
        pc = n['pitch'] % 12
        pc_w[pc] += w
        if n['pitch'] < 58:
            bass_w[pc] += w * (1.7 if n['pitch'] < 48 else 1.25)
            if lowest is None or n['pitch'] < lowest['pitch']:
                lowest = n
    bass_pc = max(range(12), key=lambda pc: bass_w[pc]) if max(bass_w) > 0 else (lowest['pitch'] % 12 if lowest else None)
    return pc_w, bass_pc

def _trans_bonus(pr, pq, cr, cq):
    if pr == cr and pq == cq:
        return 0.14
    if pr == cr:
        return 0.05
    iv = (cr - pr) % 12
    if iv in (5, 7):
        return 0.05
    if iv in (2, 10, 3, 4, 8, 9):
        return 0.02
    return -0.02

def infer_bar_chords(notes, total_beats, beats_per_bar=4, key_pc=None, key_minor=False):
    step = 2 if beats_per_bar >= 4 else beats_per_bar
    scale_pcs = None
    if key_pc is not None:
        ivs = {0, 2, 3, 5, 7, 8, 10} if key_minor else {0, 2, 4, 5, 7, 9, 11}
        scale_pcs = {(key_pc + i) % 12 for i in ivs}
    windows = []
    for b in range(0, int(total_beats), step):
        win = [n for n in notes if n['startBeat'] < b + step and n['startBeat'] + max(n['durationBeats'], n.get('sustainBeats', 0.0)) > b + 0.05]
        if not win:
            continue
        pc_w, bass_pc = _window_pc_profile(win, float(b), float(b + step))
        tot = sum(pc_w)
        if tot <= 0:
            continue
        norm = [x / tot for x in pc_w]
        em = []
        for r in range(12):
            for q, ivs, pen in _CHORD_TEMPLATES:
                tpcs = {(r + i) % 12 for i in ivs}
                in_c = sum(norm[pc] for pc in tpcs)
                out_c = 1.0 - in_c
                cov = sum(1 for pc in tpcs if norm[pc] >= 0.07) / len(tpcs)
                r_bon = (0.09 if bass_pc == r else 0.0) + 0.05 * min(1.0, norm[r] * 3.0)
                d_bon = 0.05 if (scale_pcs is not None and tpcs.issubset(scale_pcs)) else 0.0
                em.append((r, q, in_c * 1.15 + cov * 0.48 - out_c * 0.58 - pen + r_bon + d_bon))
        windows.append((b, norm, bass_pc, em))
    if not windows:
        return []
    n_states = 12 * len(_CHORD_TEMPLATES)
    meta = [(e[0], e[1]) for e in windows[0][3]]
    dp = [[-1e9] * n_states for _ in range(len(windows))]
    bp = [[0] * n_states for _ in range(len(windows))]
    for s in range(n_states):
        dp[0][s] = windows[0][3][s][2]
    for t in range(1, len(windows)):
        use_tr = (windows[t][0] - windows[t - 1][0]) <= step * 2
        prev_dp = dp[t - 1]
        cur_em = windows[t][3]
        for s in range(n_states):
            cr, cq = meta[s]
            bv, bi = -1e9, 0
            for p in range(n_states):
                v = prev_dp[p] + (_trans_bonus(meta[p][0], meta[p][1], cr, cq) if use_tr else 0.0)
                if v > bv:
                    bv, bi = v, p
            dp[t][s] = bv + cur_em[s][2]
            bp[t][s] = bi
    path = [0] * len(windows)
    path[-1] = max(range(n_states), key=lambda s: dp[-1][s])
    for t in range(len(windows) - 2, -1, -1):
        path[t] = bp[t + 1][path[t + 1]]
    chords = []
    for t, si in enumerate(path):
        b, norm, bass_pc, _ = windows[t]
        best_r, best_q = meta[si]
        slash = bass_pc if (bass_pc is not None and bass_pc != best_r and norm[bass_pc] >= 0.08) else None
        if chords and (b % beats_per_bar != 0) and chords[-1]['rootPc'] == best_r and chords[-1]['quality'] == best_q and chords[-1].get('bassPc') == slash and chords[-1]['startBeat'] + chords[-1]['durationBeats'] == b:
            chords[-1]['durationBeats'] += step
            continue
        evt = {'startBeat': b, 'durationBeats': step, 'rootPc': best_r, 'quality': best_q}
        if slash is not None:
            evt['bassPc'] = slash
        chords.append(evt)
    return chords

GEMINI_MODEL_CHAIN = [
    m.strip() for m in os.getenv(
        'GEMINI_MODEL', 'gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-2.5-flash-lite'
    ).split(',') if m.strip()
]
GEMINI_LAST_STATUS = {}


def _gemini_generate(model: str, api_key: str, body: bytes, timeout: int = 20) -> str:
    """POST to generateContent and return the text part, with a useful error."""
    url = (
        'https://generativelanguage.googleapis.com/v1beta/models/'
        f'{model}:generateContent?key={api_key}'
    )
    req = urllib.request.Request(
        url, data=body, headers={'Content-Type': 'application/json'}, method='POST'
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode('utf-8'))
    except urllib.error.HTTPError as exc:
        # urllib's default message is just "HTTP Error 503"; the body says why
        # (bad key, model retired, quota, overload), so keep it.
        try:
            detail = exc.read().decode('utf-8', 'replace')[:300]
        except Exception:
            detail = ''
        raise RuntimeError(f'{model}: HTTP {exc.code} {detail or exc.reason}') from exc
    candidates = raw.get('candidates') or []
    if not candidates:
        raise RuntimeError(f'{model}: no candidates in response (blocked? {str(raw)[:200]})')
    parts = candidates[0].get('content', {}).get('parts') or []
    if not parts or 'text' not in parts[0]:
        raise RuntimeError(f'{model}: response had no text part ({str(raw)[:200]})')
    return parts[0]['text']


def polish_chords_with_gemini(chords, notes, key_pc, key_minor, total_beats, api_key: str):
    api_key = (api_key or os.getenv('GEMINI_API_KEY', '')).strip()
    if not api_key:
        GEMINI_LAST_STATUS.clear()
        GEMINI_LAST_STATUS.update({'state': 'disabled', 'detail': 'no GEMINI_API_KEY configured'})
        return chords
    if not chords or len(chords) > 220:
        GEMINI_LAST_STATUS.clear()
        GEMINI_LAST_STATUS.update({'state': 'skipped', 'detail': f'{len(chords)} chord windows'})
        return chords
    eff_maj = (key_pc + 3) % 12 if key_minor else key_pc
    names = _NOTE_NAMES_FLAT if eff_maj in _PREFER_FLATS_MAJOR else _NOTE_NAMES_SHARP
    valid_quals = {q for q, _, _ in _CHORD_TEMPLATES}
    items_in = []
    for idx, ch in enumerate(chords):
        sb, eb = float(ch['startBeat']), float(ch['startBeat'] + ch['durationBeats'])
        win = [n for n in notes if not n.get('isGrace') and n['startBeat'] < eb and n['startBeat'] + float(n['durationBeats']) > sb + 0.04]
        pc_w, bass_pc = _window_pc_profile(win, sb, eb)
        top_pcs = [names[pc] for pc in sorted(range(12), key=lambda p: pc_w[p], reverse=True)[:6] if pc_w[pc] > 0.05]
        items_in.append({
            'i': idx, 'b': ch['startBeat'],
            'bass': names[bass_pc] if bass_pc is not None else None,
            'pcs': top_pcs,
            'guess': f"{ch['rootPc']}:{ch['quality']}" + (f"/{ch['bassPc']}" if 'bassPc' in ch else ''),
        })
    prompt = (
        f"You are a harmonic analyst. Song key: {names[key_pc]}{'m' if key_minor else ''} "
        f"(rootPc={key_pc}, totalBeats={total_beats}). Refine each chord guess using ONLY pcs and bass. "
        f"Allowed qualities: {sorted(valid_quals)}. Return STRICT JSON array of objects with integer rootPc (0-11), "
        f"string quality, optional integer bassPc (0-11 or null), and index i.\nData: {json.dumps(items_in, separators=(',', ':'))}"
    )
    body = json.dumps({
        'contents': [{'parts': [{'text': prompt}]}],
        'generationConfig': {'temperature': 0.1, 'responseMimeType': 'application/json'},
    }).encode('utf-8')
    failures = []
    out = None
    used_model = None
    for model in GEMINI_MODEL_CHAIN:
        try:
            text = _gemini_generate(model, api_key, body)
            parsed = json.loads(text)
            if isinstance(parsed, list):
                out, used_model = parsed, model
                break
            failures.append(f'{model}: expected a JSON array')
        except Exception as exc:
            failures.append(str(exc))
            continue

    if out is None:
        detail = ' | '.join(failures)[:500]
        GEMINI_LAST_STATUS.clear()
        GEMINI_LAST_STATUS.update({'state': 'error', 'detail': detail, 'models': GEMINI_MODEL_CHAIN})
        print(f'Gemini chord polish skipped ({detail}); keeping Viterbi chords.')
        return chords

    try:
        refined = [dict(c) for c in chords]
        for it in out:
            if not isinstance(it, dict):
                continue
            i, r, q, b = it.get('i'), it.get('rootPc'), it.get('quality'), it.get('bassPc')
            if isinstance(i, int) and 0 <= i < len(refined) and isinstance(r, int) and 0 <= r <= 11 and isinstance(q, str) and q in valid_quals:
                refined[i]['rootPc'] = r
                refined[i]['quality'] = q
                if isinstance(b, int) and 0 <= b <= 11 and b != r:
                    refined[i]['bassPc'] = b
                else:
                    refined[i].pop('bassPc', None)
        GEMINI_LAST_STATUS.clear()
        GEMINI_LAST_STATUS.update({'state': 'applied', 'model': used_model, 'windows': len(refined)})
        print(f'Gemini chord polish applied to {len(refined)} bars via {used_model}.')
        return refined
    except Exception as exc:
        GEMINI_LAST_STATUS.clear()
        GEMINI_LAST_STATUS.update({'state': 'error', 'detail': str(exc)})
        print(f'Gemini chord polish could not be applied ({exc}); keeping Viterbi chords.')
        return chords

def transcribe_to_song_json(tx_wav: Path, audio_path: Path, song_out: Path, title: str, model_name: str, resolved_mode: str, sep_used: str = 'none'):
    slug = slugify(title)
    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    audio_dur = float(len(y)) / float(sr) if sr else 0.0
    bpm, sec_to_beat, beat_times = build_beat_mapper(y, sr, audio_dur)
    final_mid = song_out / f'{slug}.mid'
    min_vel = 8 if resolved_mode == 'solo_piano' else 12
    min_dur = 0.018 if resolved_mode == 'solo_piano' else 0.022
    already_pedal_extended = False

    effective_model = model_name
    if model_name == 'auto':
        effective_model = 'hybrid'

    if effective_model == 'yourmt3':
        res = run_yourmt3_piano(audio_path, final_mid)
        if res is not None:
            y_label, already_pedal_extended = res
            artist = f'{y_label} ({resolved_mode})'
            raw_notes_sec, pedal_intervals = load_notes_and_pedals(final_mid, audio_dur, min_vel=min_vel, min_dur=min_dur)
        else:
            effective_model = 'hybrid'

    if effective_model == 'hybrid':
        tk_mid = song_out / f'{slug}_transkun.mid'
        bd_mid = song_out / f'{slug}_bytedance.mid'
        tk_label, tk_ext = run_transkun(tx_wav, tk_mid, use_no_ext=False)
        run_bytedance(tx_wav, bd_mid)
        already_pedal_extended = tk_ext
        tk_notes, tk_pedals = load_notes_and_pedals(tk_mid, audio_dur, min_vel=min_vel, min_dur=min_dur)
        bd_notes, bd_pedals = load_notes_and_pedals(bd_mid, audio_dur, min_vel=min_vel, min_dur=min_dur)
        raw_notes_sec, pedal_intervals = fuse_transkun_and_bytedance(tk_notes, tk_pedals, bd_notes, bd_pedals, final_mid)
        sep_tag = f' / {sep_used}' if sep_used != 'none' else ''
        artist = f'Hybrid ({tk_label} + ByteDance{sep_tag})'
    elif effective_model == 'transkun':
        tk_label, already_pedal_extended = run_transkun(tx_wav, final_mid, use_no_ext=False)
        artist = f'{tk_label} ({resolved_mode})'
        raw_notes_sec, pedal_intervals = load_notes_and_pedals(final_mid, audio_dur, min_vel=min_vel, min_dur=min_dur)
    elif effective_model == 'transkun_no_ext':
        tk_label, already_pedal_extended = run_transkun(tx_wav, final_mid, use_no_ext=True)
        artist = f'{tk_label} ({resolved_mode})'
        raw_notes_sec, pedal_intervals = load_notes_and_pedals(final_mid, audio_dur, min_vel=min_vel, min_dur=min_dur)
    elif effective_model == 'bytedance':
        run_bytedance(tx_wav, final_mid)
        already_pedal_extended = False
        artist = f'ByteDance ({resolved_mode})'
        raw_notes_sec, pedal_intervals = load_notes_and_pedals(final_mid, audio_dur, min_vel=min_vel, min_dur=min_dur)

    # Neural tempo/meter/key (PM2S) with librosa fallback.
    pm2s_ts = None
    pm2s_key = None
    pm2s_res = pm2s_analyze(final_mid)
    if pm2s_res is not None:
        bpm, sec_to_beat, beat_times = make_beat_grid(pm2s_res['beatTimes'], audio_dur)
        pm2s_ts = pm2s_res['timeSignature']
        pm2s_key = (pm2s_res['keyPc'], pm2s_res['keyMinor'])
        print(f'PM2S neural analysis: {bpm} BPM, {pm2s_ts[0]}/{pm2s_ts[1]}, key {pm2s_key}')

    # Smart cleanup order: merge machine-gun slivers -> tag grace notes -> CC64
    # pedal extension -> kill bleed/shimmer (grace-protected).
    raw_notes_sec = merge_retrigger_slivers(raw_notes_sec)
    tag_grace_notes(raw_notes_sec)
    apply_sustain_pedal(raw_notes_sec, pedal_intervals, already_pedal_extended=already_pedal_extended)
    raw_notes_sec = filter_bleed_shimmer(raw_notes_sec, min_vel=18 if resolved_mode == 'solo_piano' else 22)
    raw_notes_sec, polyphony_removed = limit_onset_polyphony(
        raw_notes_sec, max_simultaneous=10 if resolved_mode == 'full_band' else 12
    )
    raw_notes = [{
        'pitch': rn['pitch'],
        'startBeat': sec_to_beat(rn['start']),
        'durationBeats': max(0.03, sec_to_beat(rn['end']) - sec_to_beat(rn['start'])),
        'sustainBeats': max(0.03, sec_to_beat(rn.get('sustain_end', rn['end'])) - sec_to_beat(rn['start'])),
        'startSec': max(0.0, float(rn['start'])),
        'durationSec': max(0.018, float(rn['end']) - max(0.0, float(rn['start']))),
        'sustainSec': max(0.018, float(rn.get('sustain_end', rn['end'])) - max(0.0, float(rn['start']))),
        'velocity': rn['velocity'],
        'isGrace': bool(rn.get('isGrace')),
    } for rn in raw_notes_sec]
    notes = split_hands_dynamic(raw_notes)
    max_beat = max((n['startBeat'] + max(n['durationBeats'], n.get('sustainBeats', 0.0)) for n in notes), default=16.0)
    time_sig = detect_time_signature_from_notes(notes)
    if pm2s_ts is not None:
        time_sig = pm2s_ts
    beats_per_bar = time_sig[0] // 3 if (time_sig[1] == 8 and time_sig[0] >= 6 and time_sig[0] % 3 == 0) else max(1, time_sig[0])
    total_beats = int(math.ceil(max(max_beat, sec_to_beat(audio_dur)) / beats_per_bar) * beats_per_bar)
    key_pc, key_minor = detect_key(notes, total_beats)
    if pm2s_key is not None:
        key_pc, key_minor = pm2s_key
    chords = infer_bar_chords(notes, total_beats, beats_per_bar, key_pc=key_pc, key_minor=key_minor)
    chords = polish_chords_with_gemini(chords, notes, key_pc, key_minor, total_beats, GEMINI_API_KEY)
    pedal_events = [{'startBeat': round(sec_to_beat(s), 4), 'endBeat': round(sec_to_beat(e), 4)} for s, e in pedal_intervals]
    duration_s = max(0.001, float(audio_dur))
    played_notes = [n for n in notes if not n.get('isGrace')]
    LAST_TRANSCRIPTION_REPORT.update({
        'engine': artist,
        'mode': resolved_mode,
        'noteCount': len(notes),
        'notesPerSecond': round(len(played_notes) / duration_s, 2),
        'polyphonyRemoved': polyphony_removed,
        'handMoves': LAST_TRANSCRIPTION_REPORT.get('handMoves', 0),
        'maxSimultaneous': LAST_TRANSCRIPTION_REPORT.get('maxSimultaneous', 0),
        'separator': sep_used,
        'sourceStem': LAST_TRANSCRIPTION_REPORT.get('sourceStem', 'unknown'),
        'pianoRms': LAST_TRANSCRIPTION_REPORT.get('pianoRms'),
        'durationSec': round(duration_s, 1),
    })
    if resolved_mode == 'full_band' and artist.startswith('ByteDance'):
        report = LAST_TRANSCRIPTION_REPORT
        print('NOTE: a solo-piano engine transcribed a full-band mix. Choir/organ/drums bleed '
              'becomes ghost clusters; Transkun V2 or a piano-only recording is materially better.')
    return {
        'id': f'gp-{slug}',
        'title': title,
        'artist': artist,
        'bpm': bpm,
        'timeSignature': time_sig,
        'keyPc': int(key_pc),
        'keyMinor': bool(key_minor),
        'totalBeats': total_beats,
        'beatTimes': beat_times,
        'notes': notes,
        'chords': chords,
        'pedalEvents': pedal_events,
        'pedalExtended': already_pedal_extended,
        'source': 'gig-pack',
    }
