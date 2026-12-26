"""
IvoryPrep — Permanent Serverless GPU Backend (Modal)

Deploys a real Transkun V2 (+ optional htdemucs_6s for full-band songs) FastAPI
service on a Modal T4 GPU. Costs $0 when idle; wakes up automatically when you
paste a YouTube link or upload an MP3 inside IvoryPrep.

Endpoints:
  GET  /health           -> {"ok": true, "engine": "transkun-v2"}
  POST /transcribe       -> JSON {"url": "...", "song_type": "full_band" | "full_mix" | "solo_piano"}
  POST /transcribe-file  -> multipart/form-data (file + optional song_type)

Deploy:
  pip install modal
  modal token new
  modal deploy backend/modal_backend.py
"""

import base64
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

import modal

APP_NAME = "ivoryprep-transcriber"

app = modal.App(APP_NAME)

# Container image with ffmpeg, yt-dlp, Transkun V2, Demucs, and FastAPI
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "git", "libsndfile1")
    .pip_install(
        "fastapi[standard]>=0.115.0",
        "python-multipart>=0.0.12",
        "yt-dlp>=2025.1.1",
        "transkun>=2.0.0",
        "pretty_midi>=0.2.10",
        "librosa>=0.10.2",
        "soundfile>=0.12.1",
        "demucs>=4.0.1",
        "torch>=2.2.0,<2.6.0",
        "torchaudio>=2.2.0,<2.6.0",
    )
)


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", name.lower()).strip("-")
    return s[:64] or "song"


def _to_mp3(src: Path, dst: Path, bitrate: str = "128k") -> Path:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-b:a", bitrate, str(dst)],
        check=True,
    )
    return dst


def _split_hands_dynamic(notes_raw: list[dict]) -> list[dict]:
    notes_raw.sort(key=lambda x: (x["startBeat"], x["pitch"]))
    rolling_center = 60.0
    out: list[dict] = []
    for i, rn in enumerate(notes_raw):
        p = rn["pitch"]
        if p <= 52:
            hand = "L"
        elif p >= 67:
            hand = "R"
        else:
            hand = "L" if p < rolling_center else "R"
        rolling_center = rolling_center * 0.96 + max(54, min(66, p)) * 0.04
        out.append(
            {
                "id": f"n-{i}",
                "pitch": int(p),
                "startBeat": round(float(rn["startBeat"]), 4),
                "durationBeats": round(max(0.08, float(rn["durationBeats"])), 4),
                "sustainBeats": round(max(0.08, float(rn.get("sustainBeats", rn["durationBeats"]))), 4),
                "velocity": int(rn["velocity"]),
                "hand": hand,
            }
        )
    return out


def _extract_pedal_intervals(control_changes: list, total_sec: float) -> list[tuple[float, float]]:
    """Convert MIDI CC64 sustain events into clean (start_sec, end_sec) intervals."""
    cc64 = sorted(
        (cc for cc in control_changes if getattr(cc, "number", None) == 64),
        key=lambda c: c.time,
    )
    raw_intervals: list[tuple[float, float]] = []
    down_at: float | None = None
    for cc in cc64:
        if cc.value >= 64 and down_at is None:
            down_at = float(cc.time)
        elif cc.value < 64 and down_at is not None:
            if cc.time > down_at + 0.03:
                raw_intervals.append((down_at, float(cc.time)))
            down_at = None
    if down_at is not None and total_sec > down_at + 0.03:
        raw_intervals.append((down_at, total_sec))

    # Bridge tiny micro-flutter dips (<= 60ms) so held chords never stutter or drop prematurely
    merged: list[tuple[float, float]] = []
    for start, end in raw_intervals:
        if merged and start - merged[-1][1] <= 0.06:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _apply_sustain_pedal(raw_notes_sec: list[dict], pedal_intervals: list[tuple[float, float]]) -> None:
    """Compute sustain_end_sec per note using CC64 pedal intervals and same-pitch re-articulation."""
    catch_sec = 0.06
    by_pitch: dict[int, list[dict]] = {}
    for rn in raw_notes_sec:
        by_pitch.setdefault(rn["pitch"], []).append(rn)
    for pitch_notes in by_pitch.values():
        pitch_notes.sort(key=lambda x: x["start"])
        for idx, rn in enumerate(pitch_notes):
            sustain_end = rn["end"]
            for p_start, p_end in pedal_intervals:
                # Catch notes held into or ending just before pedal-down (handles No-Ext offset jitter)
                if p_start <= sustain_end + catch_sec and p_end > sustain_end:
                    sustain_end = p_end
            # Stop sustain just before the same pitch is struck again so re-played notes articulate cleanly
            if idx + 1 < len(pitch_notes):
                next_start = pitch_notes[idx + 1]["start"]
                if sustain_end > next_start - 0.015:
                    sustain_end = max(rn["end"], next_start - 0.015)
            # Safety cap so a stuck pedal never rings forever while letting long chords breathe
            rn["sustain_end"] = min(sustain_end, rn["start"] + 12.0)


# Krumhansl-Schmuckler tonal hierarchy profiles (12 pitch classes starting at tonic)
_KS_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
_KS_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

# Chord templates: (suffix, intervals, complexity_penalty)
_CHORD_TEMPLATES: list[tuple[str, tuple[int, ...], float]] = [
    ("", (0, 4, 7), 0.00),
    ("m", (0, 3, 7), 0.00),
    ("7", (0, 4, 7, 10), 0.06),
    ("maj7", (0, 4, 7, 11), 0.06),
    ("m7", (0, 3, 7, 10), 0.05),
    ("m7b5", (0, 3, 6, 10), 0.11),
    ("dim", (0, 3, 6), 0.10),
    ("sus4", (0, 5, 7), 0.10),
    ("sus2", (0, 2, 7), 0.14),
    ("6", (0, 4, 7, 9), 0.14),
    ("m6", (0, 3, 7, 9), 0.14),
    ("add9", (0, 2, 4, 7), 0.16),
]

_MAJOR_SCALE_INTERVALS = {0, 2, 4, 5, 7, 9, 11}
_MINOR_SCALE_INTERVALS = {0, 2, 3, 5, 7, 8, 10}


def _pearson(a: list[float], b: list[float]) -> float:
    n = len(a)
    ma = sum(a) / n
    mb = sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = math.sqrt(sum((x - ma) ** 2 for x in a))
    db = math.sqrt(sum((y - mb) ** 2 for y in b))
    if da == 0 or db == 0:
        return -1.0
    return num / (da * db)


def _detect_key(notes: list[dict], total_beats: int) -> tuple[int, bool]:
    """Detect song tonic (0..11) and mode using Krumhansl-Schmuckler correlation.

    Uses the entire song's duration*velocity-weighted pitch-class histogram so an
    intro chord (e.g. bVII / Ab in Bb major) never hijacks the song's key.
    """
    if not notes:
        return 0, False

    hist = [0.0] * 12
    tail_start = max(0.0, float(total_beats) - 8.0)
    for n in notes:
        dur = max(0.08, float(n.get("sustainBeats", n["durationBeats"])))
        vel = max(10.0, float(n["velocity"])) / 100.0
        w = dur * vel
        # Give gentle extra weight to bass roots and the final cadence bars
        if n["pitch"] < 55:
            w *= 1.35
        if n["startBeat"] >= tail_start:
            w *= 1.25
        hist[n["pitch"] % 12] += w

    best_score = -2.0
    best_key = (0, False)
    for tonic in range(12):
        rotated = [hist[(tonic + i) % 12] for i in range(12)]
        maj_score = _pearson(rotated, _KS_MAJOR)
        if maj_score > best_score:
            best_score = maj_score
            best_key = (tonic, False)
        min_score = _pearson(rotated, _KS_MINOR)
        if min_score > best_score:
            best_score = min_score
            best_key = (tonic, True)
    return best_key


def _match_chord_window(
    window_notes: list[dict],
    key_pc: int | None = None,
    key_minor: bool = False,
) -> tuple[int, str, int | None] | None:
    if not window_notes:
        return None

    pc_weight = [0.0] * 12
    bass_weight = [0.0] * 12
    lowest_note: dict | None = None
    for n in window_notes:
        dur = max(0.08, float(n.get("sustainBeats", n["durationBeats"])))
        vel = max(10.0, float(n["velocity"])) / 100.0
        w = dur * vel
        pc = n["pitch"] % 12
        pc_weight[pc] += w
        if n["pitch"] < 58:
            bass_weight[pc] += w * (1.6 if n["pitch"] < 48 else 1.2)
            if lowest_note is None or n["pitch"] < lowest_note["pitch"]:
                lowest_note = n

    total_w = sum(pc_weight)
    if total_w <= 0:
        return None

    norm_pc = [w / total_w for w in pc_weight]

    # Identify strongest bass pitch class independently of chord root (for slash chords)
    bass_pc: int | None = None
    if max(bass_weight) > 0:
        bass_pc = max(range(12), key=lambda pc: bass_weight[pc])
    elif lowest_note is not None:
        bass_pc = lowest_note["pitch"] % 12

    scale_pcs: set[int] | None = None
    if key_pc is not None:
        intervals = _MINOR_SCALE_INTERVALS if key_minor else _MAJOR_SCALE_INTERVALS
        scale_pcs = {(key_pc + iv) % 12 for iv in intervals}

    best_score = -999.0
    best_root = bass_pc if bass_pc is not None else max(range(12), key=lambda pc: norm_pc[pc])
    best_qual = ""

    for root in range(12):
        # Skip roots that barely appear in the window unless they are strong bass
        root_energy = norm_pc[root]
        for qual, ivs, penalty in _CHORD_TEMPLATES:
            tone_pcs = {(root + iv) % 12 for iv in ivs}
            in_chord = sum(norm_pc[pc] for pc in tone_pcs)
            out_chord = 1.0 - in_chord
            # Coverage: reward templates whose tones are actually present
            covered = sum(1 for pc in tone_pcs if norm_pc[pc] >= 0.08) / len(tone_pcs)
            # Mild root preference when root matches bass or has strong weight
            root_bonus = 0.08 if bass_pc == root else 0.0
            root_bonus += 0.05 * min(1.0, root_energy * 3.0)
            # Diatonic bonus keeps ambiguous slash/cluster chords faithful to the song key
            diatonic_bonus = 0.0
            if scale_pcs is not None and tone_pcs.issubset(scale_pcs):
                diatonic_bonus = 0.045
            score = in_chord * 1.15 + covered * 0.45 - out_chord * 0.55 - penalty + root_bonus + diatonic_bonus
            if score > best_score:
                best_score = score
                best_root = root
                best_qual = qual

    # Only emit slash bass when a genuine low bass note differs from the chord root
    slash_bass: int | None = None
    if bass_pc is not None and bass_pc != best_root and norm_pc[bass_pc] >= 0.06:
        slash_bass = bass_pc

    return best_root, best_qual, slash_bass


def _infer_bar_chords(
    notes: list[dict],
    total_beats: int,
    beats_per_bar: int = 4,
    key_pc: int | None = None,
    key_minor: bool = False,
) -> list[dict]:
    """Infer half-bar (2-beat) chords with slash-bass support, merging repeats."""
    step = 2 if beats_per_bar >= 4 else beats_per_bar
    chords: list[dict] = []

    for b in range(0, int(total_beats), step):
        # Include notes sounding inside [b, b + step) (not just starting in it)
        win_notes = [
            n
            for n in notes
            if n["startBeat"] < b + step
            and n["startBeat"] + max(n["durationBeats"], n.get("sustainBeats", 0.0)) > b + 0.05
        ]
        matched = _match_chord_window(win_notes, key_pc=key_pc, key_minor=key_minor)
        if matched is None:
            continue
        root_pc, quality, bass_pc = matched

        # Merge consecutive identical chords inside the same bar for clean sheet music
        if (
            chords
            and (b % beats_per_bar != 0)
            and chords[-1]["rootPc"] == root_pc
            and chords[-1]["quality"] == quality
            and chords[-1].get("bassPc") == bass_pc
            and chords[-1]["startBeat"] + chords[-1]["durationBeats"] == b
        ):
            chords[-1]["durationBeats"] += step
            continue

        evt: dict = {
            "startBeat": b,
            "durationBeats": step,
            "rootPc": root_pc,
            "quality": quality,
        }
        if bass_pc is not None:
            evt["bassPc"] = bass_pc
        chords.append(evt)
    return chords


def _merge_retriggered_notes(inst_notes: list[dict]) -> list[dict]:
    """Merge micro-retriggered fragments of the same sustained pitch.

    When reverb tails or synth shimmer wobble on a held piano note, Transkun
    can split one sustained note into 2-4 rapid same-pitch hits. Merge back
    only when the fragment starts closely after (or overlaps) the previous hit
    AND is not a deliberate louder/fresh re-strike.
    """
    by_pitch: dict[int, list[dict]] = {}
    for rn in inst_notes:
        by_pitch.setdefault(rn["pitch"], []).append(rn)

    merged: list[dict] = []
    for pitch_notes in by_pitch.values():
        pitch_notes.sort(key=lambda x: x["start"])
        cur = dict(pitch_notes[0])
        for nxt in pitch_notes[1:]:
            gap = nxt["start"] - cur["end"]
            nxt_dur = nxt["end"] - nxt["start"]
            is_tail_continuation = (
                gap <= 0.08
                and nxt["velocity"] <= cur["velocity"] + 2
                and (nxt_dur <= 0.20 or gap <= 0.0)
            )
            if is_tail_continuation:
                cur["end"] = max(cur["end"], nxt["end"])
                cur["velocity"] = max(cur["velocity"], nxt["velocity"])
            else:
                merged.append(cur)
                cur = dict(nxt)
        merged.append(cur)

    merged.sort(key=lambda x: (x["start"], x["pitch"]))
    return merged


def _filter_synth_bleed_notes(inst_notes: list[dict]) -> list[dict]:
    """Remove ultra-high bell/shimmer synth harmonic clusters mistaken for piano.

    Preserves clean single high piano melody notes (e.g. high C6-C7 runs), while
    filtering faint high ghosts and simultaneous tight semitone/whole-tone
    overtone clusters above D6 (MIDI >= 86).
    """
    if not inst_notes:
        return inst_notes

    cleaned: list[dict] = []
    for idx, rn in enumerate(inst_notes):
        p = rn["pitch"]
        dur = rn["end"] - rn["start"]
        vel = rn["velocity"]
        if p >= 88 and vel < 32:
            continue
        if p >= 86 and dur < 0.35:
            # Check for tight simultaneous harmonic neighbor (1-2 semitones away)
            has_close_neighbor = False
            for j, other in enumerate(inst_notes):
                if j == idx:
                    continue
                if abs(other["start"] - rn["start"]) > 0.08:
                    continue
                if 1 <= abs(other["pitch"] - p) <= 2 and other["velocity"] >= vel:
                    has_close_neighbor = True
                    break
            if has_close_neighbor and vel < 55:
                continue
        cleaned.append(rn)
    return cleaned


def _normalize_for_transkun(src: Path, dst: Path, gentle_level: bool = False) -> Path:
    """Convert any audio to clean 44.1kHz stereo PCM WAV without pumping tails.

    Compressing sustained reverb/bell tails causes Transkun V2 to split held
    notes into repeated hits and boosts non-piano shimmer. Keep dynamics natural
    with only a peak safety limiter.
    """
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src)]
    if gentle_level:
        cmd.extend([
            "-af",
            "alimiter=limit=0.95:level=disabled",
        ])
    cmd.extend(["-ar", "44100", "-ac", "2", "-sample_fmt", "s16", str(dst)])
    subprocess.run(cmd, check=True)
    return dst


def _build_harmonic_mix(stem_dir: Path, out_wav: Path) -> Path | None:
    """Blend htdemucs_6s harmonic stems (piano + other + bass) into one WAV.

    htdemucs_6s frequently ducks or misroutes keys, Rhodes, organ, and synth
    chords into ``other.wav`` during full-band sections. Blending ``piano``
    (boosted) with ``other`` and light ``bass`` removes drums and lead vocals
    without ever muting full-band chord/melody sections.
    """
    weighted_stems: list[tuple[Path, float]] = []
    for name, gain in (("piano.wav", 1.25), ("other.wav", 0.75), ("bass.wav", 0.35)):
        p = stem_dir / name
        if p.exists():
            weighted_stems.append((p, gain))

    if not weighted_stems:
        return None
    if len(weighted_stems) == 1:
        return weighted_stems[0][0]

    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    filter_parts: list[str] = []
    mix_inputs: list[str] = []
    for idx, (stem_path, gain) in enumerate(weighted_stems):
        cmd.extend(["-i", str(stem_path)])
        label = f"[s{idx}]"
        filter_parts.append(f"[{idx}:a]volume={gain}{label}")
        mix_inputs.append(label)

    filter_complex = ";".join(filter_parts) + (
        f";{''.join(mix_inputs)}amix=inputs={len(weighted_stems)}:normalize=0:dropout_transition=0,"
        "alimiter=limit=0.95:level=disabled[out]"
    )
    cmd.extend([
        "-filter_complex",
        filter_complex,
        "-map",
        "[out]",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-sample_fmt",
        "s16",
        str(out_wav),
    ])
    subprocess.run(cmd, check=True)
    return out_wav


def _separate_full_band(audio_path: Path, work_dir: Path, device_flag: str = "cpu") -> tuple[Path, Path | None]:
    sep_root = work_dir / "stems"
    sep_root.mkdir(parents=True, exist_ok=True)
    # Normalize to clean 44.1kHz stereo WAV so Demucs handles phone M4A/MP3 reliably
    norm_wav = work_dir / "input_44k.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(audio_path),
            "-ar",
            "44100",
            "-ac",
            "2",
            str(norm_wav),
        ],
        check=True,
    )
    subprocess.run(
        [
            "demucs",
            "-n",
            "htdemucs_6s",
            "--shifts",
            "0",
            "-d",
            device_flag,
            "-o",
            str(sep_root),
            str(norm_wav),
        ],
        check=True,
    )
    stem_dir = sep_root / "htdemucs_6s" / norm_wav.stem
    piano_wav = stem_dir / "piano.wav"
    piano_mp3 = _to_mp3(piano_wav, work_dir / "isolated_piano.mp3", "128k") if piano_wav.exists() else None

    harmonic_wav = _build_harmonic_mix(stem_dir, work_dir / "harmonic_mix.wav")
    if harmonic_wav is not None:
        return harmonic_wav, piano_mp3
    if piano_wav.exists():
        return piano_wav, piano_mp3
    return norm_wav, None


def _run_transcription_pipeline(
    audio_path: Path,
    title: str,
    work_dir: Path,
    song_type: Literal["solo_piano", "full_band", "full_mix"] = "full_band",
) -> dict:
    import librosa
    import pretty_midi
    import torch

    slug = _slugify(title)
    device_flag = "cuda" if torch.cuda.is_available() else "cpu"

    # Always export compressed original.mp3 so IvoryPrep's "Song + Piano" mode works
    orig_mp3 = _to_mp3(audio_path, work_dir / "original.mp3", "128k")

    piano_mp3: Path | None = None
    if song_type == "full_band":
        raw_tx_wav, piano_mp3 = _separate_full_band(audio_path, work_dir, device_flag)
    else:
        raw_tx_wav = audio_path

    # Always feed Transkun V2 a clean 44.1kHz stereo PCM WAV without compressor pumping
    tx_wav = _normalize_for_transkun(raw_tx_wav, work_dir / "tx_input_44k.wav", gentle_level=False)

    mid_path = work_dir / f"{slug}.mid"
    subprocess.run(
        ["transkun", str(tx_wav), str(mid_path), "--device", device_flag],
        check=True,
    )

    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    tempo_est, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm_val = float(tempo_est[0] if hasattr(tempo_est, "__len__") else tempo_est) or 100.0
    bpm = max(40, min(220, round(bpm_val)))

    pm = pretty_midi.PrettyMIDI(str(mid_path))
    raw_notes_sec: list[dict] = []
    pedal_intervals: list[tuple[float, float]] = []
    audio_dur = float(len(y)) / float(sr) if sr else 0.0

    # Filter phantom resonance/bleed blips while keeping soft inner voicings & grace notes intact.
    min_vel = 14 if song_type == "solo_piano" else 20
    min_dur = 0.04 if song_type == "solo_piano" else 0.05

    for inst in pm.instruments:
        if inst.is_drum:
            continue
        inst_pedals = _extract_pedal_intervals(inst.control_changes, audio_dur)
        pedal_intervals.extend(inst_pedals)
        inst_notes: list[dict] = []
        for n in inst.notes:
            dur = float(n.end) - float(n.start)
            vel = int(n.velocity)
            if vel < min_vel or dur < min_dur:
                continue
            inst_notes.append(
                {
                    "pitch": int(n.pitch),
                    "start": float(n.start),
                    "end": max(float(n.start) + 0.04, float(n.end)),
                    "velocity": vel,
                }
            )
        # Merge sustained notes split into rapid same-pitch hits by reverb/shimmer
        inst_notes = _merge_retriggered_notes(inst_notes)
        # Remove ultra-high bell/shimmer synth harmonic clusters mistaken for piano
        if song_type != "solo_piano":
            inst_notes = _filter_synth_bleed_notes(inst_notes)
        _apply_sustain_pedal(inst_notes, inst_pedals)
        raw_notes_sec.extend(inst_notes)

    raw_notes: list[dict] = []
    for rn in raw_notes_sec:
        s_beat = rn["start"] * bpm / 60.0
        d_beat = max(0.08, (rn["end"] - rn["start"]) * bpm / 60.0)
        sus_beat = max(d_beat, (rn.get("sustain_end", rn["end"]) - rn["start"]) * bpm / 60.0)
        raw_notes.append(
            {
                "pitch": rn["pitch"],
                "startBeat": s_beat,
                "durationBeats": d_beat,
                "sustainBeats": sus_beat,
                "velocity": rn["velocity"],
            }
        )

    notes = _split_hands_dynamic(raw_notes)
    max_beat = max(
        (n["startBeat"] + max(n["durationBeats"], n.get("sustainBeats", 0.0)) for n in notes),
        default=16.0,
    )
    total_beats = int(math.ceil(max(max_beat, audio_dur * bpm / 60.0) / 4.0) * 4)
    key_pc, key_minor = _detect_key(notes, total_beats)
    chords = _infer_bar_chords(notes, total_beats, 4, key_pc=key_pc, key_minor=key_minor)

    pedal_intervals.sort(key=lambda iv: iv[0])
    pedal_events = [
        {
            "startBeat": round(p_start * bpm / 60.0, 4),
            "endBeat": round(p_end * bpm / 60.0, 4),
        }
        for p_start, p_end in pedal_intervals
    ]

    song_data = {
        "id": f"modal-{slug}",
        "title": title,
        "artist": "Transkun V2",
        "bpm": bpm,
        "timeSignature": [4, 4],
        "keyPc": int(key_pc),
        "keyMinor": bool(key_minor),
        "totalBeats": total_beats,
        "notes": notes,
        "chords": chords,
        "pedalEvents": pedal_events,
        "source": "gig-pack",
    }

    result: dict = {
        "song": song_data,
        "bandAudioBase64": base64.b64encode(orig_mp3.read_bytes()).decode("ascii"),
    }
    if piano_mp3 and piano_mp3.exists():
        result["pianoAudioBase64"] = base64.b64encode(piano_mp3.read_bytes()).decode("ascii")
    return result


@app.function(
    image=image,
    # NOTE: Modal requires a payment method on file for T4 GPU functions.
    # Running on 4 vCPU works on the card-less $1 free tier and cuts htdemucs_6s
    # + Transkun time roughly in half; swap to gpu="T4" once a card is added.
    cpu=4.0,
    memory=8192,
    timeout=900,
    scaledown_window=60,
)
def transcribe_audio_worker(
    audio_bytes: bytes,
    filename: str,
    song_type: Literal["solo_piano", "full_band", "full_mix"] = "full_band",
) -> dict:
    work_dir = Path(tempfile.mkdtemp(prefix="ivoryprep_job_"))
    try:
        suffix = Path(filename or "upload.mp3").suffix or ".mp3"
        raw_path = work_dir / f"input{suffix}"
        raw_path.write_bytes(audio_bytes)
        title = Path(filename or "Uploaded Song").stem
        return _run_transcription_pipeline(raw_path, title, work_dir, song_type)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


@app.function(
    image=image,
    # NOTE: Lightweight web endpoint; heavy ML runs in transcribe_audio_worker
    cpu=2.0,
    memory=4096,
    timeout=900,
    scaledown_window=60,
)
@modal.asgi_app()
def fastapi_app():
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel

    web_app = FastAPI(title="IvoryPrep Transkun V2 API")
    web_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    class TranscribeRequest(BaseModel):
        url: str
        song_type: Literal["solo_piano", "full_band", "full_mix"] = "solo_piano"

    @web_app.get("/health")
    def health():
        return {
            "ok": True,
            "engine": "transkun-v2",
            "version": 7,
            "asyncJobs": True,
            "modes": ["full_band", "full_mix", "solo_piano"],
        }

    @web_app.post("/transcribe-file-async")
    async def transcribe_file_async(
        file: UploadFile = File(...),
        song_type: Literal["solo_piano", "full_band", "full_mix"] = Form("full_band"),
    ):
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
        call = transcribe_audio_worker.spawn(
            data, file.filename or "upload.mp3", song_type
        )
        return {"jobId": call.object_id, "status": "queued"}

    @web_app.get("/jobs/{job_id}")
    def get_job_status(job_id: str):
        if not job_id.startswith("fc-"):
            raise HTTPException(status_code=400, detail="Invalid job ID.")
        try:
            fc = modal.FunctionCall.from_id(job_id)
            result = fc.get(timeout=0)
            return {"status": "done", "result": result}
        except TimeoutError:
            return {"status": "running"}
        except Exception as exc:
            err_msg = str(exc)
            if "not finished" in err_msg.lower() or "timeout" in err_msg.lower():
                return {"status": "running"}
            return {"status": "error", "detail": err_msg}

    @web_app.post("/transcribe")
    def transcribe_youtube(req: TranscribeRequest):
        url = req.url.strip()
        if not url:
            raise HTTPException(status_code=400, detail="Missing YouTube URL.")
        work_dir = Path(tempfile.mkdtemp(prefix="ivoryprep_yt_"))
        try:
            out_tpl = str(work_dir / "%(title).60s.%(ext)s")
            dl = subprocess.run(
                [
                    "yt-dlp",
                    "-x",
                    "--audio-format",
                    "wav",
                    "--audio-quality",
                    "0",
                    "--no-playlist",
                    "-o",
                    out_tpl,
                    url,
                ],
                capture_output=True,
                text=True,
            )
            if dl.returncode != 0:
                err_txt = (dl.stderr or dl.stdout or "").lower()
                if "sign in to confirm" in err_txt or "not a bot" in err_txt:
                    raise HTTPException(
                        status_code=503,
                        detail=(
                            "YouTube blocked direct download from the cloud server (bot verification). "
                            "Upload the MP3/WAV/M4A file directly in IvoryPrep instead."
                        ),
                    )
                raise HTTPException(
                    status_code=500,
                    detail=f"YouTube download failed (exit {dl.returncode}).",
                )
            wavs = sorted(work_dir.glob("*.wav"))
            if not wavs:
                raise HTTPException(
                    status_code=400,
                    detail="Could not extract audio from that YouTube URL.",
                )
            audio_file = wavs[0]
            return _run_transcription_pipeline(
                audio_file, audio_file.stem, work_dir, req.song_type
            )
        except HTTPException:
            raise
        except subprocess.CalledProcessError as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Transcription step failed (exit {exc.returncode}).",
            ) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    @web_app.post("/transcribe-file")
    async def transcribe_file(
        file: UploadFile = File(...),
        song_type: Literal["solo_piano", "full_band", "full_mix"] = Form("solo_piano"),
    ):
        work_dir = Path(tempfile.mkdtemp(prefix="ivoryprep_file_"))
        try:
            suffix = Path(file.filename or "upload.mp3").suffix or ".mp3"
            raw_path = work_dir / f"input{suffix}"
            raw_path.write_bytes(await file.read())
            title = Path(file.filename or "Uploaded Song").stem
            return _run_transcription_pipeline(raw_path, title, work_dir, song_type)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    return web_app
