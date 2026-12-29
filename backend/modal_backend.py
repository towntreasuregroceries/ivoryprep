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
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import modal

APP_NAME = "ivoryprep-transcriber"

app = modal.App(APP_NAME)

TRANSKUN_V2_AUG_DIR = Path("/opt/models/transkun_v2_aug")
TRANSKUN_V2_AUG_GDRIVE_ID = "1Hg5ua8vYdtg1Y-MnXD0mLyhRK9Srd7hm"
TRANSKUN_V2_AUG_SHA256 = "8bd6b4b5ddf9ce8c5f296a57859eec9f166cd337c35245ec2a2576d90be68c4c"

# Optional neural upgrades. All are installed best-effort (|| true) so a missing
# package or an incompatible dependency never breaks the Modal image build; the
# pipeline auto-falls back to the built-in librosa/heuristic path when absent.
#  - bs-roformer-infer: BS-RoFormer-SW 6-stem separator (~7.83 dB SDR piano stem).
#    Too slow for Modal CPU by default — use it via SEPARATOR="bs_roformer_sw"
#    on a GPU-enabled deployment, or run it on Colab (see IvoryPrep_0Bob_Pipeline.ipynb).
#  - python-audio-separator: UVR5-style de-reverb (dereverb_echo_mbr_fused.ckpt).
#  - PM2S (github.com/cheriell/PM2S): neural beat/downbeat/key/time-signature
#    inference; downloads its Zenodo weights on first use.
DEREVERB_MODEL = os.getenv("DEREVERB_MODEL", "dereverb_echo_mbr_fused")
DEREVERB_ENABLED = os.getenv("DEREVERB_ENABLED", "1").strip().lower() not in ("0", "false", "off")
PM2S_ENABLED = os.getenv("PM2S_ENABLED", "1").strip().lower() not in ("0", "false", "off")

# Container image with ffmpeg, yt-dlp, Transkun V2 (+ V2 Aug checkpoint), Demucs, and FastAPI
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "git", "libsndfile1", "unzip")
    .pip_install(
        "fastapi[standard]>=0.115.0",
        "python-multipart>=0.0.12",
        "yt-dlp>=2025.1.1",
        "transkun>=2.0.0",
        "pretty_midi>=0.2.10",
        "librosa>=0.10.2",
        "soundfile>=0.12.1",
        "demucs>=4.0.1",
        "gdown>=5.2.0",
        "torch>=2.2.0,<2.6.0",
        "torchaudio>=2.2.0,<2.6.0",
    )
    .run_commands(
        "mkdir -p /opt/models/transkun_v2_aug && "
        f"gdown https://drive.google.com/uc?id={TRANSKUN_V2_AUG_GDRIVE_ID} -O /tmp/tk_v2_aug.zip && "
        "unzip -q -o /tmp/tk_v2_aug.zip -d /opt/models/transkun_v2_aug && "
        "rm -f /tmp/tk_v2_aug.zip && "
        f"test \"$(sha256sum /opt/models/transkun_v2_aug/*/checkpoint.pt | awk '{{print $1}}')\" = \"{TRANSKUN_V2_AUG_SHA256}\" && "
        "echo 'Transkun V2 Aug downloaded and SHA-256 verified'"
    )
    # Best-effort optional upgrades (never fail the build).
    .run_commands(
        "pip install -q --no-cache-dir bs-roformer-infer || echo 'bs-roformer-infer unavailable (htdemucs_6s fallback)'"
    )
    .run_commands(
        "pip install -q --no-cache-dir python-audio-separator || echo 'python-audio-separator unavailable (de-reverb skipped)'"
    )
    .run_commands(
        "pip install -q --no-cache-dir 'git+https://github.com/cheriell/PM2S.git' || echo 'PM2S unavailable (librosa fallback)'"
    )
)


def _find_transkun_v2_aug() -> tuple[Path, Path] | None:
    """Locate and SHA-256 verify the downloaded Transkun V2 Aug checkpoint + config."""
    import hashlib

    if not TRANSKUN_V2_AUG_DIR.exists():
        return None
    pts = sorted(TRANSKUN_V2_AUG_DIR.rglob("*.pt"))
    confs = sorted(TRANSKUN_V2_AUG_DIR.rglob("*.conf"))
    if not pts or not confs:
        return None
    for pt in pts:
        h = hashlib.sha256()
        with pt.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() == TRANSKUN_V2_AUG_SHA256:
            # Prefer a .conf in the same folder as the checkpoint
            local_confs = sorted(pt.parent.glob("*.conf"))
            return pt, (local_confs[0] if local_confs else confs[0])
    return None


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
        elif k > 5:
            cost += 80.0 * (k - 4)
        if span <= 12:
            return cost
        if span <= 14:
            return cost + 1.8 * (span - 12)
        if span <= 16:
            return cost + 3.6 + 4.5 * (span - 14)
        return cost + 12.6 + 50.0 * (span - 16)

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
    for i, evt in enumerate(out):
        evt["id"] = f"n-{i}"
    return out


def _tag_grace_notes(raw_notes_sec: list[dict]) -> None:
    """Flag short ornamental notes (15–55ms) resolving rapidly into a nearby pitch."""
    raw_notes_sec.sort(key=lambda x: (x["start"], x["pitch"]))
    n = len(raw_notes_sec)
    for i, rn in enumerate(raw_notes_sec):
        dur = rn["end"] - rn["start"]
        if not (0.015 <= dur <= 0.055):
            continue
        for j in range(i + 1, min(n, i + 8)):
            nxt = raw_notes_sec[j]
            gap = nxt["start"] - rn["start"]
            if gap > 0.14:
                break
            if gap < 0.012:
                continue
            nxt_dur = nxt["end"] - nxt["start"]
            pitch_dist = abs(nxt["pitch"] - rn["pitch"])
            if 1 <= pitch_dist <= 4 and nxt_dur >= max(dur * 1.8, 0.09):
                rn["isGrace"] = True
                break


def _extract_pedal_intervals(control_changes: list, total_sec: float) -> list[tuple[float, float]]:
    """Convert MIDI CC64 sustain events into crisp (start_sec, end_sec) intervals.

    Uses only a tiny 15ms debounce so intentional 30–60ms re-pedals stay separate
    and chord changes never smear together.
    """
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
            if cc.time > down_at + 0.02:
                raw_intervals.append((down_at, float(cc.time)))
            down_at = None
    if down_at is not None and total_sec > down_at + 0.02:
        raw_intervals.append((down_at, total_sec))

    # Only debounce sensor/frame glitches (<= 15ms), preserving crisp syncopated re-pedals
    merged: list[tuple[float, float]] = []
    for start, end in raw_intervals:
        if merged and start - merged[-1][1] <= 0.015:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _apply_sustain_pedal(
    raw_notes_sec: list[dict],
    pedal_intervals: list[tuple[float, float]],
    already_pedal_extended: bool = False,
) -> None:
    """Compute sustain_end_sec per note without double-extending pedal-extended models.

    Transkun V2 Aug outputs note offsets already extended by the sustain pedal;
    re-extending them with CC64 catch windows smears notes across pedal changes.
    Only extend with CC64 when using a No-Pedal-Ext checkpoint.
    """
    catch_sec = 0.025
    by_pitch: dict[int, list[dict]] = {}
    for rn in raw_notes_sec:
        by_pitch.setdefault(rn["pitch"], []).append(rn)
    for pitch_notes in by_pitch.values():
        pitch_notes.sort(key=lambda x: x["start"])
        for idx, rn in enumerate(pitch_notes):
            sustain_end = rn["end"]
            if not already_pedal_extended:
                for p_start, p_end in pedal_intervals:
                    if p_start <= sustain_end + catch_sec and p_end > sustain_end:
                        sustain_end = p_end
            # Stop sustain (and pedal-extended visual end) just before the same pitch is struck again
            if idx + 1 < len(pitch_notes):
                next_start = pitch_notes[idx + 1]["start"]
                if sustain_end > next_start - 0.015:
                    sustain_end = max(rn["start"] + 0.03, next_start - 0.015)
                if already_pedal_extended and rn["end"] > next_start - 0.02:
                    rn["end"] = max(rn["start"] + 0.03, next_start - 0.02)
            # Safety cap so a stuck pedal never rings forever while letting long chords breathe
            rn["sustain_end"] = min(sustain_end, rn["start"] + 12.0)


# Krumhansl-Schmuckler tonal hierarchy profiles (12 pitch classes starting at tonic)
_KS_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
_KS_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

# Expanded chord templates: (suffix, intervals, complexity_penalty)
_CHORD_TEMPLATES: list[tuple[str, tuple[int, ...], float]] = [
    ("", (0, 4, 7), 0.00),
    ("m", (0, 3, 7), 0.00),
    ("7", (0, 4, 7, 10), 0.05),
    ("maj7", (0, 4, 7, 11), 0.05),
    ("m7", (0, 3, 7, 10), 0.04),
    ("m7b5", (0, 3, 6, 10), 0.10),
    ("dim", (0, 3, 6), 0.09),
    ("dim7", (0, 3, 6, 9), 0.12),
    ("aug", (0, 4, 8), 0.13),
    ("sus4", (0, 5, 7), 0.09),
    ("sus2", (0, 2, 7), 0.12),
    ("7sus4", (0, 5, 7, 10), 0.12),
    ("6", (0, 4, 7, 9), 0.16),
    ("m6", (0, 3, 7, 9), 0.16),
    ("6/9", (0, 4, 7, 9, 2), 0.28),
    ("add9", (0, 2, 4, 7), 0.18),
    ("maj9", (0, 4, 7, 11, 2), 0.21),
    ("m9", (0, 3, 7, 10, 2), 0.20),
    ("9", (0, 4, 7, 10, 2), 0.20),
    ("m11", (0, 3, 7, 10, 2, 5), 0.34),
    ("11", (0, 4, 7, 10, 2, 5), 0.36),
    ("13", (0, 4, 7, 10, 2, 9), 0.36),
    ("7b9", (0, 4, 7, 10, 1), 0.32),
    ("7#9", (0, 4, 7, 10, 3), 0.32),
]

_MAJOR_SCALE_INTERVALS = {0, 2, 4, 5, 7, 9, 11}
_MINOR_SCALE_INTERVALS = {0, 2, 3, 5, 7, 8, 10}
_NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_NOTE_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
_PREFER_FLATS_MAJOR = {1, 3, 5, 6, 8, 10}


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
        if n.get("isGrace"):
            continue
        dur = max(0.06, float(n["durationBeats"]))
        vel = max(10.0, float(n["velocity"])) / 100.0
        w = dur * vel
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


def _window_pc_profile(
    window_notes: list[dict], win_start: float, win_end: float
) -> tuple[list[float], int | None, list[float]]:
    """Build onset-weighted pitch-class energy that resists stale pedal bleed."""
    pc_weight = [0.0] * 12
    bass_weight = [0.0] * 12
    lowest_note: dict | None = None
    for n in window_notes:
        if n.get("isGrace"):
            continue
        n_start = float(n["startBeat"])
        n_key_end = n_start + max(0.05, float(n["durationBeats"]))
        # Measure overlap with the key-held portion first, then gentle decay for pedal tails
        key_overlap = max(0.0, min(win_end, n_key_end) - max(win_start, n_start))
        if n_start >= win_start - 0.08:
            # Freshly articulated note inside this window gets full harmonic weight
            freshness = 1.0
            eff_dur = max(0.18, min(win_end - win_start, float(n["durationBeats"])))
        else:
            # Held over from an earlier beat — decay strongly so stale pedal tails don't hijack new chords
            age_beats = win_start - n_start
            freshness = math.exp(-age_beats / 1.4) * (0.75 if key_overlap > 0.1 else 0.30)
            eff_dur = max(0.08, key_overlap if key_overlap > 0.0 else 0.25)

        vel = max(8.0, float(n["velocity"])) / 100.0
        w = eff_dur * vel * freshness
        if w <= 1e-4:
            continue
        pc = n["pitch"] % 12
        pc_weight[pc] += w
        if n["pitch"] < 58:
            bass_weight[pc] += w * (1.7 if n["pitch"] < 48 else 1.25)
            if lowest_note is None or n["pitch"] < lowest_note["pitch"]:
                lowest_note = n

    bass_pc: int | None = None
    if max(bass_weight) > 0:
        bass_pc = max(range(12), key=lambda pc: bass_weight[pc])
    elif lowest_note is not None:
        bass_pc = lowest_note["pitch"] % 12

    return pc_weight, bass_pc, bass_weight


def _score_all_chord_states(
    norm_pc: list[float],
    bass_pc: int | None,
    scale_pcs: set[int] | None,
) -> list[tuple[int, str, float]]:
    """Return emission score for every (root, quality) template state."""
    scores: list[tuple[int, str, float]] = []
    for root in range(12):
        root_energy = norm_pc[root]
        for qual, ivs, penalty in _CHORD_TEMPLATES:
            tone_pcs = {(root + iv) % 12 for iv in ivs}
            in_chord = sum(norm_pc[pc] for pc in tone_pcs)
            out_chord = 1.0 - in_chord
            covered = sum(1 for pc in tone_pcs if norm_pc[pc] >= 0.07) / len(tone_pcs)
            root_bonus = 0.09 if bass_pc == root else 0.0
            root_bonus += 0.05 * min(1.0, root_energy * 3.0)
            diatonic_bonus = 0.05 if (scale_pcs is not None and tone_pcs.issubset(scale_pcs)) else 0.0
            score = in_chord * 1.15 + covered * 0.48 - out_chord * 0.58 - penalty + root_bonus + diatonic_bonus
            scores.append((root, qual, score))
    return scores


def _chord_transition_bonus(prev_root: int, prev_qual: str, cur_root: int, cur_qual: str) -> float:
    """Light harmonic-grammar prior: rewards holding chords & circle-of-fifths motion."""
    if prev_root == cur_root and prev_qual == cur_qual:
        return 0.14  # Strong hysteresis eliminates single-window chord flicker
    if prev_root == cur_root:
        return 0.05  # e.g. C -> Cmaj7 / Csus4 -> C
    interval = (cur_root - prev_root) % 12
    if interval in (5, 7):  # V->I or I->V / IV->I (circle of fifths)
        return 0.05
    if interval in (2, 10, 3, 4, 8, 9):  # Stepwise or relative major/minor motion
        return 0.02
    return -0.02


def _infer_bar_chords(
    notes: list[dict],
    total_beats: int,
    beats_per_bar: int = 4,
    key_pc: int | None = None,
    key_minor: bool = False,
) -> list[dict]:
    """Infer half-bar chords using onset-weighted profiles + Viterbi smoothing."""
    step = 2 if beats_per_bar >= 4 else beats_per_bar
    scale_pcs: set[int] | None = None
    if key_pc is not None:
        intervals = _MINOR_SCALE_INTERVALS if key_minor else _MAJOR_SCALE_INTERVALS
        scale_pcs = {(key_pc + iv) % 12 for iv in intervals}

    windows: list[tuple[int, list[float], int | None, list[tuple[int, str, float]]]] = []
    for b in range(0, int(total_beats), step):
        win_notes = [
            n
            for n in notes
            if n["startBeat"] < b + step
            and n["startBeat"] + max(n["durationBeats"], n.get("sustainBeats", 0.0)) > b + 0.05
        ]
        if not win_notes:
            continue
        pc_weight, bass_pc, _ = _window_pc_profile(win_notes, float(b), float(b + step))
        total_w = sum(pc_weight)
        if total_w <= 0:
            continue
        norm_pc = [w / total_w for w in pc_weight]
        em = _score_all_chord_states(norm_pc, bass_pc, scale_pcs)
        windows.append((b, norm_pc, bass_pc, em))

    if not windows:
        return []

    n_states = 12 * len(_CHORD_TEMPLATES)
    n_win = len(windows)
    # Viterbi dynamic programming across all chord windows
    dp = [[-1e9] * n_states for _ in range(n_win)]
    bp = [[0] * n_states for _ in range(n_win)]

    for s in range(n_states):
        dp[0][s] = windows[0][3][s][2]

    # Precompute root/qual index tuples once for fast transitions
    state_meta = [(em[0], em[1]) for em in windows[0][3]]
    for t in range(1, n_win):
        gap_beats = windows[t][0] - windows[t - 1][0]
        use_trans = gap_beats <= step * 2
        cur_em = windows[t][3]
        prev_dp = dp[t - 1]
        for s in range(n_states):
            c_root, c_qual = state_meta[s]
            best_val = -1e9
            best_prev = 0
            for p in range(n_states):
                val = prev_dp[p]
                if use_trans:
                    p_root, p_qual = state_meta[p]
                    val += _chord_transition_bonus(p_root, p_qual, c_root, c_qual)
                if val > best_val:
                    best_val = val
                    best_prev = p
            dp[t][s] = best_val + cur_em[s][2]
            bp[t][s] = best_prev

    # Backtrack optimal chord sequence
    path = [0] * n_win
    path[-1] = max(range(n_states), key=lambda s: dp[-1][s])
    for t in range(n_win - 2, -1, -1):
        path[t] = bp[t + 1][path[t + 1]]

    chords: list[dict] = []
    for t, state_idx in enumerate(path):
        b, norm_pc, bass_pc, _ = windows[t]
        root_pc, quality = state_meta[state_idx]
        slash_bass: int | None = None
        if bass_pc is not None and bass_pc != root_pc:
            bass_share = norm_pc[bass_pc]
            chord_ivs = next((ivs for q, ivs, _ in _CHORD_TEMPLATES if q == quality), (0, 4, 7))
            chord_pcs = {(root_pc + iv) % 12 for iv in chord_ivs}
            is_chord_tone = bass_pc in chord_pcs
            is_diatonic = scale_pcs is not None and bass_pc in scale_pcs
            if (is_chord_tone and bass_share >= 0.12) or (is_diatonic and bass_share >= 0.17) or bass_share >= 0.26:
                slash_bass = bass_pc

        # Merge consecutive identical chords inside the same bar for clean sheet music
        if (
            chords
            and (b % beats_per_bar != 0)
            and chords[-1]["rootPc"] == root_pc
            and chords[-1]["quality"] == quality
            and chords[-1].get("bassPc") == slash_bass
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
        if slash_bass is not None:
            evt["bassPc"] = slash_bass
        chords.append(evt)
    return chords



def _gemini_edit_plan(
    instruction: str,
    notes: list[dict],
    bpm: float,
    time_signature: list[int],
    selected_ids: list[str],
) -> dict | None:
    """Translate a plain-English practice edit into a validated symbolic plan.

    Optional server-side "Tony" planner: the model never touches audio and never
    returns note data — only a small, whitelisted plan the client applies locally
    (so every change lands on the client's undo stack). Returns None when Gemini
    is unavailable, so callers can fall back to the client-side parser.
    """
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or not instruction.strip() or not notes:
        return None

    # Keep the prompt small: cap the note list, send only what matters.
    compact_notes = [
        {
            "id": n.get("id"),
            "p": n.get("pitch"),
            "b": round(float(n.get("startBeat", 0.0)), 3),
            "d": round(float(n.get("durationBeats", 0.0)), 3),
            "h": n.get("hand"),
            "v": n.get("velocity"),
        }
        for n in notes[:2500]
    ]
    selection = selected_ids[:400]

    prompt = (
        "You are Tony, a piano-score editing assistant inside IvoryPrep. "
        "Translate the user's instruction into a STRICT JSON edit plan. "
        "Allowed fields only: "
        '{"dSemitones": int (-24..24), "dBeats": number (-8..8), "resizeBeats": number (-2..4), '
        '"hand": "L"|"R"|null, "deleteBars": [int, ...], "quantizeGrid": number|null '
        '(0.0625|0.125|0.25|0.5|1), "velocity": int|null (1..127), "explanation": string}. '
        "Never invent note ids. Bar numbers are 1-based. If the instruction targets a "
        "selection, leave bar fields empty; if it names bars, fill deleteBars or leave "
        "everything 0/null. Omit fields that do not apply. "
        f"tempo={bpm} bpm, timeSignature={time_signature}, "
        f"selectedNoteCount={len(selection)}, totalNotes={len(compact_notes)}. "
        f"Instruction: {instruction.strip()} "
        f"Selected note ids: {json.dumps(selection)} "
        f"Notes: {json.dumps(compact_notes, separators=(',', ':'))}"
    )

    body = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
    ).encode("utf-8")

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-3.5-flash-lite:generateContent?key={api_key}"
    )
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        plan = json.loads(raw["candidates"][0]["content"]["parts"][0]["text"])
    except Exception:
        return None
    if not isinstance(plan, dict):
        return None

    def _num(key: str, lo: float, hi: float, cast=float):
        val = plan.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None
        return cast(max(lo, min(hi, val)))

    clean: dict = {}
    for key, lo, hi in (
        ("dSemitones", -24, 24),
        ("dBeats", -8, 8),
        ("resizeBeats", -2, 4),
        ("velocity", 1, 127),
    ):
        val = _num(key, lo, hi, int if key in ("dSemitones", "velocity") else float)
        if val is not None and val != 0:
            clean[key] = val
    hand = plan.get("hand")
    if hand in ("L", "R"):
        clean["hand"] = hand
    grid = _num("quantizeGrid", 0.0625, 1, float)
    if grid is not None and grid > 0:
        nearest = min([0.0625, 0.125, 0.25, 0.5, 1.0], key=lambda g: abs(g - grid))
        clean["quantizeGrid"] = nearest
    bars = plan.get("deleteBars")
    if isinstance(bars, list):
        clean["deleteBars"] = sorted(
            {int(b) for b in bars if isinstance(b, (int, float)) and 1 <= int(b) <= 999}
        )
    explanation = plan.get("explanation")
    clean["explanation"] = explanation.strip()[:280] if isinstance(explanation, str) else ""
    return clean if any(k in clean for k in ("dSemitones", "dBeats", "resizeBeats", "hand", "deleteBars", "quantizeGrid", "velocity")) else None


def _polish_chords_with_gemini(
    chords: list[dict],
    notes: list[dict],
    key_pc: int,
    key_minor: bool,
    total_beats: int,
) -> list[dict]:
    """Optional free-tier Gemini symbolic chord polish (never sends raw audio).

    Runs only when GEMINI_API_KEY is configured. Gracefully returns the Viterbi
    chords on any missing key, rate limit, timeout, or schema mismatch.
    """
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or not chords or len(chords) > 220:
        return chords

    eff_maj = (key_pc + 3) % 12 if key_minor else key_pc
    names = _NOTE_NAMES_FLAT if eff_maj in _PREFER_FLATS_MAJOR else _NOTE_NAMES_SHARP
    valid_quals = {q for q, _, _ in _CHORD_TEMPLATES}

    payload_windows = []
    for idx, ch in enumerate(chords):
        s_b = float(ch["startBeat"])
        e_b = s_b + float(ch["durationBeats"])
        win = [
            n
            for n in notes
            if not n.get("isGrace")
            and n["startBeat"] < e_b
            and n["startBeat"] + float(n["durationBeats"]) > s_b + 0.04
        ]
        pc_w, bass_pc, _ = _window_pc_profile(win, s_b, e_b)
        top_pcs = [
            names[pc]
            for pc in sorted(range(12), key=lambda p: pc_w[p], reverse=True)[:6]
            if pc_w[pc] > 0.05
        ]
        payload_windows.append(
            {
                "i": idx,
                "b": ch["startBeat"],
                "bass": names[bass_pc] if bass_pc is not None else None,
                "pcs": top_pcs,
                "guess": f"{ch['rootPc']}:{ch['quality']}"
                + (f"/{ch['bassPc']}" if "bassPc" in ch else ""),
            }
        )

    prompt = (
        f"You are a harmonic analyst. Song key: {names[key_pc]}{'m' if key_minor else ''} "
        f"(rootPc={key_pc}, totalBeats={total_beats}). "
        f"Refine each chord guess using ONLY the sounding pitch classes (pcs) and bass note. "
        f"Allowed qualities: {sorted(valid_quals)}. "
        f"Return STRICT JSON array of objects with integer rootPc (0-11), string quality (from allowed), "
        f"optional integer bassPc (0-11 or null), and matching index i. Do not change i or omit items.\n"
        f"Data: {json.dumps(payload_windows, separators=(',', ':'))}"
    )

    body = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
    ).encode("utf-8")

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-3.5-flash-lite:generateContent?key={api_key}"
    )
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        txt = raw["candidates"][0]["content"]["parts"][0]["text"]
        items = json.loads(txt)
        if not isinstance(items, list):
            return chords
        refined = [dict(c) for c in chords]
        for it in items:
            if not isinstance(it, dict):
                continue
            idx = it.get("i")
            r_pc = it.get("rootPc")
            qual = it.get("quality")
            b_pc = it.get("bassPc")
            if (
                isinstance(idx, int)
                and 0 <= idx < len(refined)
                and isinstance(r_pc, int)
                and 0 <= r_pc <= 11
                and isinstance(qual, str)
                and qual in valid_quals
            ):
                refined[idx]["rootPc"] = r_pc
                refined[idx]["quality"] = qual
                if isinstance(b_pc, int) and 0 <= b_pc <= 11 and b_pc != r_pc:
                    refined[idx]["bassPc"] = b_pc
                else:
                    refined[idx].pop("bassPc", None)
        return refined
    except Exception:
        return chords


def _merge_retriggered_notes(inst_notes: list[dict]) -> list[dict]:
    """Merge shattered sustained notes while preserving real re-strikes, grace notes & arpeggios.

    Transkun's No-Pedal-Ext checkpoint leaves key-lift offsets separate from CC64
    pedal events, so every sustained tail gets chopped into micro-retriggers
    ("machine-gun" slivers). Three rules keep real expression while deleting them:

      * Fragmented re-trigger (MERGE): same pitch, gap < 0.065s, and the second
        onset isn't clearly louder than the first (next.vel <= prev.vel + 10)
        -> merge into one held note.
      * Real grace note (KEEP): different pitch, short duration (0.03–0.12s),
        immediately followed (< 0.04s) by a nearby target pitch (1–2 semitones
        away or a chord tone) that is equal or louder in velocity.
      * Real arpeggio (KEEP): different pitches ascending/descending in tight
        stagger (0.025–0.15s apart), sustained together via CC64.
    """
    by_pitch: dict[int, list[dict]] = {}
    for rn in inst_notes:
        by_pitch.setdefault(rn["pitch"], []).append(rn)

    merged: list[dict] = []
    for pitch_notes in by_pitch.values():
        pitch_notes.sort(key=lambda x: x["start"])

        # Step 1: Collapse rapid machine-gun stutter bursts (>= 3 hits with IOI <= 125ms)
        # into one clean sustained note (keeps median-ish velocity so faint wobbles stay soft).
        deburst: list[dict] = []
        i = 0
        n = len(pitch_notes)
        while i < n:
            j = i + 1
            while j < n:
                ioi = pitch_notes[j]["start"] - pitch_notes[j - 1]["start"]
                gap = pitch_notes[j]["start"] - pitch_notes[j - 1]["end"]
                if ioi <= 0.125 and gap <= 0.085:
                    j += 1
                else:
                    break
            run_len = j - i
            if run_len >= 3:
                run = pitch_notes[i:j]
                vels = sorted(int(r["velocity"]) for r in run)
                rep_vel = vels[min(len(vels) - 1, int(len(vels) * 0.65))]
                deburst.append(
                    {
                        "pitch": run[0]["pitch"],
                        "start": run[0]["start"],
                        "end": max(r["end"] for r in run),
                        "velocity": rep_vel,
                    }
                )
            else:
                deburst.extend(dict(r) for r in pitch_notes[i:j])
            i = j

        # Step 2: Pairwise merge of decaying same-pitch slivers (the core rule).
        # Real re-articulations (clean release gap, or clearly louder re-attack) and
        # different-pitch grace/arpeggio notes are always kept as fresh notes.
        cur = dict(deburst[0])
        for nxt in deburst[1:]:
            gap = nxt["start"] - cur["end"]
            same_pitch_gap = 0.065
            vel_reattack_margin = 10
            is_decay_sliver = (
                gap <= same_pitch_gap
                and nxt["velocity"] <= cur["velocity"] + vel_reattack_margin
                and (cur["end"] - cur["start"] < 0.25 or gap <= 0.03)
            )
            is_faint_echo = gap <= 0.03 and nxt["velocity"] < cur["velocity"] - 5
            if is_decay_sliver or is_faint_echo:
                cur["end"] = max(cur["end"], nxt["end"])
                cur["velocity"] = max(cur["velocity"], nxt["velocity"])
            else:
                merged.append(cur)
                cur = dict(nxt)
        merged.append(cur)

    merged.sort(key=lambda x: (x["start"], x["pitch"]))
    return merged


def _filter_synth_bleed_notes(inst_notes: list[dict], min_vel: int = 18) -> list[dict]:
    """Kill low-confidence bleed & C7 shimmer while protecting real expression.

    Rules (from the IvoryPrep accuracy plan):
      * Drop isolated notes below velocity ~18–22, unless they are part of an
        active melodic/grace-note cluster (a different-pitch neighbor within 0.15s).
      * Drop notes above C6 (MIDI 84) / below E1 (MIDI 28) that are shorter than
        0.06s and isolated (no neighboring notes within 0.15s) — one ghost overtone
        at C7 must never force the whole bar into 8va or phantom grace notes.
      * Explicitly tagged grace notes are always kept.
    """
    if not inst_notes:
        return inst_notes

    ext = sorted(inst_notes, key=lambda x: x["start"])
    n = len(ext)
    kept: list[dict] = []
    for i, rn in enumerate(ext):
        p = rn["pitch"]
        dur = rn["end"] - rn["start"]
        vel = rn["velocity"]

        # Explicit grace notes survive every filter.
        if rn.get("isGrace"):
            kept.append(rn)
            continue

        # Active melodic / grace-note cluster protection: a soft note with close
        # different-pitch neighbors is a real inner voice or ornament, not bleed.
        has_neighbor = any(
            j != i
            and abs(ext[j]["start"] - rn["start"]) <= 0.15
            and ext[j]["pitch"] != p
            for j in range(max(0, i - 6), min(n, i + 7))
        )

        # Drop low-confidence bleed (quiet isolated notes).
        if vel < min_vel and not has_neighbor:
            continue

        # Drop isolated ultra-short extreme-octave shimmer / ghost dust.
        if (p >= 84 or p <= 28) and dur < 0.06 and not has_neighbor:
            continue

        kept.append(rn)
    return kept


def _detect_song_type(y, sr: int) -> tuple[Literal["solo_piano", "full_band"], dict]:
    """Fast (~1-2s) HPSS + flatness + onset-crest router: solo_piano vs full_band.

    Also catches drumless orchestral/ambient piano+strings ballads (low percRatio
    but thick sustained pad energy that flattens hammer-onset crest factor).
    """
    import librosa
    import numpy as np

    if y is None or len(y) == 0 or sr <= 0:
        return "full_band", {"percRatio": 0.0, "flatness": 0.0, "onsetCrest": 0.0, "reason": "empty_audio"}

    # Analyze the loudest 20-second window (skips quiet intros/outros & keeps CPU cost tiny)
    win_len = min(len(y), int(20 * sr))
    if len(y) > win_len:
        hop = max(1, int(2 * sr))
        best_pos = 0
        best_rms = -1.0
        for pos in range(0, len(y) - win_len + 1, hop):
            seg = y[pos : pos + win_len]
            rms = float(np.sqrt(np.mean(seg * seg)))
            if rms > best_rms:
                best_rms = rms
                best_pos = pos
        clip = y[best_pos : best_pos + win_len]
    else:
        clip = y

    y_harm, y_perc = librosa.effects.hpss(clip)
    rms_harm = float(np.sqrt(np.mean(y_harm * y_harm)))
    rms_perc = float(np.sqrt(np.mean(y_perc * y_perc)))
    perc_ratio = rms_perc / (rms_harm + rms_perc + 1e-8)
    flatness = float(np.median(librosa.feature.spectral_flatness(y=clip)))

    onset_env = librosa.onset.onset_strength(y=clip, sr=sr)
    if onset_env.size > 0:
        onset_med = float(np.median(onset_env)) + 1e-6
        onset_p95 = float(np.percentile(onset_env, 95))
        onset_crest = onset_p95 / onset_med
    else:
        onset_crest = 10.0

    # Solo piano has sharp hammer spikes (high crest) and low noise floor.
    # Full-band / drumless strings+pad tracks have either drums, noise, or flat pad envelopes.
    has_drums_or_noise = perc_ratio >= 0.28 or flatness >= 0.012
    has_dense_pad = onset_crest < 2.65 and flatness >= 0.004
    is_full_band = has_drums_or_noise or has_dense_pad
    chosen: Literal["solo_piano", "full_band"] = "full_band" if is_full_band else "solo_piano"
    return chosen, {
        "percRatio": round(perc_ratio, 4),
        "flatness": round(flatness, 5),
        "onsetCrest": round(onset_crest, 3),
        "chosen": chosen,
    }


def _filter_cqt_ghost_notes(inst_notes: list[dict], reference_wav: Path) -> list[dict]:
    """Cross-check weak/short candidate ghosts against transcribed WAV CQT.

    Checks ``reference_wav`` (the actual harmonic mix fed to Transkun, NOT just
    ``piano.wav``) because htdemucs_6s frequently routes soft piano chords and
    upper-register notes into ``other.wav`` or ``guitar.wav``.
    """
    if not inst_notes or not reference_wav.exists():
        return inst_notes
    try:
        import librosa
        import numpy as np

        sr = 22050
        hop_length = 512
        y_ref, _ = librosa.load(str(reference_wav), sr=sr, mono=True)
        if len(y_ref) < sr // 4:
            return inst_notes
        cqt = np.abs(
            librosa.cqt(
                y_ref,
                sr=sr,
                hop_length=hop_length,
                fmin=float(librosa.midi_to_hz(21)),  # A0
                n_bins=88,
                bins_per_octave=12,
            )
        )
        global_med = float(np.median(cqt)) + 1e-8
        n_frames = cqt.shape[1]
        fps = sr / float(hop_length)

        kept: list[dict] = []
        for rn in inst_notes:
            p = rn["pitch"]
            dur = rn["end"] - rn["start"]
            vel = rn["velocity"]
            # Only verify weak short blips; never discard real loud or sustained notes
            is_candidate = vel < 24 and dur < 0.085
            if not is_candidate or not (21 <= p <= 108):
                kept.append(rn)
                continue
            f0 = max(0, min(n_frames - 1, int((rn["start"] - 0.02) * fps)))
            f1 = max(f0 + 1, min(n_frames, int((rn["start"] + 0.12) * fps) + 1))
            bin_idx = p - 21
            peak_e = float(np.max(cqt[bin_idx, f0:f1]))
            local_med = float(np.median(cqt[:, f0:f1])) + 1e-8
            if peak_e < max(global_med * 0.28, local_med * 0.24):
                continue
            kept.append(rn)
        return kept
    except Exception:
        return inst_notes


def _normalize_for_transkun(src: Path, dst: Path, gentle_level: bool = False) -> Path:
    """Normalize audio to MAESTRO levels (44.1kHz stereo PCM WAV) for Transkun V2 Aug.

    Quiet recordings, soft intros, and Demucs-isolated stems frequently sit at
    -28 to -34 dBFS RMS — far below Transkun's MAESTRO training distribution —
    causing soft inner voices, left-hand bass, and entire quiet verses to vanish.

    Uses linear active-RMS gain to -20 dBFS (peak ceiling -1.0 dBFS, max +18 dB).
    When ``gentle_level=True``, adds an ultra-slow 12-second fader rider so quiet
    verses aren't pinned down by a loud chorus while keeping sharp piano hammer
    transients and reverb tails completely un-pumped.
    """
    import numpy as np
    import soundfile as sf

    tmp_wav = dst.with_suffix(".raw44k.wav")
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-ar",
        "44100",
        "-ac",
        "2",
        "-c:a",
        "pcm_f32le",
        str(tmp_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(
            f"ffmpeg resampling failed (exit {res.returncode})"
            + (f": {err[-300:]}" if err else ".")
        )

    try:
        audio, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
        if audio.size > 0:
            mono = np.mean(audio, axis=1)
            target_rms = 10.0 ** (-20.0 / 20.0)   # -20 dBFS (MAESTRO sweet spot)
            peak_ceiling = 10.0 ** (-1.0 / 20.0)  # -1.0 dBFS safe ceiling
            max_gain = 10.0 ** (18.0 / 20.0)      # Never amplify dead silence > +18 dB

            if gentle_level and len(mono) > sr * 8:
                # Slow 2s-block RMS curve smoothed across ~12s (zero reverb-tail pumping)
                block = max(1, int(sr * 2.0))
                n_blocks = int(math.ceil(len(mono) / block))
                pad_len = n_blocks * block - len(mono)
                padded = np.pad(mono, (0, pad_len))
                block_rms = np.sqrt(np.mean(padded.reshape(n_blocks, block) ** 2, axis=1))
                active_mask = block_rms > 1e-3
                if np.any(active_mask):
                    # Smooth active block RMS over 5 blocks (~10s)
                    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
                    ref_rms = np.where(active_mask, block_rms, float(np.median(block_rms[active_mask])))
                    smooth_rms = np.convolve(np.pad(ref_rms, 2, mode="edge"), kernel, mode="valid")
                    desired_gain = np.clip(target_rms / np.maximum(smooth_rms, 1e-4), 0.35, min(max_gain, 10.0 ** (10.0 / 20.0)))
                    # Limit local boost against true stereo neighbor peaks so transitions never clip
                    stereo_peak = np.max(np.abs(audio), axis=1)
                    padded_peak = np.pad(stereo_peak, (0, pad_len))
                    block_peak = np.max(padded_peak.reshape(n_blocks, block), axis=1)
                    peak_pad = np.pad(block_peak, 1, mode="edge")
                    neighbor_peak = np.maximum(np.maximum(peak_pad[:-2], block_peak), peak_pad[2:])
                    safe_peak_gain = np.where(
                        neighbor_peak > 1e-4,
                        peak_ceiling / np.maximum(neighbor_peak, 1e-4),
                        desired_gain,
                    )
                    # Blend conservatively: keep global dynamics natural while lifting quiet sections
                    block_gains = np.minimum(desired_gain, safe_peak_gain)
                    centers = np.minimum(len(mono) - 1, (np.arange(n_blocks) * block) + block // 2)
                    gain_env = np.interp(np.arange(len(mono)), centers, block_gains).astype(np.float32)
                    audio = audio * gain_env[:, None]
            else:
                active = mono[np.abs(mono) > 1e-4]
                rms = float(np.sqrt(np.mean(active ** 2))) if active.size > 0 else float(np.sqrt(np.mean(mono ** 2)))
                if rms > 1e-6:
                    gain = min(max_gain, max(0.15, target_rms / rms))
                    audio = audio * gain

            peak = float(np.max(np.abs(audio)))
            if peak > peak_ceiling and peak > 1e-6:
                audio = audio * (peak_ceiling / peak)

        sf.write(str(dst), audio, sr, subtype="PCM_16")
    finally:
        tmp_wav.unlink(missing_ok=True)
    return dst


def _wav_rms(path: Path) -> float:
    import numpy as np
    import soundfile as sf

    if not path.exists():
        return 0.0
    try:
        data, _ = sf.read(str(path), dtype="float32", always_2d=False)
        if data.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(data * data)))
    except Exception:
        return 0.0


def _build_harmonic_mix(stem_dir: Path, out_wav: Path) -> Path | None:
    """Feed Transkun the clean piano stem as the primary (usually sole) source.

    htdemucs_6s's ``piano.wav`` already isolates the keys; blending ``other.wav``
    (0.75x) + ``bass.wav`` (0.35x) feeds vocals, choir, pads, and cymbals straight
    into Transkun — which is trained strictly on solo acoustic piano (Maestro V3) —
    producing machine-gun slivers, C7 shimmer, and hallucinated chords. A tiny
    ``other`` rescue (0.12x) is kept only for the rare case where the splitter
    muted the keys entirely (piano RMS < 0.008); ``bass`` is never blended.
    """
    piano_p = stem_dir / "piano.wav"
    other_p = stem_dir / "other.wav"
    guitar_p = stem_dir / "guitar.wav"

    piano_rms = _wav_rms(piano_p)
    piano_nearly_silent = piano_rms < 0.008

    # Healthy piano stem: transcribe it alone (cleanest possible input).
    if piano_p.exists() and not piano_nearly_silent:
        return piano_p

    weighted_stems: list[tuple[Path, float]] = []
    if piano_p.exists():
        weighted_stems.append((piano_p, 1.0))
    if other_p.exists() and piano_nearly_silent:
        weighted_stems.append((other_p, 0.12))
    if guitar_p.exists() and piano_nearly_silent:
        weighted_stems.append((guitar_p, 0.10))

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
        "alimiter=limit=0.98:level=disabled[out]"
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


def _build_beat_mapper(
    y, sr: int, audio_dur: float | None = None
) -> tuple[int, Callable[[float], float], list[float]]:
    """Track real beat timestamps so chords/barlines follow rubato & tempo drift.

    Returns (median_bpm, sec_to_beat_fn, beat_times_sec).
    Always anchors beat 0 at t=0.0 with strictly increasing timestamps so intro
    notes are never clamped/piled onto beat 0 and the frontend can map
    beat <-> seconds with 0ms drift against ``original.mp3``.
    """
    import librosa
    import numpy as np

    dur = float(audio_dur if audio_dur is not None else (len(y) / float(sr) if sr else 0.0))

    def _linear_fallback(bpm_val: int) -> tuple[int, Callable[[float], float], list[float]]:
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


def _make_beat_grid(
    beat_times_sec: list[float], audio_dur: float
) -> tuple[int, Callable[[float], float], list[float]]:
    """Build a (bpm, sec_to_beat_fn, beat_times) triple from explicit beat timestamps.

    Shared by the librosa path and the PM2S neural path so both produce the same
    strictly-monotonic, zero-drift beat grid for the frontend.
    """
    import numpy as np

    bt = np.asarray([float(t) for t in beat_times_sec if float(t) >= 0.0], dtype=float)
    bt = np.sort(bt)
    if bt.size < 2:
        dt = 60.0 / 100.0
        n = max(2, int(math.ceil(max(audio_dur, dt) / dt)) + 1)
        return 100, (lambda t: max(0.0, t / dt)), [round(i * dt, 4) for i in range(n)]

    diffs = np.diff(bt)
    diffs = diffs[(diffs > 0.05) & (diffs < 3.0)]
    if diffs.size >= 2:
        med_dt = float(np.median(diffs))
        bpm = max(40, min(220, round(60.0 / med_dt)))
    else:
        med_dt = float(bt[-1] - bt[0]) / max(1, bt.size - 1)
        bpm = max(40, min(220, round(60.0 / med_dt)))

    filled: list[float] = [0.0] if bt[0] > 0.04 else [float(bt[0])]
    for t in bt:
        t = float(t)
        if t - filled[-1] < max(0.05, med_dt * 0.4):
            continue
        filled.append(t)
    target_end = max(audio_dur, filled[-1] + med_dt)
    while filled[-1] < target_end - 0.02:
        filled.append(filled[-1] + med_dt)

    bt_arr = np.asarray(filled, dtype=float)
    beat_idx = np.arange(bt_arr.size, dtype=float)
    tail_dt = float(bt_arr[-1] - bt_arr[-2])

    def sec_to_beat(t: float) -> float:
        if t <= 0.0:
            return 0.0
        if t >= float(bt_arr[-1]):
            return float(beat_idx[-1]) + (t - float(bt_arr[-1])) / tail_dt
        return float(np.interp(t, bt_arr, beat_idx))

    return bpm, sec_to_beat, [round(float(x), 4) for x in bt_arr]


_PM2S_KEY_NAMES = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5,
    "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11,
}


def _analyze_with_pm2s(mid_path: Path) -> dict | None:
    """Neural beat/downbeat/key/time-signature analysis via PM2S (ISMIR 2022).

    PM2S (github.com/cheriell/PM2S) explicitly handles the 2x/0.5x tempo octave
    errors and 6/8-vs-4/4 triplet-meter edge cases that trip heuristic tempo
    guessers. Returns a dict with ``bpm``, ``timeSignature``, ``keyPc``,
    ``keyMinor`` and ``beatTimes`` (seconds), or None when PM2S or its Zenodo
    weights are unavailable — the pipeline then falls back to librosa.
    """
    if not PM2S_ENABLED:
        return None
    try:
        from pm2s import CRNNJointPM2S
        from pm2s.io.midi_read import read_note_sequence

        proc = CRNNJointPM2S(ticks_per_beat=480)
        note_seq = read_note_sequence(str(mid_path), 0, None)
        beats, downbeats, _hand, key_changes, time_sig = proc.get_score_features(note_seq)

        import numpy as np

        beats_arr = np.asarray([float(b) for b in beats if float(b) >= 0.0], dtype=float)
        beats_arr = np.sort(beats_arr)
        if beats_arr.size < 4:
            return None

        # Time signature "4/4" / "6/8" / "3/4" / "2/4"
        try:
            num, den = (int(x) for x in str(time_sig).split("/")[:2])
            time_signature = [num, den]
        except Exception:
            time_signature = [4, 4]

        # Key: first key-signature change (e.g. (0.52, 'Db'))
        key_pc, key_minor = 0, False
        if key_changes:
            first = key_changes[0]
            name = first[1] if isinstance(first, (tuple, list)) else str(first)
            name = str(name).strip()
            if name.endswith("m"):
                key_minor = True
                name = name[:-1]
            key_pc = _PM2S_KEY_NAMES.get(name, 0)

        bpm, _sec_to_beat, beat_times = _make_beat_grid(
            [round(float(x), 4) for x in beats_arr], float(beats_arr[-1]) + 1.0
        )
        return {
            "bpm": bpm,
            "timeSignature": time_signature,
            "keyPc": int(key_pc),
            "keyMinor": bool(key_minor),
            "beatTimes": beat_times,
        }
    except Exception:
        return None


def _dereverb_wav(src: Path, dst: Path, model: str | None = None) -> Path | None:
    """Optional de-reverb pass (python-audio-separator / UVR5 dereverb model).

    Reverb-drenched songs (live gospel, hall-recorded ballads) make Transkun hear
    decaying chords as new note attacks or C7 shimmer. Removing room/hall tails
    stops that. Returns None (no-op) when the separator package or model is
    unavailable so the pipeline always falls back to the unprocessed stem.
    """
    if not DEREVERB_ENABLED:
        return None
    model = model or DEREVERB_MODEL
    try:
        from audio_separator.separator import Separator
    except Exception:
        return None
    try:
        sep = Separator(output_dir=str(dst.parent), output_format="wav")
        out_files = sep.separate(str(src), model_name=model)
        if not out_files:
            return None
        wavs = [Path(f) for f in out_files if str(f).lower().endswith(".wav")]
        if not wavs:
            return None
        if wavs[0] != dst:
            wavs[0].replace(dst)
        return dst
    except Exception:
        return None


def _separate_full_band(
    audio_path: Path,
    work_dir: Path,
    device_flag: str = "cpu",
    separator: str = "htdemucs_6s",
) -> tuple[Path, Path | None, Path | None]:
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

    stem_dir: Path | None = None
    if separator == "bs_roformer_sw":
        # BS-RoFormer-SW 6-stem (~7.83 dB SDR piano) via the bs-roformer-infer CLI.
        # Too slow for Modal CPU by default — select it explicitly on GPU deployments.
        try:
            in_dir = sep_root / "roformer_in"
            out_dir = sep_root / "roformer_sw"
            in_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(norm_wav, in_dir / norm_wav.name)
            subprocess.run(
                [
                    "bs-roformer-infer",
                    "--input_folder",
                    str(in_dir),
                    "--output_folder",
                    str(out_dir),
                ],
                check=True,
            )
            stem_dir = out_dir
        except Exception:
            stem_dir = None

    if stem_dir is None:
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
    if not piano_wav.exists():
        candidates = sorted(stem_dir.rglob("*piano*.wav"))
        piano_wav = candidates[0] if candidates else piano_wav

    # De-reverb the extracted piano stem (hall/live tails cause phantom attacks).
    if piano_wav.exists():
        dereverb_wav = _dereverb_wav(piano_wav, work_dir / "piano_dereverb.wav")
        if dereverb_wav is not None:
            piano_wav = dereverb_wav

    piano_mp3 = _to_mp3(piano_wav, work_dir / "isolated_piano.mp3", "128k") if piano_wav.exists() else None
    piano_wav_opt = piano_wav if piano_wav.exists() else None

    harmonic_wav = _build_harmonic_mix(stem_dir, work_dir / "harmonic_mix.wav")
    if harmonic_wav is not None:
        return harmonic_wav, piano_mp3, piano_wav_opt
    if piano_wav_opt is not None:
        return piano_wav_opt, piano_mp3, piano_wav_opt
    return norm_wav, None, None


def _detect_time_signature_from_notes(notes: list[dict]) -> list[int]:
    """Detect compound triple feel (12/8) vs simple duple (4/4) from beat-fractional onsets.

    Compares how closely note onsets align to triplet subdivisions (1/3, 2/3)
    versus duple subdivisions (1/4, 1/2, 3/4) within each tracked beat.
    Conservative threshold so straight 4/4 pop/worship stays 4/4.
    """
    if len(notes) < 20:
        return [4, 4]
    triple_hits = 0.0
    duple_hits = 0.0
    for n in notes:
        if n.get("isGrace"):
            continue
        frac = float(n["startBeat"]) % 1.0
        # Ignore strong downbeats/on-beats since both meters share 0.0 / 1.0
        if frac < 0.14 or frac > 0.86:
            continue
        w = max(0.2, float(n.get("velocity", 64)) / 100.0)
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


def _run_transcription_pipeline(
    audio_path: Path,
    title: str,
    work_dir: Path,
    song_type: Literal["auto", "solo_piano", "full_band", "full_mix"] = "auto",
    separator: Literal["auto", "htdemucs_6s", "bs_roformer_sw"] = "auto",
) -> dict:
    import librosa
    import pretty_midi
    import torch

    slug = _slugify(title)
    device_flag = "cuda" if torch.cuda.is_available() else "cpu"

    # Load mono audio once for auto-routing, beat-grid tracking, and duration metadata
    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    audio_dur = float(len(y)) / float(sr) if sr else 0.0

    route_info: dict | None = None
    if song_type == "auto":
        resolved_type, route_info = _detect_song_type(y, sr)
    else:
        resolved_type = song_type

    # Always export compressed original.mp3 so IvoryPrep's "Song + Piano" mode works
    orig_mp3 = _to_mp3(audio_path, work_dir / "original.mp3", "128k")

    piano_mp3: Path | None = None
    piano_wav: Path | None = None
    if resolved_type == "full_band":
        # "auto" prefers BS-RoFormer-SW when its CLI is installed (cleaner piano,
        # ~7.83 dB SDR), falling back to htdemucs_6s. Modal CPU defaults to
        # htdemucs_6s + de-reverb; run BS-RoFormer-SW on Colab/GPU deployments.
        resolved_sep = "bs_roformer_sw" if separator == "auto" else separator
        if resolved_sep == "bs_roformer_sw":
            import shutil as _shutil
            if _shutil.which("bs-roformer-infer") is None:
                resolved_sep = "htdemucs_6s"
        raw_tx_wav, piano_mp3, piano_wav = _separate_full_band(
            audio_path, work_dir, device_flag, separator=resolved_sep
        )
    else:
        raw_tx_wav = audio_path

    # Normalize to MAESTRO levels (-20 dBFS RMS, -1 dBFS peak) with gentle 10s fader rider
    # so quiet verses, soft inner voicings, and Demucs stems never fall below onset threshold.
    tx_wav = _normalize_for_transkun(raw_tx_wav, work_dir / "tx_input_44k.wav", gentle_level=True)

    mid_path = work_dir / f"{slug}.mid"
    v2_aug = _find_transkun_v2_aug()
    tx_cmd = ["transkun", str(tx_wav), str(mid_path), "--device", device_flag]
    engine_label = "Transkun V2"
    already_pedal_extended = False
    if v2_aug is not None:
        weight_path, conf_path = v2_aug
        tx_cmd.extend(["--weight", str(weight_path), "--conf", str(conf_path)])
        engine_label = "Transkun V2 Aug"
        # Transkun V2 Aug outputs pedal-extended note offsets already — do NOT re-extend with CC64
        already_pedal_extended = True
    subprocess.run(tx_cmd, check=True)

    # Neural tempo/meter/key analysis (PM2S) with librosa fallback. PM2S catches
    # the 2x/0.5x tempo octave errors and 6/8-vs-4/4 triplet-meter mistakes that
    # heuristic tempo guessers make; when unavailable we keep the librosa grid.
    pm2s_time_sig: list[int] | None = None
    pm2s_key: tuple[int, bool] | None = None
    pm2s_analysis = _analyze_with_pm2s(mid_path)
    if pm2s_analysis is not None:
        bpm, sec_to_beat, beat_times = _make_beat_grid(
            pm2s_analysis["beatTimes"], audio_dur
        )
        pm2s_time_sig = pm2s_analysis["timeSignature"]
        pm2s_key = (pm2s_analysis["keyPc"], pm2s_analysis["keyMinor"])
    else:
        bpm, sec_to_beat, beat_times = _build_beat_mapper(y, sr, audio_dur)

    pm = pretty_midi.PrettyMIDI(str(mid_path))
    raw_notes_sec: list[dict] = []
    pedal_intervals: list[tuple[float, float]] = []

    # Drop faint ghost/reverb dust while keeping real inner voicings & 35–55ms grace notes.
    min_vel = 14 if resolved_type == "solo_piano" else 20
    min_dur = 0.035 if resolved_type == "solo_piano" else 0.048

    for inst in pm.instruments:
        if inst.is_drum:
            continue
        inst_pedals = _extract_pedal_intervals(ins.control_changes, audio_dur)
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
                    "end": max(float(n.start) + min_dur, float(n.end)),
                    "velocity": vel,
                }
            )
        # Cleanup order (matches the Transkun CC64 + artifact-filter plan):
        # 1) merge machine-gun re-trigger slivers, 2) tag real grace notes,
        # 3) extend tails with CC64 sustain, 4) kill bleed/shimmer (grace-protected),
        # 5) cross-check weak ghosts against the transcribed stem CQT.
        inst_notes = _merge_retriggered_notes(inst_notes)
        _tag_grace_notes(inst_notes)
        _apply_sustain_pedal(
            inst_notes, inst_pedals, already_pedal_extended=already_pedal_extended
        )
        bleed_min_vel = 18 if resolved_type == "solo_piano" else 22
        inst_notes = _filter_synth_bleed_notes(inst_notes, min_vel=bleed_min_vel)
        if resolved_type == "full_band" and piano_wav is not None:
            inst_notes = _filter_cqt_ghost_notes(inst_notes, tx_wav)
        raw_notes_sec.extend(inst_notes)

    raw_notes: list[dict] = []
    for rn in raw_notes_sec:
        s_sec = max(0.0, float(rn["start"]))
        e_sec = max(s_sec + 0.03, float(rn["end"]))
        sus_end_sec = max(e_sec, float(rn.get("sustain_end", e_sec)))
        s_beat = sec_to_beat(s_sec)
        e_beat = sec_to_beat(e_sec)
        sus_end_beat = sec_to_beat(sus_end_sec)
        d_beat = max(0.04, e_beat - s_beat)
        sus_beat = max(d_beat, sus_end_beat - s_beat)
        raw_notes.append(
            {
                "pitch": rn["pitch"],
                "startBeat": s_beat,
                "durationBeats": d_beat,
                "sustainBeats": sus_beat,
                "startSec": s_sec,
                "durationSec": e_sec - s_sec,
                "sustainSec": sus_end_sec - s_sec,
                "velocity": rn["velocity"],
                "isGrace": bool(rn.get("isGrace")),
            }
        )

    notes = _split_hands_dynamic(raw_notes)
    max_beat = max(
        (n["startBeat"] + max(n["durationBeats"], n.get("sustainBeats", 0.0)) for n in notes),
        default=16.0,
    )
    # Prefer PM2S's neural meter/key; fall back to heuristic detection.
    time_sig = _detect_time_signature_from_notes(notes)
    if pm2s_time_sig is not None:
        time_sig = pm2s_time_sig

    # Round the song length to the detected meter's beat grouping.
    beats_per_bar = (
        time_sig[0] // 3
        if (time_sig[1] == 8 and time_sig[0] >= 6 and time_sig[0] % 3 == 0)
        else max(1, time_sig[0])
    )
    total_beats = int(
        math.ceil(max(max_beat, sec_to_beat(audio_dur)) / beats_per_bar) * beats_per_bar
    )
    key_pc, key_minor = _detect_key(notes, total_beats)
    if pm2s_key is not None:
        key_pc, key_minor = pm2s_key
    chords = _infer_bar_chords(notes, total_beats, beats_per_bar, key_pc=key_pc, key_minor=key_minor)
    chords = _polish_chords_with_gemini(chords, notes, key_pc, key_minor, total_beats)

    pedal_intervals.sort(key=lambda iv: iv[0])
    pedal_events = [
        {
            "startBeat": round(sec_to_beat(p_start), 4),
            "endBeat": round(sec_to_beat(p_end), 4),
        }
        for p_start, p_end in pedal_intervals
    ]

    song_data = {
        "id": f"modal-{slug}",
        "title": title,
        "artist": f"{engine_label} ({resolved_type})",
        "bpm": bpm,
        "timeSignature": time_sig,
        "keyPc": int(key_pc),
        "keyMinor": bool(key_minor),
        "totalBeats": total_beats,
        "beatTimes": beat_times,
        "notes": notes,
        "chords": chords,
        "pedalEvents": pedal_events,
        "pedalExtended": already_pedal_extended,
        "source": "gig-pack",
    }

    result: dict = {
        "song": song_data,
        "detectedMode": resolved_type,
        "engine": engine_label,
        "bandAudioBase64": base64.b64encode(orig_mp3.read_bytes()).decode("ascii"),
    }
    if route_info is not None:
        result["routeInfo"] = route_info
    if piano_mp3 and piano_mp3.exists():
        result["pianoAudioBase64"] = base64.b64encode(piano_mp3.read_bytes()).decode("ascii")
    return result


def _download_youtube_audio(url: str, work_dir: Path) -> tuple[Path, str]:
    """Download audio from YouTube into a fixed filename using yt-dlp.

    Raises RuntimeError with a clear user-facing message on bot checks or
    unavailable/private videos.
    """
    title = "YouTube Song"
    meta = subprocess.run(
        ["yt-dlp", "--no-playlist", "--no-warnings", "--print", "title", url],
        capture_output=True,
        text=True,
        timeout=45,
    )
    if meta.returncode == 0:
        first_line = (meta.stdout or "").strip().splitlines()
        if first_line and first_line[0].strip():
            title = first_line[0].strip()[:80]
    else:
        meta_err = (meta.stderr or meta.stdout or "").lower()
        if "sign in to confirm" in meta_err or "not a bot" in meta_err:
            raise RuntimeError(
                "YouTube blocked direct download from the cloud server (bot verification). "
                "Download the MP3/M4A on your device and upload it directly in IvoryPrep instead."
            )

    out_tpl = str(work_dir / "yt_audio.%(ext)s")
    dl = subprocess.run(
        [
            "yt-dlp",
            "--no-playlist",
            "--no-warnings",
            "-f",
            "bestaudio/best",
            "-x",
            "--audio-format",
            "wav",
            "--audio-quality",
            "0",
            "-o",
            out_tpl,
            url,
        ],
        capture_output=True,
        text=True,
        timeout=240,
    )
    if dl.returncode != 0:
        err_raw = (dl.stderr or dl.stdout or "").strip()
        err_low = err_raw.lower()
        if "sign in to confirm" in err_low or "not a bot" in err_low:
            raise RuntimeError(
                "YouTube blocked direct download from the cloud server (bot verification). "
                "Download the MP3/M4A on your device and upload it directly in IvoryPrep instead."
            )
        if "private video" in err_low or "video unavailable" in err_low:
            raise RuntimeError("This YouTube video is private or unavailable.")
        if "age" in err_low and "confirm" in err_low:
            raise RuntimeError("This YouTube video is age-restricted and cannot be fetched by the cloud server.")
        tail = err_raw.splitlines()[-1][:180] if err_raw else f"exit {dl.returncode}"
        raise RuntimeError(f"YouTube download failed: {tail}")

    audio_file = work_dir / "yt_audio.wav"
    if not audio_file.exists():
        matches = sorted(work_dir.glob("yt_audio.*"))
        if not matches:
            raise RuntimeError("Could not extract audio from that YouTube URL.")
        audio_file = matches[0]
    return audio_file, title


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("ivoryprep-gemini")],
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
    song_type: Literal["auto", "solo_piano", "full_band", "full_mix"] = "auto",
    separator: Literal["auto", "htdemucs_6s", "bs_roformer_sw"] = "auto",
) -> dict:
    work_dir = Path(tempfile.mkdtemp(prefix="ivoryprep_job_"))
    try:
        suffix = Path(filename or "upload.mp3").suffix or ".mp3"
        raw_path = work_dir / f"input{suffix}"
        raw_path.write_bytes(audio_bytes)
        title = Path(filename or "Uploaded Song").stem
        return _run_transcription_pipeline(
            raw_path, title, work_dir, song_type, separator=separator
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("ivoryprep-gemini")],
    cpu=4.0,
    memory=8192,
    timeout=900,
    scaledown_window=60,
)
def transcribe_youtube_worker(
    url: str,
    song_type: Literal["auto", "solo_piano", "full_band", "full_mix"] = "auto",
    separator: Literal["auto", "htdemucs_6s", "bs_roformer_sw"] = "auto",
) -> dict:
    work_dir = Path(tempfile.mkdtemp(prefix="ivoryprep_yt_"))
    try:
        audio_file, title = _download_youtube_audio(url, work_dir)
        return _run_transcription_pipeline(
            audio_file, title, work_dir, song_type, separator=separator
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("ivoryprep-gemini")],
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

    web_app = FastAPI(title="IvoryPrep Transkun V2 Aug API")
    web_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    class TranscribeRequest(BaseModel):
        url: str
        song_type: Literal["auto", "solo_piano", "full_band", "full_mix"] = "auto"
        separator: Literal["auto", "htdemucs_6s", "bs_roformer_sw"] = "auto"

    class EditNotesRequest(BaseModel):
        instruction: str
        notes: list[dict] = []
        selectedIds: list[str] = []
        bpm: float = 120.0
        timeSignature: list[int] = [4, 4]

    @web_app.post("/edit-notes")
    def edit_notes(req: EditNotesRequest):
        """Optional server-side score edits (symbolic only, no audio).

        Not used by the shipped player: Tony runs fully on-device in the PWA.
        Kept for anyone who wants an LLM-backed planner on their own deployment.

        Returns a validated edit plan the client applies to its own note list, so
        every assistant change is undoable in the player. 503 when no Gemini key
        is configured — the client then falls back to its local parser.
        """
        if not req.instruction.strip():
            raise HTTPException(status_code=400, detail="Instruction is empty.")
        if not os.getenv("GEMINI_API_KEY", "").strip():
            raise HTTPException(
                status_code=503,
                detail="Gemini is not configured on this server (set GEMINI_API_KEY in the ivoryprep-gemini Modal secret).",
            )
        plan = _gemini_edit_plan(
            req.instruction, req.notes, req.bpm, req.timeSignature, req.selectedIds
        )
        if plan is None:
            raise HTTPException(
                status_code=422,
                detail="Could not turn that instruction into a score edit. Try: 'transpose selection up 2', 'delete bar 8', 'left hand', 'quantize to 1/16'.",
            )
        return {"plan": plan, "engine": "gemini"}

    @web_app.get("/health")
    def health():
        v2_aug_ready = _find_transkun_v2_aug() is not None
        return {
            "ok": True,
            "engine": "transkun-v2-aug" if v2_aug_ready else "transkun-v2",
            "v2AugLoaded": v2_aug_ready,
            "version": 15,
            "asyncJobs": True,
            "asyncYouTube": True,
            "exactBeatMap": True,
            "ergonomicHandSplit": True,
            "beatGrid": True,
            "viterbiChords": True,
            "maestroNorm": True,
            "adaptiveStemMix": True,
            "fixedGhostFilter": True,
            "stutterCollapse": True,
            "arpeggioSafeMerge": True,
            "cleanChords": True,
            "compoundMeter": True,
            "cc64PedalMerge": True,
            "smartBleedFilter": True,
            "dereverb": DEREVERB_ENABLED,
            "dereverbModel": DEREVERB_MODEL,
            "pm2s": PM2S_ENABLED,
            "bsRoformer": True,
            "geminiPolish": bool(os.getenv("GEMINI_API_KEY", "").strip()),
            "annieEdits": bool(os.getenv("GEMINI_API_KEY", "").strip()),
            "tonyEdits": bool(os.getenv("GEMINI_API_KEY", "").strip()),
            "modes": ["auto", "full_band", "full_mix", "solo_piano"],
            "separators": ["auto", "htdemucs_6s", "bs_roformer_sw"],
        }

    @web_app.post("/transcribe-file-async")
    async def transcribe_file_async(
        file: UploadFile = File(...),
        song_type: Literal["auto", "solo_piano", "full_band", "full_mix"] = Form("auto"),
        separator: Literal["auto", "htdemucs_6s", "bs_roformer_sw"] = Form("auto"),
    ):
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
        call = transcribe_audio_worker.spawn(
            data, file.filename or "upload.mp3", song_type, separator
        )
        return {"jobId": call.object_id, "status": "queued"}

    @web_app.post("/transcribe-async")
    def transcribe_youtube_async(req: TranscribeRequest):
        url = req.url.strip()
        if not url:
            raise HTTPException(status_code=400, detail="Missing YouTube URL.")
        call = transcribe_youtube_worker.spawn(url, req.song_type, req.separator)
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
            audio_file, title = _download_youtube_audio(url, work_dir)
            return _run_transcription_pipeline(
                audio_file, title, work_dir, req.song_type, separator=req.separator
            )
        except RuntimeError as exc:
            msg = str(exc)
            status_code = 503 if "bot verification" in msg.lower() else 500
            raise HTTPException(status_code=status_code, detail=msg) from exc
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
        song_type: Literal["auto", "solo_piano", "full_band", "full_mix"] = Form("auto"),
        separator: Literal["auto", "htdemucs_6s", "bs_roformer_sw"] = Form("auto"),
    ):
        work_dir = Path(tempfile.mkdtemp(prefix="ivoryprep_file_"))
        try:
            suffix = Path(file.filename or "upload.mp3").suffix or ".mp3"
            raw_path = work_dir / f"input{suffix}"
            raw_path.write_bytes(await file.read())
            title = Path(file.filename or "Uploaded Song").stem
            return _run_transcription_pipeline(
                raw_path, title, work_dir, song_type, separator=separator
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    return web_app
