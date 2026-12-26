# IvoryPrep — Project Status & AI Handoff Guide

> **Purpose:** Single source of truth for resuming IvoryPrep in any future AI conversation. Always keep this updated and pushed to Git.

**Last updated:** 2026-12-26  
**Scope:** Personal solo piano practice app (no band sharing, no auth, 0 bob).  
**GitHub repo:** `https://github.com/towntreasuregroceries/ivoryprep`  
**Live app:** `https://towntreasuregroceries.github.io/ivoryprep/`  
**Live Modal backend:** `https://towntreasuregroceries--ivoryprep-transcriber-fastapi-app.us-east.modal.run` (app: `ivoryprep-transcriber`, dashboard: `https://modal.com/apps/towntreasuregroceries/main/deployed/ivoryprep-transcriber`)  
**1-tap Google Colab notebook:** `https://colab.research.google.com/github/towntreasuregroceries/ivoryprep/blob/main/IvoryPrep_0Bob_Pipeline.ipynb`

---

## Architecture (Honest, Accurate, 0 Bob)

### 0. Automatic Deployment (Zero Manual Steps Across Accounts)
- **Frontend:** `.github/workflows/deploy-pages.yml` auto-deploys `piano-practice-pwa/` to GitHub Pages on push to `main`.
- **Modal Backend:** `.github/workflows/deploy-modal.yml` auto-deploys `backend/modal_backend.py` on push to `main` (paths: `backend/**`).
  - Authenticated via GitHub Actions repository secrets **`MODAL_TOKEN_ID`** and **`MODAL_TOKEN_SECRET`** (profile `towntreasuregroceries`).
  - **Future AI sessions:** just edit `backend/modal_backend.py` and push to `main` — no local Modal login or manual `modal deploy` needed! (You can also trigger manually via GitHub Actions → **Deploy Modal Backend** → **Run workflow**.)
  - Verify live backend anytime: `GET /health` (expects `"version": 4`, `"modes": ["full_band", "full_mix", "solo_piano"]`).

### 1. Live Serverless Backend (`backend/modal_backend.py`)
- Runs **Transkun V2** (+ optional `htdemucs_6s` harmonic stem blend) on Modal 4 vCPU free tier with async job queue (`/transcribe-file-async` + `/jobs/{id}`).
- **3 transcription modes:**
  - `full_band`: blends `piano.wav` (1.25×) + `other.wav` (0.75×) + `bass.wav` (0.35×) so `htdemucs_6s` never mutes full-band keys/chords.
  - `full_mix`: skips Demucs completely and transcribes the full mix directly (zero dropped sections, fastest).
  - `solo_piano`: clean 44.1 kHz transient-safe leveling with minimal note filtering (`min_vel=1`, `min_dur=0.02s`) to preserve inner voicings & cluster chords.

### 2. Optional Colab GPU Notebook (`IvoryPrep_0Bob_Pipeline.ipynb`, 16 cells)
- Removed the fake/inaccurate browser FFT peak-picker heuristic (`audioTranscriber.ts`).
- Runs **real deep-learning neural models** on a **free Google Colab T4 GPU**:
  - **`transkun` (Transkun V2)** — ~95% onset F1 on solo piano.
  - **`bytedance` (`piano_transcription_inference`)** — strong accuracy + sustain pedal & dynamics.
- Clean phone-friendly Colab form (`# @param`):
  - `YOUTUBE_URL` (single video or playlist) or `UPLOAD_LOCAL_FILE` checkbox
  - `SONG_TYPE`: `solo_piano` (skips Demucs so attacks & pedal stay crisp) or `full_band` (runs `htdemucs_6s`)
  - `MODEL`: `transkun` or `bytedance`
  - `STEM_BITRATE`: `96k` / `128k` / `192k`
  - Optional `SAVE_TO_GOOGLE_DRIVE`
- Always outputs `<song>.json` (exact `SongData` schema), `<song>.mid`, and compressed `original.mp3` (plus `isolated_piano.mp3` & `band_minus_piano.mp3` when `full_band`).
- Optional **Step 7 Live API Tunnel** (FastAPI + `yt-dlp` + `cloudflared` `trycloudflare.com` URL) for 1-click YouTube transcription directly from IvoryPrep while Colab is running.

### 3. Practice Player PWA (`piano-practice-pwa/`)
- **`Piano Only` vs `Song + Piano`** toggle right in the top bar (Songscription.ai-style).
- **Real `.mp3`/`.wav` stem playback** (`src/music/stemAudioPlayer.ts`) powered by **`soundtouchjs`** (`PitchShifter`) — real-time pitch-shift transpose (`-6` to `+6` st) without changing tempo.
- Synced two-hand SVG grand staff (`SheetMusicView.tsx`), 60fps falling-note roll with drag/wheel scrub (`PianoRollCanvas.tsx`), interactive digital piano (`DigitalPiano.tsx`), 4-layer enharmonic transposition (`theory.ts`), MIDI parser (`midiParser.ts`), Web Audio synth (`audioEngine.ts`), and 3 demo arrangements (`repertoire.ts`).
- **Setlist & Import drawer:** `Full Band` / `Full Mix` / `Solo Piano` selector, direct audio upload to Modal, 1-tap **Open in Google Colab** button, `.json`/`.mid` import, direct `original.mp3` attach, and optional YouTube Link.
- Build verified: `npx tsc --noEmit && npm run build` passes cleanly (`dist/assets/index-D3oVLPjM.js` 93.05 kB gzipped).
