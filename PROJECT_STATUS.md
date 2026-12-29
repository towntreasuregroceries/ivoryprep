# IvoryPrep — Project Status & AI Handoff Guide

> **Purpose:** Single source of truth for resuming IvoryPrep in any future AI conversation. Always keep this updated and pushed to Git.

**Last updated:** 2026-12-29 (local PC backend added)  
**Scope:** Personal solo piano practice app (no band sharing, no auth, 0 bob).  
**GitHub repo:** `https://github.com/towntreasuregroceries/ivoryprep`  
**Live app:** `https://towntreasuregroceries.github.io/ivoryprep/`  
**Optional live Modal backend:** `https://towntreasuregroceries--ivoryprep-transcriber-fastapi-app.us-east.modal.run` (app: `ivoryprep-transcriber`, dashboard: `https://modal.com/apps/towntreasuregroceries/main/deployed/ivoryprep-transcriber`) — **not required**. The default app runs **zero cost**: transcription happens in the free Colab notebook and the player imports the ZIP. The Modal workspace currently fails deploys with `has exceeded its spend limit`, so the server path is parked until billing is raised.  
**1-tap Google Colab notebook:** `https://colab.research.google.com/github/towntreasuregroceries/ivoryprep/blob/main/IvoryPrep_0Bob_Pipeline.ipynb`

---

## Architecture (Honest, Accurate, 0 Bob)

### 0. Automatic Deployment (Zero Manual Steps Across Accounts)
- **Frontend:** `.github/workflows/deploy-pages.yml` auto-deploys `piano-practice-pwa/` to GitHub Pages on push to `main`.
- **Modal Backend:** `.github/workflows/deploy-modal.yml` auto-deploys `backend/modal_backend.py` on push to `main` (paths: `backend/**`).
  - Authenticated via GitHub Actions repository secrets **`MODAL_TOKEN_ID`** and **`MODAL_TOKEN_SECRET`** (profile `towntreasuregroceries`).
  - **Future AI sessions:** just edit `backend/modal_backend.py` and push to `main` — no local Modal login or manual `modal deploy` needed! (You can also trigger manually via GitHub Actions → **Deploy Modal Backend** → **Run workflow**.)
  - Verify live backend anytime: `GET /health` (expects `"version": 15`, `"modes": ["full_band", "full_mix", "solo_piano"]`, and the capability flags `cc64PedalMerge`, `smartBleedFilter`, `dereverb`, `pm2s`, `bsRoformer`, `separators`).

### 1. Live Serverless Backend (`backend/modal_backend.py`)
- Runs **Transkun V2** on Modal 4 vCPU free tier with async job queue (`/transcribe-file-async` + `/jobs/{id}`). Modal CPU is only meant for clean solo piano / short dry clips — BS-RoFormer-SW separation is too slow for CPU, so full-band work belongs in the Colab T4 notebook.
- **Separation chain (`full_band`):** `BS-RoFormer-SW` (7.83 dB SDR piano stem vs htdemucs_6s' 2.23 dB) when `bs_roformer_infer` / `python-audio-separator` is installed, else `htdemucs_6s` fallback → **de-reverb** pass (`dereverb_echo_mbr_fused.ckpt` via python-audio-separator, `DEREVERB_ENABLED`) → **piano-primary** mix (piano 1.0; only rescue with other 0.12 / bass 0.08 when piano RMS < 0.008). Never blends full-band stems into Transkun by default — that was feeding vocals/choir/cymbals into a solo-piano model and killing the left hand.
- **3 transcription modes:** `full_band` (above), `full_mix` (no separation, fastest), `solo_piano` (44.1 kHz leveling).
- **Pedal + artifact cleanup** (runs before MIDI→SongData): CC64 pedal extension first, then a three-rule pass — MERGE same-pitch re-trigger slivers (gap ≤ 0.065 s, velocity margin 10), KEEP real grace notes (0.03–0.12 s, resolves 1–2 semitones to an equal/louder note within 0.04 s) and KEEP real arpeggios (0.025–0.15 s stagger sustained by CC64) — then the bleed filter (`min_vel` 18 solo / 22 band, isolated sub-0.055 s ghosts, extreme-register MIDI ≥ 84 / ≤ 28 protection windows).
- **`POST /edit-notes` (optional, unused by default):** the server-side Gemini planner kept for anyone who wants it. The shipped player never calls it — Tony is local-only (see the PWA section).
- **Tempo/meter/key:** `PM2S` (`CRNNJointPM2S`) infers neural beats, downbeats, time signature and key from the cleaned performance MIDI; `_make_beat_grid` emits a monotonic `beatTimes` array (fixes 136-vs-71 BPM double-time errors) and the inferred meter drives `total_beats` and chord inference. Falls back to librosa tempo + heuristics when PM2S is unavailable.

### 2. Optional Colab GPU Notebook (`IvoryPrep_0Bob_Pipeline.ipynb`, 18 cells)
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
- **GPU pipeline upgrades mirror the backend:** BS-RoFormer-SW (`SEPARATOR="bs_roformer_sw"`) → de-reverb (`dereverb_echo_mbr_fused.ckpt`) → piano-primary stem → Transkun V2 → CC64 merge → smart grace/arpeggio/bleed cleanup → PM2S beat/meter/key. Helpers: `dereverb_wav`, `wav_rms`, `merge_retrigger_slivers`, `filter_bleed_shimmer`, `detect_time_signature_from_notes`, `make_beat_grid`, `pm2s_analyze`.
- **Section 7 — free live backend (the "just upload an MP3" path):** the notebook starts a FastAPI server + cloudflared tunnel exposing exactly the app's contract — `GET /health`, `POST /transcribe-file-async` (MP3 upload → job id), `POST /transcribe-async` (YouTube), `GET /jobs/{id}` → `{status, result:{song, bandAudioBase64, detectedMode, engine}}`. Paste the printed `https://….trycloudflare.com` URL into the drawer's **Advanced: live server transcription** and the app's upload button transcribes on the free T4 GPU. The URL changes per Colab session and dies when the runtime disconnects. Contract verified with a FastAPI TestClient against the real cell source.
- **Step 5b — arrangement fallback (guarded, `TSUMUGI_ENABLED`):** `tsumugi-piano-cover` V2 generates a playable solo-piano cover MIDI from a multi-track MIDI (`SOURCE_MIDI`), exports `<slug>_cover.mid` into `out_root` for IvoryPrep's MIDI importer. Use when a heavy-band song has no clean piano to extract.
- **Section 5 now loads `backend/ivoryprep_pipeline.py` from the repo** instead of holding 1.2k lines inline, so notebook and PC server can never drift. (A local `/content/ivoryprep/backend/` copy wins if present; otherwise it fetches `raw.githubusercontent.com/.../main/backend/ivoryprep_pipeline.py`.)

### 2b. Local GPU backend on your own PC (`backend/serve.py` + `backend/ivoryprep_pipeline.py`)
- **Shared code, one source of truth:** the entire transcription stack was extracted from notebook cell 5 into **`backend/ivoryprep_pipeline.py`** (functions: `separate_full_band`, `run_transkun`, `dereverb_wav`, `merge_retrigger_slivers`, `filter_bleed_shimmer`, `pm2s_analyze`, `split_hands_dynamic`, `infer_bar_chords`, `transcribe_to_song_json`, …). The notebook's section 5 now *downloads and execs that file* (cached), and `backend/serve.py` imports it — Colab and the PC run byte-identical code. Model paths honour `IVORYPREP_MODEL_DIR` / `IVORYPREP_WORK_DIR` / `IVORYPREP_TRANSKUN_DIR` / `IVORYPREP_YOURMT3_DIR`; regenerate with `python3 scripts/sync_pipeline_module.py` if you edit the notebook cell.
- **`backend/serve.py`** = FastAPI server with the same contract as the Colab tunnel and Modal app (`/health` v16, `/transcribe-file-async`, `/transcribe-async`, `/jobs/{id}`), a serialized job queue so two uploads can't fight over the GPU, `/health` reporting device + missing executables, and optional `--tunnel` (cloudflared quick tunnel) because an HTTPS page cannot call a plain `http://192.168.x.x` backend. `--app piano-practice-pwa/dist` also serves the player, so the phone gets one origin and the PWA's same-origin auto-detect connects with no typing. Returns `pianoAudioBase64` too, which the player loads into the piano stem slot.
- Verified with FastAPI's TestClient against a stubbed pipeline: health, multipart upload → job, done payload (`song`, `bandAudioBase64`, `pianoAudioBase64`, `detectedMode`, `engine`), unknown-job 404, empty-URL 400. Also smoke-started with `--app dist`: `/health` returns `version: 16`, `localServer: true`, `missingTools: ["ffmpeg","transkun"]`, and `/` serves `index.html`.
- Setup guide for a Pascal GTX 1080 / 8 GB: **`RUN_LOCAL_PC.md`** (torch cu118 wheels because the default PyPI wheel can miss sm_61, `htdemucs_6s` as the safe separator, `--song-type solo_piano` to skip separation).

### 3. Practice Player PWA (`piano-practice-pwa/`)
- **`Piano Only` vs `Song + Piano`** toggle right in the top bar (Songscription.ai-style).
- **Real `.mp3`/`.wav` stem playback** (`src/music/stemAudioPlayer.ts`) powered by **`soundtouchjs`** (`PitchShifter`) — real-time pitch-shift transpose (`-6` to `+6` st) without changing tempo.
- Synced two-hand SVG grand staff (`SheetMusicView.tsx`), 60fps falling-note roll with drag/wheel scrub (`PianoRollCanvas.tsx`), interactive digital piano (`DigitalPiano.tsx`), 4-layer enharmonic transposition (`theory.ts`), MIDI parser (`midiParser.ts`), Web Audio synth (`audioEngine.ts`), and 3 demo arrangements (`repertoire.ts`).
- **Zero-cost import drawer (default path):** one drop of the Colab `<song>_gig_pack.zip` loads score + `original.mp3` backing + `isolated_piano.mp3` stem in a single action (`src/music/zipImport.ts` unpacks deflate entries with the built-in `DecompressionStream`, no JSZip and no server). Individual `.json`/`.mid` + audio pickers remain for file-by-file loading, and the drawer links straight to the free Colab notebook. Live-server tools (upload, YouTube, backend URL, health) sit collapsed under **Advanced: live server transcription (optional, paid)** and `DEFAULT_BACKEND_URL` is empty, so nothing pings Modal on load.
- **Songscription-style shell:** left **library rail** (`SongLibraryRail.tsx` — key/BPM/bar count per song, audio + "edited" flags), centre **score/roll** workspace, right **inspector** (`ScoreInspector.tsx`). Responsive: the rail/inspector collapse below 960 px.
- **RAW MIDI ⇄ Arranged toggle** (`src/music/editOps.ts` → `arrangeNotes`): a non-destructive playability pass with Beginner/Intermediate/Advanced levels (thins dense voicings, drops quiet inner doubles, folds crossed left hands). RAW is always preserved — toggling back restores the untouched transcription.
- **Note editing with undo/redo** (`src/music/editOps.ts` + `useSongHistory.ts`): click a note head in the sheet or a falling note in the roll to select (shift-click adds), drag in the roll to re-pitch/re-time (0.25-beat snap), and use the inspector for ±semitones, ±octaves, length, hand reassignment (LH/RH), quantize, velocity and delete. Shortcuts: arrows / Alt-arrows, `[` `]`, Delete, Alt-mod `Ctrl/Cmd+Z` undo, `Shift+Ctrl/Cmd+Z` redo. Edits are pure/immutable and snapshot into an 80-step history.
- **Ask Tony** (`src/music/tony.ts` + `ScoreInspector.tsx`, mirrored in the mobile drawer): **local-only** natural-language score edits — no server call, no API key, no cost, works offline. Deterministic parser for transposition (incl. per-hand: "drop the left hand an octave"), bar deletion, hand reassignment/removal, grace-note cleanup, quantize (1/8 · 1/16 · 1/32), dynamics, note length and timing nudges. Every instruction routes through `editOps`, so each Tony edit is a single undo step; unrecognized phrasing returns a hint listing valid commands instead of guessing.
- **Tempo & Meter safety valves** (`src/music/songView.ts` → `buildEffectiveSong`): a `×0.5 / 1× / ×2` tempo-octave switch and a meter override (`Auto | 4/4 | 3/4 | 6/8 | 12/8`) in the Setlist drawer. They re-group bar lines and re-quantize the beat grid in TypeScript without re-transcribing; compound meters rebase to dotted-quarter pulses (a 4/4-at-60 transcription read as 12/8 drops ~1/3 of its bars). Note `startSec`/`durationSec` and the wall-clock beat map are preserved, so the playhead and `original.mp3` never drift.
- **Readable notation:** fingerings come from a fixed ±30 ms onset window with pitch dedupe and strictly unique 1–5 labels per hand cluster (6+ note voicings label five evenly spread tones instead of printing `1 1 3 3 4 5`); 8va brackets ignore notes shorter than ~100 ms so a C7 bleed sliver can't flip the whole bar.
- Build verified: `npm run build` passes cleanly (`dist/assets/index-*.js` ~102 kB gzipped).
