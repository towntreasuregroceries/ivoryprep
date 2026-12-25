# IvoryPrep — Project Status & AI Handoff Guide

> **Purpose:** Single source of truth so you can seamlessly resume this project in **any new AI conversation** (e.g., if you hit usage limits). Always keep this file updated and pushed to Git after every milestone.

**Last updated:** 2026-12-25  
**GitHub repo:** `https://github.com/towntreasuregroceries/ivoryprep`  
**Live GitHub Pages URL (once Pages finishes deploying):** `https://towntreasuregroceries.github.io/ivoryprep/`

---

## 1. What Is Built & Verified

### A. Practice Player PWA (`piano-practice-pwa/`)
Built with **React + TypeScript + Vite + `lucide-react` + `soundtouchjs`**.  
Build check: `npx tsc --noEmit && npm run build` passes cleanly (763 ms; `dist/assets/index-BezPruWT.js` 88.75 kB gzipped).

- **Two-Hand Grand Staff (`src/components/SheetMusicView.tsx`):** Warm ivory SVG engraving, treble/bass clefs, transposed key signature accidentals, barlines, chord symbols above bars, live playhead sweep, click-any-bar to seek.
- **60fps Falling-Note Piano Roll (`src/components/PianoRollCanvas.tsx`):** Pixel-aligned with keyboard via `src/music/pianoLayout.ts`, LH (amber) / RH (teal), note labels, glowing hit line, **touch/mouse drag & non-passive mouse-wheel scroll-to-scrub**, auto-hiding hint pill.
- **Interactive Digital Piano (`src/components/DigitalPiano.tsx`):** Mouse/touch playable, active RH/LH highlights, `Fit` / `49` / `61` / `88` key views.
- **4-Layer Real-Time Transposition Engine (`src/music/theory.ts`):** `-6` to `+6` semitones (or direct key picker) with proper enharmonic spelling (e.g., C + 1 → D♭ major), updating MIDI/falling notes, keyboard, sheet music key signatures/accidentals, chord symbols/slash basses, and real audio stems simultaneously.
- **Real `.mp3`/`.wav` Stem Playback (`src/music/stemAudioPlayer.ts`):** Loads `isolated_piano.mp3` + `band_minus_piano.mp3` with **real-time pitch-shift transpose without changing tempo** via `soundtouchjs` (`PitchShifter`), wired into `App.tsx` and the Stem Mixer (`stemPiano`, `stemBand`, `muteStemPiano`, `muteStemBand`).
- **YouTube Link & Playlist Queue (in Setlist Drawer):** Paste any YouTube video or playlist URL (`watch?v=`, `youtu.be/`, `playlist?list=`, `shorts/`), validates and persists the queue in `localStorage`, with one-click **Copy for Colab** exporting `YOUTUBE_URLS = [...]` ready for Cell 2 of the Colab notebook.
- **MIDI & Gig Pack Import (`src/music/midiParser.ts`):** Import `.mid` (with dynamic LH/RH hand splitter + chord inference) or `.json` Gig Packs matching `src/types/music.ts`.
- **Web Audio Synth Engine (`src/music/audioEngine.ts`):** RH/LH piano, band pad/bass, metronome click.
- **Demo Repertoire (`src/data/repertoire.ts`):** 3 playable two-hand arrangements (`Morning Grace`, `Autumn Leaves Groove`, `Sunday Keys Groove`).
- **Shortcuts:** `Space` play/pause, `↑`/`↓` transpose, `←`/`→` bar step, `L` A-B loop.
- **Standalone Offline Preview:** `ivoryprep.html` (291,952 bytes, refreshed from latest build).

### B. 0-Bob Google Colab Pipeline (`IvoryPrep_0Bob_Pipeline.ipynb`)
18 cells — JSON & Python AST validated across all code cells:
- **Ingest:** Single YouTube link, full YouTube playlist, copied `YOUTUBE_URLS` list from the app, or local MP3/WAV/M4A upload (`yt-dlp` + `ffmpeg`).
- **Stem Separation:** `htdemucs_6s` / `htdemucs` → compressed 128 kbps `isolated_piano.mp3` + `band_minus_piano.mp3`.
- **Transcription:** Toggle `transkun` (Transkun V2) / `muscriptor` + dynamic LH/RH hand splitter + bar-level chord inference.
- **One-Click ZIP Download:** Packages `<song>.json` (exact `SongData` schema), backup `.mid`, and `.mp3` stems, with optional Google Drive backup toggle.

### C. CI/CD Deployment (`.github/workflows/deploy-pages.yml`)
Automatically builds `piano-practice-pwa` and deploys `piano-practice-pwa/dist` to GitHub Pages on every push to `main`.

---

## 2. Optional Next Features
- [ ] **Click-to-edit notes** on the piano roll/sheet (delete wrong note or flip between LH/RH).
- [ ] **Save edited songs** back to downloadable `.json` Gig Pack directly from the browser.
- [ ] **Tauri (Windows) & Capacitor (Android/iOS)** wrappers once the PWA flow is finalized.
- [ ] **Optional `MuScriptor` CLI hook** in `IvoryPrep_0Bob_Pipeline.ipynb` for full-band mixes.

---

## 3. How to Resume in Any New Conversation
Copy-paste this message into a new chat:
> "Read `PROJECT_STATUS.md` in `towntreasuregroceries/ivoryprep` and continue from the next feature. Keep `PROJECT_STATUS.md` updated and pushed to Git after each milestone."
