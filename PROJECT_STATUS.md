# IvoryPrep — Project Status & AI Handoff Guide

> **Purpose:** This file is the single source of truth so you can seamlessly resume this project in **any new AI conversation** (e.g., after hitting usage limits or starting fresh). Always keep this file updated and pushed to Git after every milestone.

**Last updated:** 2026-12-25  
**GitHub repo:** `https://github.com/towntreasuregroceries/ivoryprep`  
**Original conversation title:** `Design software piano transcriptio...` (remote VM, not shared across conversations)

---

## 1. What We Are Building

**IvoryPrep** — a **0-bob (zero monthly cost)** cross-platform piano transcription & gig-prep practice system inspired by Songscription.ai, built for a small circle of musicians on **Windows, Android, and iOS** (non-commercial personal/group use).

### Architecture (0-Bob Stack)
| Layer | Tool / Tech | Why |
| :--- | :--- | :--- |
| **Practice Player PWA** (`piano-practice-pwa`) | React + TypeScript + Vite PWA (wrappable in Tauri for Windows & Capacitor for Android/iOS) | One codebase, runs natively everywhere, 60fps Canvas piano roll, Web Audio stem mixing |
| **Audio → Gig Pack Pipeline** (`IvoryPrep_0Bob_Pipeline.ipynb`) | Free Google Colab GPU notebook (15 cells) | Runs heavy AI models in batches at $0/month; friends just open cached results |
| **Stem Separation** | `htdemucs_6s` / `htdemucs` (Demucs v4) | Exports compressed 128 kbps `isolated_piano.mp3` + `band_minus_piano.mp3` |
| **Transcription AI** | Toggle: `transkun` (Transkun V2, solo/clean piano) or `muscriptor` (full-band mixes) | Dynamic LH/RH hand splitter (not just a blind Middle-C cut) |
| **Audio Playback & Transpose** | Web Audio API + real-time pitch-shift library (e.g. SoundTouch / AudioWorklet) | Transpose `-6` to `+6` semitones without changing tempo |
| **Storage / Hosting** | GitHub Pages (free HTTPS mobile link) + ZIP Gig Packs (optional Google Drive backup) | $0 cost, no credit card required |

### 4-Layer Real-Time Transposition Engine
1. **MIDI & Falling Notes:** Shift pitch integers by Δ semitones.
2. **Digital Piano Keyboard:** Highlights exact transposed keys (color-coded LH amber / RH teal).
3. **Sheet Music & Chord Symbols:** Re-spells enharmonics properly for the new key signature (e.g., C + 1 → D♭ major, not C♯) and updates chord symbols + slash basses above the staff.
4. **Audio Stems:** Real-time pitch shifting without changing tempo (`isolated_piano.mp3` + `band_minus_piano.mp3`).

---

## 2. Exact State Where We Stopped

### Completed & Working (preserved in `ivoryprep.html` in this repo!)
The standalone offline bundle **`ivoryprep.html`** (286,857 bytes, built from `piano-practice-pwa`) includes:
- **Two-Hand Grand Staff Sheet Music (`SheetMusicView.tsx`):** Custom SVG engraving on warm ivory paper with treble/bass clefs, accurate key signatures, barlines, beat-aligned chords, chord symbols above every bar, live playhead sweep, click-any-bar to seek.
- **60fps Falling-Note Piano Roll (`PianoRollCanvas.tsx`):** Pixel-aligned with keyboard via `pianoLayout.ts`, color-coded LH (amber) and RH (teal), note labels, glowing hit line.
- **Scroll & Scrub on Piano Roll:** Touch/mouse drag (pull down to bring upcoming notes down, drag up to rewind) + mouse wheel/trackpad non-passive beat-by-beat scrub + auto-hiding `Drag or scroll roll to scrub` hint pill.
- **Interactive Digital Piano (`DigitalPiano.tsx`):** Mouse/touch playable (Android/iOS), highlights active RH/LH notes, supports `Fit`, `49`, `61`, and `88` key views.
- **End-to-End Transposition Engine (`theory.ts`):** Shifts `-6` to `+6` semitones (or direct key picker) with proper enharmonic spelling across audio, sheet music, chord symbols, slash basses, chord tone chips, falling notes, and keyboard.
- **Web Audio Synth Engine (`audioEngine.ts`):** RH/LH piano, band, metronome.
- **MIDI Parser (`midiParser.ts`)** & **Demo Repertoire (`repertoire.ts`)**.
- **View Modes & Shortcuts:** `Split` / `Sheet` / `Roll`, `Space` play/pause, `↑`/`↓` transpose, `←`/`→` bar step, `L` loop.

### Previously Built on Old VM Only (NOT yet in this repo — needs recreating if starting fresh)
1. **`piano-practice-pwa/` source code** (only the compiled `ivoryprep.html` bundle was recovered and uploaded here).
2. **`IvoryPrep_0Bob_Pipeline.ipynb`** (15-cell Google Colab notebook):
   - Ingest: single YouTube link, full YouTube playlist, or local MP3/WAV/M4A upload (`yt-dlp` + `ffmpeg`).
   - Stem separation: `htdemucs_6s` / `htdemucs` → 128 kbps `isolated_piano.mp3` + `band_minus_piano.mp3`.
   - Transcription: toggle `transkun` / `muscriptor` + dynamic LH/RH splitter.
   - One-click ZIP download: `<song>.json` Gig Pack (matching `types/music.ts`), backup `.mid`, and `.mp3` stems + optional Google Drive backup toggle.

### Interrupted In-Progress Task (when usage limit hit)
Task list from the previous conversation (`Design software piano transcriptio...`):
- [x] Install audio pitch-shift library and build stem player (`src/music/stemAudioPlayer.ts`)
- [ ] **← STOPPED HERE (1/4):** **Wire MP3 stems into App and Stem Mixer**
  - Partial uncommitted diff seen in screenshot (`5 files changed, +436 -7`):
  - `src/App.tsx` imported `{ stemPlayer, type StemSlot } from './music/stemAudioPlayer'`
  - Added to default `StemMix` state:
    ```ts
    stemPiano: 0.92,
    stemBand: 0.85,
    muteStemPiano: false,
    muteStemBand: false,
    ```
- [ ] Verify TypeScript (`npx tsc --noEmit`) and production build (`npm run build`)
- [ ] Create GitHub repo, push, and enable GitHub Pages

---

## 3. Known File Layout (Original `piano-practice-pwa`)
```text
piano-practice-pwa/
├── index.html
├── package.json
└── src/
    ├── App.tsx
    ├── index.css
    ├── components/
    │   ├── DigitalPiano.tsx
    │   ├── PianoRollCanvas.tsx
    │   └── SheetMusicView.tsx
    ├── data/
    │   └── repertoire.ts
    ├── music/
    │   ├── audioEngine.ts
    │   ├── midiParser.ts
    │   ├── pianoLayout.ts
    │   ├── stemAudioPlayer.ts   # New: real .mp3 stem playback + pitch-shift transpose
    │   └── theory.ts
    └── types/
        └── music.ts             # Hand, KeyboardRange, SongData, StemMix, ViewMode
```

---

## 4. Next Steps (Pick Up Here in a New Conversation)

1. **Scaffold/recreate `piano-practice-pwa`** (React + TypeScript + Vite + `lucide-react`) matching the verified feature set preserved in `ivoryprep.html`.
2. **Wire real `.mp3` stem playback** (`isolated_piano.mp3` + `band_minus_piano.mp3`) with real-time pitch-shift transpose (without changing tempo) into `App.tsx` and Stem Mixer (`stemPiano`, `stemBand`, `muteStemPiano`, `muteStemBand`).
3. **Recreate `IvoryPrep_0Bob_Pipeline.ipynb`** (15-cell Google Colab notebook matching the `types/music.ts` Gig Pack JSON schema).
4. **Optional next feature:** Click-to-edit notes (delete wrong note or flip between LH/RH).
5. **Verify & Deploy:** Run `npx tsc --noEmit && npm run build`, push to `towntreasuregroceries/ivoryprep`, and enable GitHub Pages for live mobile testing.

---

## 5. How to Resume in Any New Conversation
Copy-paste this message into a new chat:
> "Clone `https://github.com/towntreasuregroceries/ivoryprep`, read `PROJECT_STATUS.md`, and continue from the next unchecked step. Keep `PROJECT_STATUS.md` updated and pushed to Git after each milestone."
