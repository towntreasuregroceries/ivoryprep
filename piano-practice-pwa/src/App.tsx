import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Copy,
  ExternalLink,
  FileAudio,
  Headphones,
  ListMusic,
  Loader2,
  Minus,
  Music2,
  Pause,
  Piano,
  Play,
  PlaySquare,
  Plus,
  Repeat,
  RotateCcw,
  Settings2,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Upload,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import { DEMO_REPERTOIRE } from './data/repertoire';
import type {
  FingerNumber,
  Hand,
  KeyboardRange,
  NoteEvent,
  SongData,
  StemMix,
  ViewMode,
} from './types/music';
import { audioEngine } from './music/audioEngine';
import { stemPlayer, type StemSlot } from './music/stemAudioPlayer';
import { parseMidiFile } from './music/midiParser';
import { computeSongFingerings } from './music/fingering';
import { useSongHistory } from './music/useSongHistory';
import { applyTonyPlan, parseTonyLocally, TONY_EXAMPLES } from './music/tony';
import { classifyBundle, readZipFiles } from './music/zipImport';
import { SongLibraryRail } from './components/SongLibraryRail';
import { ScoreInspector } from './components/ScoreInspector';
import {
  arrangeNotes,
  deleteNotes,
  moveNotes,
  quantizeNotes,
  resizeNotes,
  setHand,
  withNotes,
} from './music/editOps';
import { beatToSec, noteStartSec, secToBeat } from './music/timing';
import {
  buildEffectiveSong,
  effectiveBeatScale,
  type MeterOption,
  type TempoOctave,
} from './music/songView';
import {
  ALL_KEY_PCS,
  formatChordSymbol,
  formatKeyName,
  formatPitchClass,
  getBeatsPerBar,
  getChordTonePcs,
  keyPreferFlats,
  transposePc,
} from './music/theory';
import { buildKeyLayouts, resolveKeyboardBounds } from './music/pianoLayout';
import { SheetMusicView } from './components/SheetMusicView';
import { PianoRollCanvas } from './components/PianoRollCanvas';
import { DigitalPiano } from './components/DigitalPiano';

type PlaybackMode = 'piano-only' | 'song-plus-piano';

const DEFAULT_MIX: StemMix = {
  pianoRH: 0.9,
  pianoLH: 0.86,
  band: 0.72,
  metronome: 0.45,
  stemPiano: 0.92,
  stemBand: 0.85,
  muteRH: false,
  muteLH: false,
  muteBand: false,
  muteMetronome: true,
  muteStemPiano: false,
  muteStemBand: false,
};

const BACKEND_URL_KEY = 'ivoryprep_backend_url_v2';
// Zero-cost default: no server. Importing a Colab bundle needs no backend at all;
// the live server is an optional extra you can point at in Advanced.
const DEFAULT_BACKEND_URL = '';
const COLAB_URL =
  'https://colab.research.google.com/github/towntreasuregroceries/ivoryprep/blob/main/IvoryPrep_0Bob_Pipeline.ipynb';
const LOCAL_PC_GUIDE_URL =
  'https://github.com/towntreasuregroceries/ivoryprep/blob/main/RUN_LOCAL_PC.md';

function hostOf(url: string): string {
  try {
    return new URL(url).host;
  } catch {
    return url;
  }
}

function isWebpageUrl(url: string): boolean {
  const low = url.toLowerCase();
  return (
    low.includes('colab.research.google.com') ||
    low.includes('github.com') ||
    low.includes('github.io') ||
    low.includes('youtube.com') ||
    low.includes('youtu.be')
  );
}

function parseYouTubeLink(raw: string): { kind: 'video' | 'playlist'; refId: string; normalizedUrl: string } | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  let urlObj: URL;
  try {
    urlObj = new URL(trimmed.startsWith('http') ? trimmed : `https://${trimmed}`);
  } catch {
    return null;
  }
  const host = urlObj.hostname.replace(/^www\./, '').toLowerCase();
  if (!['youtube.com', 'm.youtube.com', 'music.youtube.com', 'youtu.be'].includes(host)) {
    return null;
  }
  const listId = urlObj.searchParams.get('list');
  const videoId =
    host === 'youtu.be'
      ? urlObj.pathname.split('/').filter(Boolean)[0] ?? null
      : urlObj.searchParams.get('v') ?? (urlObj.pathname.startsWith('/shorts/') ? urlObj.pathname.split('/')[2] : null);

  if (listId && (!videoId || urlObj.pathname.includes('/playlist'))) {
    return {
      kind: 'playlist',
      refId: listId,
      normalizedUrl: `https://www.youtube.com/playlist?list=${listId}`,
    };
  }
  if (videoId && /^[a-zA-Z0-9_-]{6,}$/.test(videoId)) {
    return {
      kind: 'video',
      refId: videoId,
      normalizedUrl: `https://www.youtube.com/watch?v=${videoId}`,
    };
  }
  if (listId) {
    return {
      kind: 'playlist',
      refId: listId,
      normalizedUrl: `https://www.youtube.com/playlist?list=${listId}`,
    };
  }
  return null;
}

type BackendState = 'idle' | 'checking' | 'ok' | 'http-error' | 'unreachable';

interface BackendHealth {
  state: BackendState;
  version?: number;
  code?: number;
  detail?: string;
  checkedAt?: number;
}

/** Human-readable diagnosis for a failed backend call (fetch vs HTTP). */
function describeBackendFailure(err: unknown, apiBase: string, code?: number): string {
  if (code === 404) {
    const host = (() => {
      try {
        return new URL(apiBase).host;
      } catch {
        return apiBase;
      }
    })();
    return `Transcription server returned 404 — nothing is answering at ${host}. That saved URL is dead: re-run section 7 in the notebook and paste the fresh tunnel URL, or run backend/serve.py on your PC and paste its URL. Tap Forget to clear the dead address.`;
  }
  if (code === 429) {
    return `Transcription server is rate-limited (HTTP 429). Wait a minute and retry, or use Colab.`;
  }
  if (code && code >= 500) {
    return `Transcription server failed (HTTP ${code}). This is a backend error, not your audio — retry, or use Colab.`;
  }
  if (err instanceof TypeError) {
    return `Couldn't reach ${apiBase} from this device (network/CORS). The server may be stopped, or the phone is blocking it — on a LAN address that is usually Chrome refusing plain http from an https page, so use a tunnel URL instead.`;
  }
  return err instanceof Error ? err.message : 'Transcription failed.';
}

export function App() {
  // Song library with full undo/redo (every note edit is undoable)
  const history = useSongHistory(DEMO_REPERTOIRE);
  const songs = history.songs;
  const [activeSongId, setActiveSongId] = useState<string>(DEMO_REPERTOIRE[0].id);
  const songsRef = useRef(songs);
  songsRef.current = songs;
  const commitSongs = history.commit;
  const setSongs = useCallback(
    (next: SongData[] | ((prev: SongData[]) => SongData[])) => {
      commitSongs(typeof next === 'function' ? next(songsRef.current) : next);
    },
    [commitSongs]
  );
  const song = useMemo(
    () => songs.find((s) => s.id === activeSongId) ?? songs[0],
    [songs, activeSongId]
  );

  const [isPlaying, setIsPlaying] = useState(false);
  const [currentBeat, setCurrentBeat] = useState(0);
  const [tempoScale, setTempoScale] = useState(1.0);
  // Tempo-octave safety valve: ×0.5 / ×2 correct 2x/0.5x auto-tempo errors
  // (e.g. 136 BPM detected when the true tempo is 71) without re-transcribing.
  const [tempoOctave, setTempoOctave] = useState<TempoOctave>(1);
  // Meter override: re-groups bar lines & re-quantizes the beat grid in TS.
  const [meterOverride, setMeterOverride] = useState<MeterOption>('auto');
  // RAW MIDI ⇄ Arranged (Songscription's "Arranged by" switch): arranged is a
  // non-destructive playability pass rendered on top of the raw transcription.
  const [arrangement, setArrangement] = useState<'raw' | 'arranged'>('raw');
  const [arrangeLevel, setArrangeLevel] = useState<1 | 2 | 3>(1);
  // Score editing: click notes to select, then edit; all edits are undoable.
  const [editMode, setEditMode] = useState(false);
  const [selectedNoteIds, setSelectedNoteIds] = useState<Set<string>>(new Set());
  const [editedSongIds, setEditedSongIds] = useState<Set<string>>(new Set());
  // Tony (local, on-device natural-language edits — no server, no API key)
  const [tonyValue, setTonyValue] = useState('');
  const [tonyStatus, setTonyStatus] = useState<string | null>(null);
  // Optional live-server tools stay collapsed unless you ask for them
  const [showServerTools, setShowServerTools] = useState(false);
  const [importBusy, setImportBusy] = useState(false);
  const [transpose, setTranspose] = useState(0);
  const [viewMode, setViewMode] = useState<ViewMode>('split');
  const [playbackMode, setPlaybackMode] = useState<PlaybackMode>('song-plus-piano');
  const [keyboardRange, setKeyboardRange] = useState<KeyboardRange>('fit');
  const [loopEnabled, setLoopEnabled] = useState(false);
  // Loop A/B bounds are stored in exact audio seconds so they stay correct when
  // the tempo-octave / meter overrides change the beat domain.
  const [loopStartSec, setLoopStartSec] = useState(0);
  const [loopEndSec, setLoopEndSec] = useState(0);
  const [showFingerings, setShowFingerings] = useState(true);
  const [mix, setMix] = useState<StemMix>(DEFAULT_MIX);

  // Effective song: applies the tempo-octave (×0.5/×2) and meter-override safety
  // valves. All rendering, scheduling, and the metronome read this so bar lines,
  // beats, and BPM re-group instantly without re-transcribing. Exact audio seconds
  // on notes are preserved, so playback never drifts from original.mp3.
  // Arranged view (non-destructive): the raw transcription is always kept, the
  // playability pass only changes what is rendered/played.
  const displaySong = useMemo(
    () =>
      arrangement === 'arranged' ? withNotes(song, arrangeNotes(song.notes, arrangeLevel)) : song,
    [song, arrangement, arrangeLevel]
  );

  const viewSong = useMemo(
    () => buildEffectiveSong(displaySong, { tempoOctave, meter: meterOverride }),
    [displaySong, tempoOctave, meterOverride]
  );

  const [showMixer, setShowMixer] = useState(false);
  const [showSetlist, setShowSetlist] = useState(false);
  const [showBackendCfg, setShowBackendCfg] = useState(false);

  const [stemNames, setStemNames] = useState<{ piano: string | null; band: string | null }>({
    piano: null,
    band: null,
  });
  const [statusToast, setStatusToast] = useState<string | null>(null);

  // Live backend request progress
  const [txStatus, setTxStatus] = useState<string | null>(null);
  const [songType, setSongType] = useState<'auto' | 'full_band' | 'full_mix' | 'solo_piano'>('auto');

  // YouTube immediate transcription state
  const [ytInput, setYtInput] = useState('');
  const [ytError, setYtError] = useState<string | null>(null);
  // Upload/job failures belong next to the upload button, not in the YouTube strip
  const [uploadError, setUploadError] = useState<string | null>(null);
  // What the last transcription actually did (source stem, bleed removed, hand moves)
  const [txReport, setTxReport] = useState<{
    mode?: string;
    engine?: string;
    sourceStem?: string;
    pianoRms?: number | null;
    noteCount?: number;
    notesPerSecond?: number;
    polyphonyRemoved?: number;
    handMoves?: number;
    maxSimultaneous?: number;
    separator?: string;
  } | null>(null);
  const [ytLoading, setYtLoading] = useState(false);
  // Live backend diagnostics (makes a stopped/undeployed Modal app self-evident)
  const [backendHealth, setBackendHealth] = useState<BackendHealth>({ state: 'idle' });
  const [backendInfo, setBackendInfo] = useState<{
    youtube?: { ytdlp?: string | null; jsRuntime?: string | null; cookiesFile?: boolean; lastError?: string | null };
    gemini?: { enabled?: boolean };
    engines?: { transkun?: boolean; bytedance?: boolean };
  }>({});
  const [backendUrl, setBackendUrl] = useState<string>(() => {
    try {
      const saved = (localStorage.getItem(BACKEND_URL_KEY) ?? '').trim();
      if (!saved || isWebpageUrl(saved)) {
        return DEFAULT_BACKEND_URL;
      }
      return saved;
    } catch {
      return DEFAULT_BACKEND_URL;
    }
  });

  useEffect(() => {
    try {
      localStorage.setItem(BACKEND_URL_KEY, backendUrl.trim());
    } catch {
      // Ignore storage error
    }
  }, [backendUrl]);

  const checkBackendHealth = useCallback(async (): Promise<BackendHealth> => {
    const apiBase = backendUrl.trim().replace(/\/+$/, '');
    if (!apiBase || isWebpageUrl(apiBase)) {
      const bad: BackendHealth = { state: 'unreachable', detail: 'No API server URL set.', checkedAt: Date.now() };
      setBackendHealth(bad);
      return bad;
    }
    setBackendHealth((prev) => ({ ...prev, state: 'checking' }));
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 12000);
    try {
      const res = await fetch(`${apiBase}/health`, { signal: controller.signal });
      if (!res.ok) {
        const bad: BackendHealth = {
          state: 'http-error',
          code: res.status,
          detail:
            res.status === 404
              ? `Nothing answering at ${hostOf(apiBase)} (404)`
              : `${hostOf(apiBase)} responded HTTP ${res.status}`,
          checkedAt: Date.now(),
        };
        setBackendHealth(bad);
        return bad;
      }
      const body = (await res.json()) as {
        version?: number;
        ok?: boolean;
        youtube?: { ytdlp?: string | null; jsRuntime?: string | null; cookiesFile?: boolean; lastError?: string | null };
        gemini?: { enabled?: boolean };
        engines?: { transkun?: boolean; bytedance?: boolean };
      };
      setBackendInfo({ youtube: body.youtube, gemini: body.gemini, engines: body.engines });
      const good: BackendHealth = {
        state: 'ok',
        version: typeof body.version === 'number' ? body.version : undefined,
        checkedAt: Date.now(),
      };
      setBackendHealth(good);
      return good;
    } catch {
      const bad: BackendHealth = {
        state: 'unreachable',
        detail: 'Cannot reach the server from this device',
        checkedAt: Date.now(),
      };
      setBackendHealth(bad);
      return bad;
    } finally {
      window.clearTimeout(timer);
    }
  }, [backendUrl]);

  // If no server is configured, check whether the page itself is being served by
  // backend/serve.py (--app mode). Then the API is same-origin: adopt it silently
  // so the phone connects with zero typing and no mixed-content problems.
  useEffect(() => {
    // Skip only when a *remote* server is configured; a saved localhost URL from a
    // previous run can point at a dead port, so still verify against this origin.
    const savedIsLocal = /^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])/i.test(backendUrl.trim());
    if (backendUrl.trim() && !savedIsLocal) return;
    const origin = window.location.origin;
    if (!/^https?:$/.test(window.location.protocol)) return;
    let cancelled = false;
    (async () => {
      try {
        const res = await fetch(`${origin}/health`, { cache: 'no-store' });
        if (!res.ok || cancelled) return;
        const body = (await res.json()) as { ok?: boolean; localServer?: boolean };
        if (cancelled || body?.ok !== true) return;
        if (origin.replace(/\/+$/, '') !== backendUrl.trim().replace(/\/+$/, '')) {
          setBackendUrl(origin);
        }
      } catch {
        // Not served by our backend — stay offline-only.
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [backendUrl]);

  // Probe the optional backend only when one is actually configured
  useEffect(() => {
    if (!backendUrl.trim()) return;
    void checkBackendHealth();
  }, [checkBackendHealth, backendUrl]);

  const parsedYt = useMemo(() => parseYouTubeLink(ytInput), [ytInput]);
  const isDefaultModalBackend = backendUrl.trim().replace(/\/+$/, '') === DEFAULT_BACKEND_URL;
  const uploadAudioInputRef = useRef<HTMLInputElement | null>(null);

  // Keep decoded AudioBuffers attached per song ID so switching songs preserves stems
  const songAudioBuffersRef = useRef<Map<string, { buffer: AudioBuffer; name: string }>>(new Map());

  const showToast = useCallback((msg: string) => {
    setStatusToast(msg);
    window.setTimeout(() => {
      setStatusToast((prev) => (prev === msg ? null : prev));
    }, 3400);
  }, []);

  // Refs for jitter-free Web Audio lookahead scheduler + smooth 60fps visuals
  const beatRef = useRef(currentBeat);
  beatRef.current = currentBeat;
  const isPlayingRef = useRef(isPlaying);
  isPlayingRef.current = isPlaying;
  const mixRef = useRef(mix);
  mixRef.current = mix;
  const playbackModeRef = useRef(playbackMode);
  playbackModeRef.current = playbackMode;
  const transposeRef = useRef(transpose);
  transposeRef.current = transpose;
  const tempoScaleRef = useRef(tempoScale);
  const songRef = useRef(viewSong);
  songRef.current = viewSong;
  const loopRef = useRef({ enabled: loopEnabled, startSec: loopStartSec, endSec: loopEndSec });
  loopRef.current = { enabled: loopEnabled, startSec: loopStartSec, endSec: loopEndSec };

  // Keep the playhead locked to WALL-CLOCK time when the beat domain changes
  // (×0.5 / ×2 tempo-octave or a meter override). Without this, beat 120 would
  // jump to the middle of the song after a tempo-octave switch. Both view domains
  // share the same audio timeline, so a pure ratio converts between them.
  const prevBeatScaleRef = useRef({
    songId: song.id,
    scale: effectiveBeatScale(song, { tempoOctave, meter: meterOverride }),
  });
  useEffect(() => {
    const scale = effectiveBeatScale(song, { tempoOctave, meter: meterOverride });
    const prev = prevBeatScaleRef.current;
    if (prev.songId === song.id && prev.scale === scale) return;
    prevBeatScaleRef.current = { songId: song.id, scale };
    if (prev.songId !== song.id || prev.scale <= 0) return;
    const nextBeat = beatRef.current * (scale / prev.scale);
    beatRef.current = nextBeat;
    setCurrentBeat(nextBeat);
  }, [song, tempoOctave, meterOverride]);

  // New song loaded -> clear transcription-derived overrides and loop bounds
  const activeSongIdRef = useRef(activeSongId);
  useEffect(() => {
    if (activeSongIdRef.current === activeSongId) return;
    activeSongIdRef.current = activeSongId;
    setTempoOctave(1);
    setMeterOverride('auto');
    setLoopEnabled(false);
    beatRef.current = 0;
    setCurrentBeat(0);
    setSelectedNoteIds(new Set());
    setArrangement('raw');
  }, [activeSongId]);

  // Audio-clock anchor for Piano Only mode (or when no real audio stem is attached)
  const localClockRef = useRef({ startSongSec: 0, startCtxTime: 0 });
  const nextNoteIdxRef = useRef(0);
  const nextChordIdxRef = useRef(0);
  const lastMetroBeatRef = useRef<number>(-1);

  const beatsToSec = useCallback(
    (beat: number, targetSong = songRef.current) => beatToSec(beat, targetSong),
    []
  );

  // Precompute sorted playback notes with crisp CC64 sustain handling (no double-extension)
  const playbackNotes = useMemo(() => {
    const rawPedals = [...(viewSong.pedalEvents ?? [])].sort((a, b) => a.startBeat - b.startBeat);
    const mergedPedals: Array<{ startBeat: number; endBeat: number }> = [];
    // Only debounce sensor glitches (<= 15ms) so rapid syncopated re-pedals stay clean
    const bridgeGapBeats = (0.015 * viewSong.bpm) / 60;
    for (const p of rawPedals) {
      if (p.endBeat <= p.startBeat + 0.015) continue;
      if (mergedPedals.length > 0 && p.startBeat - mergedPedals[mergedPedals.length - 1].endBeat <= bridgeGapBeats) {
        mergedPedals[mergedPedals.length - 1].endBeat = Math.max(
          mergedPedals[mergedPedals.length - 1].endBeat,
          p.endBeat
        );
      } else {
        mergedPedals.push({ startBeat: p.startBeat, endBeat: p.endBeat });
      }
    }

    const sorted = [...viewSong.notes]
      .sort((a, b) => a.startBeat - b.startBeat || a.pitch - b.pitch)
      .map((n) => ({
        note: n,
        effectiveSustainBeats: Math.max(n.durationBeats, n.sustainBeats ?? n.durationBeats),
        pedalHeld: false,
      }));

    // Only extend via CC64 when the source model has NOT already pedal-extended note offsets
    const alreadyExtended = Boolean(viewSong.pedalExtended);
    const catchBeats = (0.025 * viewSong.bpm) / 60;
    const maxSustainBeats = (12.0 * viewSong.bpm) / 60;
    const byPitch = new Map<number, typeof sorted>();
    for (const entry of sorted) {
      const list = byPitch.get(entry.note.pitch) ?? [];
      list.push(entry);
      byPitch.set(entry.note.pitch, list);
    }

    for (const list of byPitch.values()) {
      for (let i = 0; i < list.length; i++) {
        const entry = list[i];
        const keyEndBeat = entry.note.startBeat + entry.note.durationBeats;
        let susEnd = entry.note.startBeat + entry.effectiveSustainBeats;
        let pedalHeld = susEnd > keyEndBeat + 0.04;
        if (!alreadyExtended) {
          for (const p of mergedPedals) {
            if (p.startBeat <= susEnd + catchBeats && p.endBeat > susEnd) {
              susEnd = p.endBeat;
              pedalHeld = true;
            }
          }
        } else if (!pedalHeld) {
          // Still mark pedalHeld if note rings during an active pedal for damper-off release shading
          pedalHeld = mergedPedals.some((p) => p.startBeat <= susEnd && p.endBeat >= susEnd - 0.04);
        }
        // Stop sustain cleanly just before the same pitch is struck again
        if (i + 1 < list.length) {
          const nextStart = list[i + 1].note.startBeat;
          const guard = (0.015 * viewSong.bpm) / 60;
          if (susEnd > nextStart - guard) {
            susEnd = Math.max(keyEndBeat, nextStart - guard);
          }
        }
        entry.effectiveSustainBeats = Math.min(maxSustainBeats, Math.max(entry.note.durationBeats, susEnd - entry.note.startBeat));
        entry.pedalHeld = pedalHeld;
      }
    }

    return sorted;
  }, [viewSong.notes, viewSong.pedalEvents, viewSong.pedalExtended, viewSong.bpm]);

  const playbackNotesRef = useRef(playbackNotes);
  playbackNotesRef.current = playbackNotes;

  const sortedChords = useMemo(
    () => [...viewSong.chords].sort((a, b) => a.startBeat - b.startBeat),
    [viewSong.chords]
  );
  const sortedChordsRef = useRef(sortedChords);
  sortedChordsRef.current = sortedChords;

  const resetSchedCursors = useCallback((startBeat: number) => {
    const eps = 0.004;
    const notes = playbackNotesRef.current;
    let lo = 0;
    let hi = notes.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (notes[mid].note.startBeat < startBeat - eps) lo = mid + 1;
      else hi = mid;
    }
    nextNoteIdxRef.current = lo;

    const chords = sortedChordsRef.current;
    let cIdx = 0;
    while (cIdx < chords.length && chords[cIdx].startBeat < startBeat - eps) cIdx++;
    nextChordIdxRef.current = cIdx;

    lastMetroBeatRef.current = Math.floor(startBeat) - 1;
  }, []);

  const readCurrentSongSec = useCallback((useStemClock: boolean): number => {
    if (useStemClock && stemPlayer.hasAnyStem()) {
      return stemPlayer.getCurrentTimeSec();
    }
    const ctx = audioEngine.getContext();
    if (!ctx) return localClockRef.current.startSongSec;
    const elapsed = Math.max(0, ctx.currentTime - localClockRef.current.startCtxTime);
    return localClockRef.current.startSongSec + elapsed * tempoScaleRef.current;
  }, []);

  const anchorLocalClock = useCallback((songSec: number) => {
    const ctx = audioEngine.ensureContext();
    localClockRef.current = {
      startSongSec: Math.max(0, songSec),
      startCtxTime: ctx.currentTime,
    };
  }, []);

  // Effective mute state driven by Songscription-style PlaybackMode
  const effectiveMuteStemPiano = playbackMode === 'piano-only' ? true : mix.muteStemPiano;
  const effectiveMuteStemBand = playbackMode === 'piano-only' ? true : mix.muteStemBand;
  const effectiveMuteSynthBand = playbackMode === 'piano-only' ? true : mix.muteBand;

  // Effective transpose for audio:
  // - In "Song + Piano" mode, keep the original song & piano audio in the song's actual key (visual-only transpose).
  // - In "Piano Only" mode, transpose the piano sound along with the visuals (like songscription.ai).
  const audioTranspose = playbackMode === 'piano-only' ? transpose : 0;

  // Sync stem player parameters in real time (without jumping the local clock on tempo change)
  useEffect(() => {
    stemPlayer.setTranspose(audioTranspose);
  }, [audioTranspose]);

  useEffect(() => {
    const prevTempo = tempoScaleRef.current;
    if (isPlayingRef.current && Math.abs(prevTempo - tempoScale) > 0.0001) {
      const curSec = readCurrentSongSec(playbackModeRef.current === 'song-plus-piano');
      const ctx = audioEngine.getContext();
      if (ctx) {
        localClockRef.current = { startSongSec: curSec, startCtxTime: ctx.currentTime };
      }
    }
    tempoScaleRef.current = tempoScale;
    stemPlayer.setTempo(tempoScale);
  }, [tempoScale, readCurrentSongSec]);

  // Stop silent stem playback (and SoundTouchJS CPU load) when switching to Piano Only mode mid-play
  useEffect(() => {
    if (!isPlayingRef.current) return;
    if (playbackMode === 'piano-only') {
      const curSec = beatsToSec(beatRef.current);
      anchorLocalClock(curSec);
      stemPlayer.pause();
    } else if (stemPlayer.hasAnyStem()) {
      const curSec = beatsToSec(beatRef.current);
      anchorLocalClock(curSec);
      stemPlayer.play(curSec);
    }
  }, [playbackMode, beatsToSec, anchorLocalClock]);

  useEffect(() => {
    stemPlayer.setMix(
      mix.stemPiano,
      mix.stemBand,
      effectiveMuteStemPiano,
      effectiveMuteStemBand
    );
  }, [mix.stemPiano, mix.stemBand, effectiveMuteStemPiano, effectiveMuteStemBand]);

  // Reset triggers & restore song's own attached audio buffer if available
  useEffect(() => {
    setIsPlaying(false);
    audioEngine.stopAllVoices();
    stemPlayer.pause();
    stemPlayer.unloadAll();
    const attached = songAudioBuffersRef.current.get(activeSongId);
    if (attached) {
      stemPlayer.loadStemBuffer('band', attached.buffer, attached.name);
      setStemNames({ piano: null, band: attached.name });
    } else {
      setStemNames({ piano: null, band: null });
    }
    setCurrentBeat(0);
    setLoopStartSec(0);
    setLoopEndSec(
      beatToSec(Math.min(song.totalBeats, getBeatsPerBar(song.timeSignature) * 2), song)
    );
    localClockRef.current = { startSongSec: 0, startCtxTime: 0 };
    resetSchedCursors(0);
  }, [activeSongId, song.totalBeats, song.timeSignature, resetSchedCursors]);

  const seekBeat = useCallback(
    (nextBeat: number) => {
      const clamped = Math.max(0, Math.min(songRef.current.totalBeats, nextBeat));
      beatRef.current = clamped;
      setCurrentBeat(clamped);
      audioEngine.stopAllVoices();
      resetSchedCursors(clamped);
      const targetSec = beatsToSec(clamped);
      if (isPlayingRef.current) {
        anchorLocalClock(targetSec);
      } else {
        localClockRef.current.startSongSec = targetSec;
      }
      if (playbackModeRef.current === 'song-plus-piano') {
        stemPlayer.seek(targetSec);
      }
    },
    [beatsToSec, resetSchedCursors, anchorLocalClock]
  );

  const togglePlay = useCallback(() => {
    const ctx = audioEngine.ensureContext();
    setIsPlaying((prev) => {
      const next = !prev;
      if (next) {
        let startBeat = beatRef.current;
        if (startBeat >= songRef.current.totalBeats - 0.05) {
          startBeat = 0;
          beatRef.current = 0;
          setCurrentBeat(0);
        }
        const startSec = beatsToSec(startBeat);
        resetSchedCursors(startBeat);
        // Tiny 15ms safety lead so the very first chord triggers cleanly on the hardware clock
        localClockRef.current = { startSongSec: startSec, startCtxTime: ctx.currentTime + 0.015 };
        if (playbackModeRef.current === 'song-plus-piano' && stemPlayer.hasAnyStem()) {
          stemPlayer.play(startSec);
        }
      } else {
        audioEngine.stopAllVoices();
        stemPlayer.pause();
      }
      return next;
    });
  }, [beatsToSec, resetSchedCursors]);

  // Sample-accurate Web Audio lookahead scheduler + decoupled 60fps visual playhead
  useEffect(() => {
    if (!isPlaying) return;
    const LOOKAHEAD_SEC = 0.12;
    const SCHED_INTERVAL_MS = 25;
    let rafId = 0;

    const scheduleAhead = () => {
      const ctx = audioEngine.getContext();
      if (!ctx) return;

      const curSong = songRef.current;
      const curMix = mixRef.current;
      const mode = playbackModeRef.current;
      const tempo = tempoScaleRef.current;
      const useStemClock = mode === 'song-plus-piano' && stemPlayer.hasAnyStem();
      const nowSongSec = readCurrentSongSec(useStemClock);
      const nowBeat = secToBeat(nowSongSec, curSong);
      const safeTempo = Math.max(0.25, tempo);

      // Loop & end-of-song handling
      const lp = loopRef.current;
      if (lp.enabled && lp.endSec > lp.startSec + 0.25 && nowSongSec >= lp.endSec) {
        const loopSec = lp.startSec;
        const loopBeat = secToBeat(loopSec, curSong);
        audioEngine.stopAllVoices();
        resetSchedCursors(loopBeat);
        anchorLocalClock(loopSec);
        if (useStemClock) stemPlayer.seek(loopSec);
        beatRef.current = loopBeat;
        return;
      }
      if (nowBeat >= curSong.totalBeats) {
        beatRef.current = 0;
        setCurrentBeat(0);
        setIsPlaying(false);
        audioEngine.stopAllVoices();
        stemPlayer.pause();
        return;
      }

      const horizonSongSec = nowSongSec + LOOKAHEAD_SEC * tempo;
      const horizonBeat = secToBeat(horizonSongSec, curSong);
      const curAudioTranspose = mode === 'piano-only' ? transposeRef.current : 0;

      // Helper to convert exact song seconds or musical beats to AudioContext hardware time
      const secToAudioTime = (songSec: number): number =>
        ctx.currentTime + (songSec - nowSongSec) / safeTempo;
      const beatToAudioTime = (beat: number): number =>
        secToAudioTime(beatToSec(beat, curSong));

      // Schedule piano notes locked to exact audio seconds (0ms drift vs original.mp3)
      const notes = playbackNotesRef.current;
      let idx = nextNoteIdxRef.current;
      while (idx < notes.length) {
        const nStartSec = noteStartSec(notes[idx].note, curSong);
        if (nStartSec > horizonSongSec) break;
        const { note, effectiveSustainBeats, pedalHeld } = notes[idx++];
        const startAt = secToAudioTime(nStartSec);
        if (startAt < ctx.currentTime - 0.06) continue;
        const isMuted = note.hand === 'L' ? curMix.muteLH : curMix.muteRH;
        const vol =
          (note.hand === 'L' ? curMix.pianoLH : curMix.pianoRH) *
          (useStemClock ? 0.58 : 1.0);
        if (!isMuted && vol > 0.01) {
          const susEndFromBeats = beatToSec(note.startBeat + effectiveSustainBeats, curSong) - nStartSec;
          const rawSusSec =
            typeof note.sustainSec === 'number' && Number.isFinite(note.sustainSec) && curSong.pedalExtended
              ? Math.min(note.sustainSec, Math.max(0.02, susEndFromBeats + 0.04))
              : Math.max(0.02, susEndFromBeats);
          audioEngine.playPianoNote(
            note.pitch + curAudioTranspose,
            rawSusSec / safeTempo,
            note.velocity,
            vol,
            startAt,
            pedalHeld
          );
        }
      }
      nextNoteIdxRef.current = idx;

      // Schedule synth band pad chords (only when no real audio stem is attached & not Piano Only)
      if (mode === 'song-plus-piano' && !stemPlayer.hasAnyStem() && !curMix.muteBand && curMix.band > 0.01) {
        const chords = sortedChordsRef.current;
        let cIdx = nextChordIdxRef.current;
        while (cIdx < chords.length && chords[cIdx].startBeat <= horizonBeat) {
          const chord = chords[cIdx++];
          const chordStartSec = beatToSec(chord.startBeat, curSong);
          const chordEndSec = beatToSec(chord.startBeat + chord.durationBeats, curSong);
          const startAt = secToAudioTime(chordStartSec);
          if (startAt < ctx.currentTime - 0.08) continue;
          const rootPc = transposePc(chord.bassPc ?? chord.rootPc, curAudioTranspose);
          const pcs = getChordTonePcs(chord, curAudioTranspose);
          audioEngine.playBandPad(
            36 + rootPc,
            pcs,
            Math.max(0.15, (chordEndSec - chordStartSec) / safeTempo),
            curMix.band,
            startAt
          );
        }
        nextChordIdxRef.current = cIdx;
      }

      // Schedule metronome clicks on the exact audio clock (aligned to real beatTimes)
      const horizonMetroBeat = Math.floor(horizonBeat);
      while (lastMetroBeatRef.current < horizonMetroBeat) {
        const nextMetro = lastMetroBeatRef.current + 1;
        lastMetroBeatRef.current = nextMetro;
        if (!curMix.muteMetronome && curMix.metronome > 0.01 && nextMetro >= 0) {
          const startAt = beatToAudioTime(nextMetro);
          if (startAt >= ctx.currentTime - 0.04) {
            const isDownbeat = nextMetro % getBeatsPerBar(curSong.timeSignature) === 0;
            audioEngine.playMetronomeClick(isDownbeat, curMix.metronome, startAt);
          }
        }
      }
    };

    const schedTimer = window.setInterval(scheduleAhead, SCHED_INTERVAL_MS);
    scheduleAhead();

    const tickVisual = () => {
      const curSong = songRef.current;
      const mode = playbackModeRef.current;
      const useStemClock = mode === 'song-plus-piano' && stemPlayer.hasAnyStem();
      const nowBeat = Math.min(curSong.totalBeats, secToBeat(readCurrentSongSec(useStemClock), curSong));
      beatRef.current = nowBeat;
      setCurrentBeat(nowBeat);
      rafId = requestAnimationFrame(tickVisual);
    };

    rafId = requestAnimationFrame(tickVisual);
    return () => {
      window.clearInterval(schedTimer);
      cancelAnimationFrame(rafId);
    };
  }, [isPlaying, readCurrentSongSec, resetSchedCursors, anchorLocalClock]);

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

      if (e.code === 'Space') {
        e.preventDefault();
        togglePlay();
      } else if (e.code === 'ArrowUp') {
        e.preventDefault();
        setTranspose((t) => Math.min(6, t + 1));
      } else if (e.code === 'ArrowDown') {
        e.preventDefault();
        setTranspose((t) => Math.max(-6, t - 1));
      } else if (e.code === 'ArrowRight') {
        e.preventDefault();
        seekBeat(beatRef.current + getBeatsPerBar(songRef.current.timeSignature));
      } else if (e.code === 'ArrowLeft') {
        e.preventDefault();
        seekBeat(beatRef.current - getBeatsPerBar(songRef.current.timeSignature));
      } else if (e.key.toLowerCase() === 'l') {
        setLoopEnabled((v) => !v);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [togglePlay, seekBeat]);

  const targetKeyPc = transposePc(song.keyPc, transpose);
  const preferFlats = keyPreferFlats(targetKeyPc, song.keyMinor);

  const bounds = useMemo(
    () => resolveKeyboardBounds(keyboardRange, viewSong.notes, transpose),
    [keyboardRange, viewSong.notes, transpose]
  );
  const keyLayouts = useMemo(
    () => buildKeyLayouts(bounds.minMidi, bounds.maxMidi),
    [bounds.minMidi, bounds.maxMidi]
  );

  const fingerByNoteId = useMemo(
    () => computeSongFingerings(viewSong.notes, transpose, 60 / viewSong.bpm),
    [viewSong.notes, viewSong.bpm, transpose]
  );

  const { activeHandsByMidi, activeFingersByMidi } = useMemo(() => {
    const hands = new Map<number, Hand>();
    const fingers = new Map<number, FingerNumber>();
    for (const note of viewSong.notes) {
      if (currentBeat >= note.startBeat && currentBeat < note.startBeat + note.durationBeats) {
        const midi = note.pitch + transpose;
        hands.set(midi, note.hand);
        const f = fingerByNoteId.get(note.id);
        if (f) fingers.set(midi, f);
      }
    }
    return { activeHandsByMidi: hands, activeFingersByMidi: fingers };
  }, [viewSong.notes, currentBeat, transpose, fingerByNoteId]);

  const activeChord = useMemo(() => {
    return (
      viewSong.chords.find(
        (c) => currentBeat >= c.startBeat && currentBeat < c.startBeat + c.durationBeats
      ) ?? viewSong.chords[0]
    );
  }, [viewSong.chords, currentBeat]);

  // ---------------------------------------------------------------------------
  // Score editing (Songscription-style "change any note") + undo/redo
  // ---------------------------------------------------------------------------
  const applyNoteEdit = useCallback(
    (mutator: (notes: NoteEvent[]) => NoteEvent[]) => {
      history.commitSong(activeSongId, (s) => {
        const nextNotes = mutator(s.notes);
        return nextNotes === s.notes ? s : withNotes(s, nextNotes);
      });
      setEditedSongIds((prev) => (prev.has(activeSongId) ? prev : new Set(prev).add(activeSongId)));
    },
    [history, activeSongId]
  );

  const handleSelectNotes = useCallback((ids: string[], additive: boolean) => {
    setSelectedNoteIds((prev) => {
      if (ids.length === 0) return prev.size === 0 ? prev : new Set<string>();
      if (!additive) return new Set(ids);
      const next = new Set(prev);
      for (const id of ids) {
        if (next.has(id)) next.delete(id);
        else next.add(id);
      }
      return next;
    });
  }, []);

  const nudgeSelection = useCallback(
    (dSemitones: number, dBeats: number) => {
      if (selectedNoteIds.size === 0) return;
      applyNoteEdit((notes) => moveNotes(notes, selectedNoteIds, { dSemitones, dBeats }));
    },
    [applyNoteEdit, selectedNoteIds]
  );

  const deleteSelection = useCallback(() => {
    if (selectedNoteIds.size === 0) return;
    applyNoteEdit((notes) => deleteNotes(notes, selectedNoteIds));
    setSelectedNoteIds(new Set());
    showToast('Deleted selected notes');
  }, [applyNoteEdit, selectedNoteIds, showToast]);

  const changeSelectionHand = useCallback(
    (hand: Hand) => {
      if (selectedNoteIds.size === 0) return;
      applyNoteEdit((notes) => setHand(notes, selectedNoteIds, hand));
    },
    [applyNoteEdit, selectedNoteIds]
  );

  const resizeSelection = useCallback(
    (dBeats: number) => {
      if (selectedNoteIds.size === 0) return;
      applyNoteEdit((notes) => resizeNotes(notes, selectedNoteIds, dBeats));
    },
    [applyNoteEdit, selectedNoteIds]
  );

  const quantizeSelection = useCallback(
    (gridBeats: number) => {
      if (selectedNoteIds.size === 0) return;
      applyNoteEdit((notes) => quantizeNotes(notes, selectedNoteIds, gridBeats));
      showToast(`Quantized to 1/${Math.round(4 / Math.max(0.0625, gridBeats))} note grid`);
    },
    [applyNoteEdit, selectedNoteIds, showToast]
  );

  const selectedNotes = useMemo(
    () => viewSong.notes.filter((n) => selectedNoteIds.has(n.id)),
    [viewSong.notes, selectedNoteIds]
  );

  // Editing shortcuts: arrows = pitch/time, Delete = remove, Ctrl/Cmd+Z = undo
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      const mod = e.metaKey || e.ctrlKey;

      if (mod && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) history.redo();
        else history.undo();
        return;
      }
      if (!editMode) return;
      const step = e.shiftKey ? 0.25 : 1;
      if (selectedNoteIds.size === 0) return;
      if (e.key === 'Delete' || e.key === 'Backspace') {
        e.preventDefault();
        deleteSelection();
      } else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
        // Shift = move in time, plain = transpose by a semitone
        e.preventDefault();
        if (e.altKey) {
          nudgeSelection(0, e.key === 'ArrowUp' ? -step : step);
        } else {
          nudgeSelection(e.key === 'ArrowUp' ? 1 : -1, 0);
        }
      } else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
        e.preventDefault();
        const d = e.key === 'ArrowRight' ? (e.altKey ? 1 : 0.25) : e.altKey ? -1 : -0.25;
        nudgeSelection(0, d);
      } else if (e.key === '[' || e.key === ']') {
        e.preventDefault();
        resizeSelection(e.key === ']' ? 0.25 : -0.25);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    editMode,
    selectedNoteIds,
    deleteSelection,
    nudgeSelection,
    resizeSelection,
    history,
  ]);

  // Tony: local-only instruction parser. No fetch, no key, no cost.
  const handleTonySubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const instruction = tonyValue.trim();
    if (!instruction) return;
    const selectionIds = Array.from(selectedNoteIds);

    const plan = parseTonyLocally(instruction);
    if (!plan) {
      setTonyStatus(
        'I did not catch that. Try: “drop the left hand an octave”, “delete bar 8”, “quantize to 1/16”, “merge” or “softer”.'
      );
      return;
    }
    const result = applyTonyPlan(song, plan, selectionIds);
    if (result.applied.length === 0) {
      setTonyStatus('That had no effect on the current score — select some notes first.');
      return;
    }
    history.commitSong(activeSongId, () => result.song);
    setEditedSongIds((prev) => new Set(prev).add(activeSongId));
    setTonyStatus(plan.explanation ?? result.applied.join(' · '));
    setTonyValue('');
  };

  const runTonyExample = (instruction: string) => {
    const selectionIds = Array.from(selectedNoteIds);
    const plan = parseTonyLocally(instruction);
    if (!plan) return;
    const result = applyTonyPlan(song, plan, selectionIds);
    if (result.applied.length === 0) {
      setTonyStatus('That had no effect on the current score — select notes first, or pick another bar.');
      return;
    }
    history.commitSong(activeSongId, () => result.song);
    setEditedSongIds((prev) => new Set(prev).add(activeSongId));
    setTonyStatus(plan.explanation ?? result.applied.join(' · '));
  };

  const handleRemoveSong = (id: string) => {
    if (songs.length <= 1) return;
    setSongs((prev) => prev.filter((s) => s.id !== id));
    if (id === activeSongId) {
      const remaining = songs.filter((s) => s.id !== id);
      if (remaining.length > 0) setActiveSongId(remaining[0].id);
    }
  };

  const selectedSummary = useMemo(() => {
    if (selectedNotes.length === 0) return null;
    const pitches = [...new Set(selectedNotes.map((n) => n.pitch))].sort((a, b) => a - b);
    const hands = new Set(selectedNotes.map((n) => n.hand));
    const handLabel = hands.size === 1 ? (hands.has('L') ? 'left hand' : 'right hand') : 'both hands';
    return `${handLabel} · ${pitches.length} pitch${pitches.length === 1 ? '' : 'es'}`;
  }, [selectedNotes]);

  const handleImportGigPackOrMidi = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      if (/\.(mid|midi)$/i.test(file.name)) {
        const parsed = await parseMidiFile(file);
        setSongs((prev) => [parsed, ...prev]);
        setActiveSongId(parsed.id);
        setShowSetlist(false);
        showToast(`Loaded MIDI: ${parsed.title}`);
      } else if (/\.json$/i.test(file.name)) {
        const text = await file.text();
        const data = JSON.parse(text) as SongData;
        if (!Array.isArray(data.notes) || typeof data.bpm !== 'number') {
          throw new Error('JSON does not match IvoryPrep SongData schema.');
        }
        const imported: SongData = { ...data, id: data.id || `gig-${Date.now()}`, source: 'gig-pack' };
        setSongs((prev) => [imported, ...prev]);
        setActiveSongId(imported.id);
        setShowSetlist(false);
        showToast(`Loaded Gig Pack: ${imported.title}`);
      } else {
        throw new Error('Upload a .json Gig Pack or .mid file here.');
      }
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Failed to import file.');
    }
  };

  // Zero-cost import: one ZIP (or multi-select) from Colab -> score + audio + stems
  const handleImportBundle = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const picked = Array.from(e.target.files ?? []);
    e.target.value = '';
    if (picked.length === 0) return;
    setImportBusy(true);
    try {
      const files: File[] = [];
      for (const f of picked) {
        if (/\.zip$/i.test(f.name)) files.push(...(await readZipFiles(f)));
        else files.push(f);
      }
      if (files.length === 0) throw new Error('Nothing to import in that selection.');

      const bundle = classifyBundle(files);
      if (!bundle.score) {
        throw new Error(
          'No song .json or .mid found. Pick the Colab ZIP, or select the .json/.mid together with the audio.'
        );
      }

      let imported: SongData;
      if (/\.json$/i.test(bundle.score.name)) {
        const data = JSON.parse(await bundle.score.text()) as SongData;
        if (!Array.isArray(data.notes) || typeof data.bpm !== 'number') {
          throw new Error('That .json does not match the IvoryPrep SongData schema.');
        }
        imported = { ...data, id: data.id || `gig-${Date.now()}`, source: 'gig-pack' };
      } else {
        imported = await parseMidiFile(bundle.score);
      }

      // Load audio first so the per-song buffer is stored before the song mounts
      let bandName: string | null = null;
      if (bundle.band) {
        const info = await stemPlayer.loadStemFile('band', bundle.band);
        bandName = info.name;
        const buf = stemPlayer.getStemBuffer('band');
        if (buf) songAudioBuffersRef.current.set(imported.id, { buffer: buf, name: info.name });
      }
      let pianoName: string | null = null;
      if (bundle.piano) {
        const info = await stemPlayer.loadStemFile('piano', bundle.piano);
        pianoName = info.name;
      }

      setStemNames({ piano: pianoName, band: bandName });
      setSongs((prev) => [imported, ...prev]);
      setActiveSongId(imported.id);
      setPlaybackMode('song-plus-piano');
      setShowSetlist(false);
      const extras = [
        bandName ? 'audio' : null,
        pianoName ? 'piano stem' : null,
      ].filter(Boolean);
      showToast(
        `Imported ${imported.title}: ${imported.notes.length} notes${
          extras.length > 0 ? ` + ${extras.join(' + ')}` : ''
        }`
      );
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Failed to import that bundle.');
    } finally {
      setImportBusy(false);
    }
  };

  const handleLoadStem = async (slot: StemSlot, e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const info = await stemPlayer.loadStemFile(slot, file);
      setStemNames((prev) => ({ ...prev, [slot]: info.name }));
      setPlaybackMode('song-plus-piano');
      showToast(
        slot === 'piano'
          ? `Piano stem loaded: ${info.name}`
          : `Original song stem loaded: ${info.name}`
      );
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Failed to decode audio stem.');
    }
  };

  // Helper to apply a transcription payload returned from Modal (/transcribe or /transcribe-file)
  const applyTranscriptionPayload = async (
    payload: {
      song: SongData;
      detectedMode?: string;
      engine?: string;
      bandAudioBase64?: string;
      pianoAudioBase64?: string;
      report?: {
        mode?: string;
        engine?: string;
        sourceStem?: string;
        pianoRms?: number | null;
        noteCount?: number;
        notesPerSecond?: number;
        polyphonyRemoved?: number;
        handMoves?: number;
        maxSimultaneous?: number;
        separator?: string;
      };
    },
    sourceLabel: string
  ) => {
    if (payload.report) setTxReport(payload.report);
    const newSong: SongData = {
      ...payload.song,
      id: payload.song.id || `tx-${Date.now()}`,
      source: 'gig-pack',
    };

    if (payload.bandAudioBase64) {
      const ctx = audioEngine.ensureContext();
      const bin = Uint8Array.from(atob(payload.bandAudioBase64), (c) => c.charCodeAt(0));
      const audioBuf = await ctx.decodeAudioData(bin.buffer.slice(0));
      songAudioBuffersRef.current.set(newSong.id, {
        buffer: audioBuf,
        name: `${newSong.title}.mp3`,
      });
    }

    let pianoName: string | null = null;
    if (payload.pianoAudioBase64) {
      const ctx = audioEngine.ensureContext();
      const bin = Uint8Array.from(atob(payload.pianoAudioBase64), (c) => c.charCodeAt(0));
      const pianoBuf = await ctx.decodeAudioData(bin.buffer.slice(0));
      pianoName = `${newSong.title} (piano stem)`;
      stemPlayer.loadStemBuffer('piano', pianoBuf, pianoName);
    }

    setSongs((prev) => [newSong, ...prev]);
    setActiveSongId(newSong.id);
    setPlaybackMode('song-plus-piano');
    setShowSetlist(false);
    setStemNames((prev) => ({
      ...prev,
      piano: pianoName ?? prev.piano,
      band: payload.bandAudioBase64 ? `${newSong.title}.mp3` : prev.band,
    }));
    const modeTag = payload.detectedMode ? ` · ${payload.detectedMode.replace('_', ' ')}` : '';
    showToast(`Transcribed ${newSong.notes.length} notes${modeTag} from ${sourceLabel}!`);
  };

  const pollTranscriptionJob = async (
    apiBase: string,
    jobId: string,
    modeLabel: string,
    itemLabel: string,
    sourceLabel: string
  ) => {
    const startedAt = Date.now();
    let consecutiveNetworkErrors = 0;

    while (true) {
      const elapsedSec = Math.floor((Date.now() - startedAt) / 1000);
      const mins = Math.floor(elapsedSec / 60);
      const secs = elapsedSec % 60;
      const clock = mins > 0 ? `${mins}m ${secs}s` : `${secs}s`;
      setTxStatus(`${modeLabel} "${itemLabel}"… (${clock} elapsed)`);

      if (elapsedSec > 840) {
        throw new Error('Transcription timed out after 14 minutes.');
      }

      await new Promise((r) => window.setTimeout(r, 4000));

      let pollRes: Response;
      try {
        pollRes = await fetch(`${apiBase}/jobs/${encodeURIComponent(jobId)}`);
        consecutiveNetworkErrors = 0;
      } catch {
        consecutiveNetworkErrors += 1;
        if (consecutiveNetworkErrors >= 8) {
          throw new Error('Lost connection to Modal server while checking job status.');
        }
        continue;
      }

      if (!pollRes.ok) {
        throw new Error(`Job status check failed (HTTP ${pollRes.status}).`);
      }

      const pollData = (await pollRes.json()) as {
        status: 'running' | 'done' | 'error';
        detail?: string;
        result?: {
          song: SongData;
          detectedMode?: string;
          engine?: string;
          bandAudioBase64?: string;
          pianoAudioBase64?: string;
          report?: {
            mode?: string;
            engine?: string;
            sourceStem?: string;
            pianoRms?: number | null;
            noteCount?: number;
            notesPerSecond?: number;
            polyphonyRemoved?: number;
            handMoves?: number;
            maxSimultaneous?: number;
            separator?: string;
          };
        };
      };

      if (pollData.status === 'running') {
        continue;
      }
      if (pollData.status === 'error') {
        throw new Error(pollData.detail || 'Transcription failed on the server.');
      }
      if (pollData.status === 'done' && pollData.result) {
        await applyTranscriptionPayload(pollData.result, sourceLabel);
        break;
      }
    }
  };

  // Direct MP3 / WAV / M4A upload transcription via Modal /transcribe-file-async
  const handleTranscribeAudioFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setUploadError(null);

    const apiBase = backendUrl.trim().replace(/\/+$/, '');
    if (!apiBase || isWebpageUrl(apiBase)) {
      setShowBackendCfg(true);
      setUploadError('No usable transcription server URL. Configure it in Backend settings.');
      return;
    }

    setUploadError(null);
    setYtLoading(true);
    setTxStatus(`Uploading "${file.name}" to your server…`);
    try {
      const form = new FormData();
      form.append('file', file);
      form.append('song_type', songType);
      const startRes = await fetch(`${apiBase}/transcribe-file-async`, {
        method: 'POST',
        body: form,
      });
      if (!startRes.ok) {
        const contentType = startRes.headers.get('content-type') ?? '';
        if (contentType.includes('application/json')) {
          const errJson = (await startRes.json()) as { detail?: string; error?: string };
          const serverMsg = errJson.detail || errJson.error;
          throw new Error(
            startRes.status === 404
              ? describeBackendFailure(null, apiBase, 404)
              : serverMsg || describeBackendFailure(null, apiBase, startRes.status)
          );
        }
        throw new Error(describeBackendFailure(null, apiBase, startRes.status));
      }
      const { jobId } = (await startRes.json()) as { jobId: string };
      if (!jobId) {
        throw new Error('Server did not return a job ID.');
      }

      const modeLabel =
        songType === 'auto'
          ? 'Auto-detecting mix & transcribing'
          : songType === 'full_band'
            ? 'Blending harmonic stems & transcribing'
            : songType === 'full_mix'
              ? 'Transcribing full mix'
              : 'Transcribing solo piano';

      await pollTranscriptionJob(apiBase, jobId, modeLabel, file.name, file.name);
    } catch (err) {
      const raw = err instanceof Error ? err.message : 'Failed to transcribe audio file.';
      const msg = /^(Failed to fetch|NetworkError|Load failed)/i.test(raw) || err instanceof TypeError
        ? describeBackendFailure(err, apiBase)
        : raw;
      setUploadError(msg);
      showToast(msg);
      void checkBackendHealth();
    } finally {
      setYtLoading(false);
      setTxStatus(null);
    }
  };

  // Async YouTube transcription via Modal /transcribe-async
  const handleTranscribeYouTubeNow = async (e: React.FormEvent) => {
    e.preventDefault();
    const parsed = parseYouTubeLink(ytInput);
    if (!parsed) {
      setYtError('Paste a valid YouTube video or playlist URL.');
      return;
    }
    setYtError(null);

    const apiBase = backendUrl.trim().replace(/\/+$/, '');
    if (!apiBase) {
      setShowBackendCfg(true);
      setYtError('No transcription server is connected yet. Tap Backend below to configure or reset.');
      return;
    }

    if (isWebpageUrl(apiBase)) {
      setShowBackendCfg(true);
      setYtError('That is a webpage link, not a live API server URL. Tap Backend → Reset.');
      return;
    }

    setYtLoading(true);
    setTxStatus('Downloading the YouTube link on your server…');
    try {
      const startRes = await fetch(`${apiBase}/transcribe-async`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url: parsed.normalizedUrl, song_type: songType }),
      });
      if (!startRes.ok) {
        const contentType = startRes.headers.get('content-type') ?? '';
        if (startRes.status === 405) {
          throw new Error('This server URL rejected the request (HTTP 405). Make sure it is a live IvoryPrep API endpoint, not a webpage link.');
        }
        setBackendHealth({
          state: startRes.status === 404 ? 'http-error' : backendHealth.state,
          code: startRes.status,
          detail:
            startRes.status === 404
              ? `Nothing answering at ${hostOf(apiBase)} (404)`
              : `${hostOf(apiBase)} responded HTTP ${startRes.status}`,
          checkedAt: Date.now(),
        });
        if (contentType.includes('application/json')) {
          const errJson = (await startRes.json()) as { detail?: string; error?: string };
          const serverMsg = errJson.detail || errJson.error;
          throw new Error(
            startRes.status === 404
              ? describeBackendFailure(null, apiBase, 404)
              : serverMsg || describeBackendFailure(null, apiBase, startRes.status)
          );
        }
        throw new Error(describeBackendFailure(null, apiBase, startRes.status));
      }
      const { jobId } = (await startRes.json()) as { jobId: string };
      if (!jobId) {
        throw new Error('Server did not return a job ID.');
      }

      const modeLabel =
        songType === 'auto'
          ? 'Fetching YouTube & auto-transcribing'
          : songType === 'full_band'
            ? 'Fetching YouTube & blending stems'
            : songType === 'full_mix'
              ? 'Fetching YouTube & transcribing full mix'
              : 'Fetching YouTube & transcribing solo piano';

      await pollTranscriptionJob(apiBase, jobId, modeLabel, parsed.refId, 'YouTube');
      setYtInput('');
    } catch (err) {
      const raw = err instanceof Error ? err.message : String(err);
      const msg = raw.includes('<html')
        ? 'Invalid server response (received a webpage instead of JSON API).'
        : /^(Failed to fetch|NetworkError|Load failed)/i.test(raw) || err instanceof TypeError
          ? describeBackendFailure(err, apiBase)
          : raw;
      setYtError(msg);
      void checkBackendHealth();
    } finally {
      setYtLoading(false);
      setTxStatus(null);
    }
  };

  const handleCopyForColab = async () => {
    if (!parsedYt) return;
    try {
      await navigator.clipboard.writeText(parsedYt.normalizedUrl);
      showToast('Copied YouTube URL — paste into YOUTUBE_URL in Colab!');
    } catch {
      showToast('Copy failed — copy the link manually.');
    }
  };

  const currentBar = Math.floor(currentBeat / getBeatsPerBar(song.timeSignature)) + 1;
  const totalBars = Math.max(1, Math.ceil(song.totalBeats / getBeatsPerBar(song.timeSignature)));
  const hasRealStems = stemNames.piano !== null || stemNames.band !== null;

  return (
    <div className="app-shell">
      {/* Left rail: song library (Songscription-style) */}
      <SongLibraryRail
        songs={songs}
        activeSongId={activeSongId}
        onSelect={(id) => {
          setActiveSongId(id);
          setShowSetlist(false);
        }}
        onNewImport={() => setShowSetlist(true)}
        onRemove={handleRemoveSong}
        hasAudio={(id) => songAudioBuffersRef.current.has(id)}
        hasEdit={(id) => editedSongIds.has(id)}
      />

      {/* Top Bar */}
      <header className="top-bar">
        <div className="brand-group">
          <button
            type="button"
            className="icon-btn highlight-btn"
            onClick={() => setShowSetlist(true)}
            title="Upload MP3/WAV, Paste YouTube Link, or Switch Songs"
          >
            <ListMusic size={18} />
          </button>
          <div className="brand-title">
            <span className="brand-badge">
              <Music2 size={14} /> IvoryPrep
            </span>
            <span className="song-title">{song.title}</span>
          </div>
        </div>

        {/* Songscription.ai-style Playback Mode Switch */}
        <div className="playback-mode-toggle" role="group" aria-label="Playback Mode">
          <button
            type="button"
            className={`mode-btn ${playbackMode === 'piano-only' ? 'active' : ''}`}
            onClick={() => setPlaybackMode('piano-only')}
            title="Hear only the raw transcribed piano notes"
          >
            <Piano size={13} /> Piano Only
          </button>
          <button
            type="button"
            className={`mode-btn ${playbackMode === 'song-plus-piano' ? 'active' : ''}`}
            onClick={() => setPlaybackMode('song-plus-piano')}
            title="Play transcribed piano with the original song (song stays in original key; transpose is visual-only)"
          >
            <Headphones size={13} /> Song + Piano
          </button>
        </div>

        {/* Live Chord Readout */}
        {activeChord && (
          <div className="chord-readout">
            <span className="chord-symbol">
              {formatChordSymbol(activeChord, transpose, targetKeyPc, song.keyMinor)}
            </span>
            <div className="chord-chips">
              {getChordTonePcs(activeChord, transpose).map((pc, i) => (
                <span key={`${pc}-${i}`} className="tone-chip">
                  {formatPitchClass(pc, preferFlats)}
                </span>
              ))}
            </div>
          </div>
        )}

        {/* View Mode Switch + Mixer */}
        <div className="top-actions">
          <div className="segmented" role="tablist" aria-label="View Mode">
            {(['split', 'sheet', 'roll'] as const).map((m) => (
              <button
                key={m}
                type="button"
                className={`seg-btn ${viewMode === m ? 'active' : ''}`}
                onClick={() => setViewMode(m)}
              >
                {m === 'split' ? 'Split' : m === 'sheet' ? 'Sheet' : 'Roll'}
              </button>
            ))}
          </div>
          <button
            type="button"
            className={`icon-btn ${showMixer ? 'active-btn' : ''}`}
            onClick={() => setShowMixer((v) => !v)}
            title="Stem Mixer & MP3 Stems"
          >
            <SlidersHorizontal size={18} />
            {hasRealStems && <span className="dot-indicator" />}
          </button>
        </div>
      </header>

      {/* Main Practice Stage */}
      <main className="stage">
        {(viewMode === 'split' || viewMode === 'sheet') && (
          <section className={`sheet-pane ${viewMode === 'sheet' ? 'full' : ''}`}>
            <SheetMusicView
              song={viewSong}
              currentBeat={currentBeat}
              transposeSemitones={transpose}
              loopEnabled={loopEnabled}
              loopStartBeat={secToBeat(loopStartSec, viewSong)}
              loopEndBeat={secToBeat(loopEndSec, viewSong)}
              muteLH={mix.muteLH}
              muteRH={mix.muteRH}
              onSeekBeat={seekBeat}
              selectedNoteIds={selectedNoteIds}
              onSelectNotes={handleSelectNotes}
            />
          </section>
        )}

        {(viewMode === 'split' || viewMode === 'roll') && (
          <section className={`roll-pane ${viewMode === 'roll' ? 'full' : ''}`}>
            <PianoRollCanvas
              song={viewSong}
              currentBeat={currentBeat}
              transposeSemitones={transpose}
              keyLayouts={keyLayouts}
              muteLH={mix.muteLH}
              muteRH={mix.muteRH}
              fingerByNoteId={fingerByNoteId}
              showFingerings={showFingerings}
              onScrubBeat={seekBeat}
              editMode={editMode}
              selectedNoteIds={selectedNoteIds}
              onSelectNotes={handleSelectNotes}
              onNudgeSelection={nudgeSelection}
            />
          </section>
        )}

        {/* Interactive Keyboard */}
        <section className="piano-pane">
          <DigitalPiano
            keyLayouts={keyLayouts}
            activeHandsByMidi={activeHandsByMidi}
            activeFingersByMidi={activeFingersByMidi}
            showFingerings={showFingerings}
            preferFlats={preferFlats}
            onPressKey={(midi) => audioEngine.playPianoNote(midi, 0.7, 96, 0.85)}
          />
        </section>
      </main>

      {/* Transport & Controls Footer */}
      <footer className="transport-bar">
        <div className="transport-left">
          <button
            type="button"
            className="icon-btn"
            onClick={() => seekBeat(currentBeat - getBeatsPerBar(song.timeSignature))}
            title="Previous bar (←)"
          >
            <ChevronLeft size={18} />
          </button>
          <button
            type="button"
            className="play-btn"
            onClick={togglePlay}
            title="Play / Pause (Space)"
          >
            {isPlaying ? <Pause size={18} /> : <Play size={18} />}
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={() => seekBeat(currentBeat + getBeatsPerBar(song.timeSignature))}
            title="Next bar (→)"
          >
            <ChevronRight size={18} />
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={() => seekBeat(0)}
            title="Restart"
          >
            <RotateCcw size={16} />
          </button>
          <span className="bar-counter">
            Bar <strong>{currentBar}</strong>/{totalBars}
          </span>
        </div>

        {/* Transpose Control */}
        <div className="control-pill">
          <span className="pill-label">Key</span>
          <button
            type="button"
            className="mini-btn"
            onClick={() => setTranspose((t) => Math.max(-6, t - 1))}
            title="Transpose down (↓)"
          >
            <Minus size={14} />
          </button>
          <select
            className="key-select"
            value={targetKeyPc}
            onChange={(e) => {
              const target = Number(e.target.value);
              let diff = target - song.keyPc;
              while (diff > 6) diff -= 12;
              while (diff < -6) diff += 12;
              setTranspose(diff);
            }}
          >
            {ALL_KEY_PCS.map((pc) => (
              <option key={pc} value={pc}>
                {formatKeyName(pc, song.keyMinor)}
              </option>
            ))}
          </select>
          <button
            type="button"
            className="mini-btn"
            onClick={() => setTranspose((t) => Math.min(6, t + 1))}
            title="Transpose up (↑)"
          >
            <Plus size={14} />
          </button>
          {transpose !== 0 && (
            <span
              className="semitone-tag"
              title={
                playbackMode === 'song-plus-piano'
                  ? 'Visual transpose only — song audio stays in original key'
                  : 'Piano sound and visuals transposed'
              }
            >
              {transpose > 0 ? `+${transpose}` : transpose}
              {playbackMode === 'song-plus-piano' ? ' vis' : ''}
            </span>
          )}
        </div>

        {/* Tempo Control */}
        <div className="control-pill tempo-pill">
          <span className="pill-label">
            {viewSong.timeSignature[1] === 8 && viewSong.timeSignature[0] % 3 === 0 ? '♩. ' : ''}
            {Math.round(viewSong.bpm * tempoScale)} BPM
            {tempoOctave !== 1 && <em className="pill-sub">{tempoOctave === 0.5 ? '½×' : '2×'}</em>}
          </span>
          <input
            type="range"
            min={0.4}
            max={1.4}
            step={0.05}
            value={tempoScale}
            onChange={(e) => setTempoScale(Number(e.target.value))}
          />
          <span className="speed-val">{Math.round(tempoScale * 100)}%</span>
        </div>

        {/* Loop + Fingering + Keyboard Size */}
        <div className="transport-right">
          <button
            type="button"
            className={`pill-toggle ${showFingerings ? 'active' : ''}`}
            aria-pressed={showFingerings}
            onClick={() => setShowFingerings((v) => !v)}
            title="Show/hide piano finger numbers (1=thumb .. 5=pinky) on note roll & keys"
          >
            1–5
          </button>
          <button
            type="button"
            className={`pill-toggle ${loopEnabled ? 'active' : ''}`}
            onClick={() => setLoopEnabled((v) => !v)}
            title="Toggle A-B Loop (L)"
          >
            <Repeat size={14} /> A-B
          </button>
          {loopEnabled && (
            <div className="loop-inputs">
              <button
                type="button"
                className="mini-btn"
                onClick={() => setLoopStartSec(beatToSec(currentBeat, viewSong))}
              >
                Set A
              </button>
              <button
                type="button"
                className="mini-btn"
                onClick={() => {
                  const endSec = beatToSec(Math.ceil(currentBeat), viewSong);
                  const minSec = loopStartSec + Math.max(0.3, 60 / Math.max(1, viewSong.bpm));
                  setLoopEndSec(Math.max(minSec, endSec));
                }}
              >
                Set B
              </button>
            </div>
          )}
          <div className="key-range-group" title="Keyboard range">
            {(['fit', '49', '61', '88'] as const).map((r) => (
              <button
                key={r}
                type="button"
                className={`range-btn ${keyboardRange === r ? 'active' : ''}`}
                onClick={() => setKeyboardRange(r)}
              >
                {r === 'fit' ? 'Fit' : r}
              </button>
            ))}
          </div>
        </div>
      </footer>

      {/* Right inspector: arrangement, editing, Tony, tempo & meter */}
      <ScoreInspector
        arrangement={arrangement}
        onArrangement={(next) => {
          setArrangement(next);
          setSelectedNoteIds(new Set());
        }}
        arrangeLevel={arrangeLevel}
        onArrangeLevel={setArrangeLevel}
        rawNoteCount={song.notes.length}
        arrangedNoteCount={Math.max(0, viewSong.notes.length)}
        editMode={editMode}
        onEditMode={(next) => {
          setEditMode(next);
          if (next) setArrangement('raw');
          if (!next) setSelectedNoteIds(new Set());
        }}
        selectedCount={selectedNoteIds.size}
        selectedSummary={selectedSummary}
        onNudge={nudgeSelection}
        onResize={resizeSelection}
        onHand={changeSelectionHand}
        onQuantize={quantizeSelection}
        onDeleteSelection={deleteSelection}
        canUndo={history.canUndo}
        canRedo={history.canRedo}
        onUndo={history.undo}
        onRedo={history.redo}
        tempoOctave={tempoOctave}
        onTempoOctave={setTempoOctave}
        meterOverride={meterOverride}
        onMeter={setMeterOverride}
        detectedBpm={song.bpm}
        effectiveBpm={viewSong.bpm}
        timeSignature={viewSong.timeSignature}
        barCount={Math.max(1, Math.ceil(viewSong.totalBeats / getBeatsPerBar(viewSong.timeSignature)))}
        tonyValue={tonyValue}
        onTonyValue={setTonyValue}
        onTonySubmit={handleTonySubmit}
        onTonyExample={runTonyExample}
        tonyStatus={tonyStatus}
      />

      {/* Stem Mixer Popover */}
      {showMixer && (
        <aside className="mixer-panel">
          <div className="panel-head">
            <span>Stem Mixer</span>
            <button type="button" className="icon-btn" onClick={() => setShowMixer(false)}>
              <X size={16} />
            </button>
          </div>

          <div className="mixer-section-title">Playback Mode</div>
          <div className="playback-mode-toggle full-w">
            <button
              type="button"
              className={`mode-btn ${playbackMode === 'piano-only' ? 'active' : ''}`}
              onClick={() => setPlaybackMode('piano-only')}
            >
              <Piano size={13} /> Piano Only
            </button>
            <button
              type="button"
              className={`mode-btn ${playbackMode === 'song-plus-piano' ? 'active' : ''}`}
              onClick={() => setPlaybackMode('song-plus-piano')}
            >
              <Headphones size={13} /> Song + Piano
            </button>
          </div>

          <div className="mixer-section-title">Transcribed Piano Voices</div>
          <MixerRow
            label="Piano RH (Teal)"
            color="#14b8a6"
            value={mix.pianoRH}
            muted={mix.muteRH}
            onChange={(v) => setMix((m) => ({ ...m, pianoRH: v }))}
            onToggleMute={() => setMix((m) => ({ ...m, muteRH: !m.muteRH }))}
          />
          <MixerRow
            label="Piano LH (Amber)"
            color="#f59e0b"
            value={mix.pianoLH}
            muted={mix.muteLH}
            onChange={(v) => setMix((m) => ({ ...m, pianoLH: v }))}
            onToggleMute={() => setMix((m) => ({ ...m, muteLH: !m.muteLH }))}
          />
          <MixerRow
            label="Synth Band Backing"
            color="#818cf8"
            value={mix.band}
            muted={effectiveMuteSynthBand}
            onChange={(v) => setMix((m) => ({ ...m, band: v }))}
            onToggleMute={() => setMix((m) => ({ ...m, muteBand: !m.muteBand }))}
          />
          <MixerRow
            label="Metronome"
            color="#94a3b8"
            value={mix.metronome}
            muted={mix.muteMetronome}
            onChange={(v) => setMix((m) => ({ ...m, metronome: v }))}
            onToggleMute={() => setMix((m) => ({ ...m, muteMetronome: !m.muteMetronome }))}
          />

          <div className="mixer-section-title">Original Song / Stems (Pitch-Shifted)</div>
          <div className="stem-upload-row">
            <label className="upload-chip">
              <FileAudio size={14} />
              {stemNames.band ? stemNames.band : 'Attach Original MP3 / Band Stem'}
              <input type="file" accept="audio/*" hidden onChange={(e) => handleLoadStem('band', e)} />
            </label>
            <label className="upload-chip">
              <FileAudio size={14} />
              {stemNames.piano ? stemNames.piano : 'Attach isolated_piano.mp3'}
              <input type="file" accept="audio/*" hidden onChange={(e) => handleLoadStem('piano', e)} />
            </label>
          </div>
          <MixerRow
            label="Original Song / Band Stem"
            color="#a78bfa"
            value={mix.stemBand}
            muted={effectiveMuteStemBand}
            onChange={(v) => setMix((m) => ({ ...m, stemBand: v }))}
            onToggleMute={() => setMix((m) => ({ ...m, muteStemBand: !m.muteStemBand }))}
          />
          <MixerRow
            label="Isolated Piano Stem"
            color="#2dd4bf"
            value={mix.stemPiano}
            muted={effectiveMuteStemPiano}
            onChange={(v) => setMix((m) => ({ ...m, stemPiano: v }))}
            onToggleMute={() => setMix((m) => ({ ...m, muteStemPiano: !m.muteStemPiano }))}
          />
          <p className="mixer-note">
            In <strong>Song + Piano</strong> mode, transpose changes only the visual keys, falling notes, and chords while keeping the song audio in its original key. Switch to <strong>Piano Only</strong> to hear the grand piano transposed too.
          </p>
        </aside>
      )}

      {/* Setlist + Upload Audio Transcribe + YouTube Drawer */}
      {showSetlist && (
        <div className="drawer-backdrop" onClick={() => setShowSetlist(false)}>
          <aside className="setlist-drawer" onClick={(e) => e.stopPropagation()}>
            <div className="panel-head">
              <span>Transcribe & Setlist</span>
              <button type="button" className="icon-btn" onClick={() => setShowSetlist(false)}>
                <X size={18} />
              </button>
            </div>

            {/* Zero-cost path: everything comes from the free Colab notebook */}
            <div className="drawer-section-title">Import from Colab (free)</div>
            <label className={`import-dropzone primary ${importBusy ? 'busy' : ''}`}>
              {importBusy ? <Loader2 size={18} className="spin" /> : <Upload size={18} />}
              <div>
                <strong>{importBusy ? 'Unpacking…' : 'Drop the Colab ZIP (or pick files)'}</strong>
                <span>
                  One drop loads score + original audio + piano stem. No server, no key, no cost —
                  works offline once imported.
                </span>
              </div>
              <input
                type="file"
                accept=".zip,.json,.mid,.midi,audio/*,.mp3,.wav,.m4a,.flac,.ogg"
                multiple
                hidden
                disabled={importBusy}
                onChange={handleImportBundle}
              />
            </label>
            <div className="bundle-hint-row">
              <a
                className="copy-btn"
                href={COLAB_URL}
                target="_blank"
                rel="noreferrer"
              >
                <ExternalLink size={12} /> Open the free Colab notebook
              </a>
              <span className="bundle-hint">
                In Colab: run the pipeline, then download the output folder as a ZIP.
              </span>
            </div>

            {/* Individual files, or attach audio to an already loaded score */}
            {/* Tony is also available here so it works on phones, where the
                inspector column is hidden. Same local engine, same undo history. */}
            <div className="drawer-section-title">
              <Sparkles size={15} /> Ask Tony (offline edits)
            </div>
            <form className="tony-form drawer" onSubmit={handleTonySubmit}>
              <input
                className="tony-input"
                value={tonyValue}
                onChange={(e) => setTonyValue(e.target.value)}
                placeholder={
                  selectedNoteIds.size > 0
                    ? `${selectedNoteIds.size} notes selected — tell Tony what to change`
                    : 'e.g. "remove grace notes" or "drop the left hand an octave"'
                }
                aria-label="Describe the score edit you want"
              />
              <button type="submit" className="mini-btn accent" disabled={!tonyValue.trim()}>
                Apply
              </button>
            </form>
            <div className="tony-chips">
              {TONY_EXAMPLES.map((ex) => (
                <button key={ex} type="button" className="tony-chip" onClick={() => runTonyExample(ex)}>
                  {ex}
                </button>
              ))}
            </div>
            {tonyStatus && <p className="inspector-hint tony-status">{tonyStatus}</p>}

            <div className="drawer-section-title">…or load files one by one</div>
            <label className="import-dropzone">
              <Upload size={16} />
              <div>
                <strong>1. Import Song (.json or .mid)</strong>
                <span>From Colab ZIP or any accurate MIDI file</span>
              </div>
              <input type="file" accept=".json,.mid,.midi" hidden onChange={handleImportGigPackOrMidi} />
            </label>
            <label className="import-dropzone">
              <FileAudio size={16} />
              <div>
                <strong>2. Attach original.mp3 (backing only)</strong>
                <span>{stemNames.band ? `Attached: ${stemNames.band}` : 'Plays synced with transpose (-6 to +6 st)'}</span>
              </div>
              <input type="file" accept="audio/*,.mp3,.wav,.m4a" hidden onChange={(e) => handleLoadStem('band', e)} />
            </label>

            {/* Optional live server (YouTube links, direct upload). Collapsed by
                default so the zero-cost import path is front and centre. */}
            <button
              type="button"
              className={`server-toggle ${showServerTools ? 'open' : ''}`}
              onClick={() => setShowServerTools((v) => !v)}
            >
              <Settings2 size={13} />
              <span>Advanced: live server transcription (optional, paid)</span>
              <ChevronRight size={14} className={`server-caret ${showServerTools ? 'open' : ''}`} />
            </button>
            {showServerTools && (
              <>
                <div className="server-setup-hint">
                  <strong>Use your free Colab notebook as the backend</strong>
                  <ol>
                    <li>Open the notebook and run <em>section 7 — Live API tunnel</em>.</li>
                    <li>Copy the <code>https://….trycloudflare.com</code> URL it prints.</li>
                    <li>Paste it into <em>Server URL</em> below, then upload an MP3 here —
                      it transcribes on the free T4 GPU, nothing is billed.</li>
                  </ol>
                  <a className="copy-btn" href={COLAB_URL} target="_blank" rel="noreferrer">
                    <ExternalLink size={12} /> Open the notebook (section 7)
                  </a>
                  <p className="server-setup-note">
                    Have a gaming PC? <a href={LOCAL_PC_GUIDE_URL} target="_blank" rel="noreferrer">
                      Run the same backend on your own GPU
                    </a> — no session limits, and the URL is yours. Either way the address
                    changes between runs, so re-paste it when the server restarts.
                  </p>
                </div>
            {/* 1. Audio Source Type */}
            <div className="segmented" style={{ marginBottom: 8, width: '100%' }} role="group" aria-label="Audio Source Type">
              <button
                type="button"
                className={`seg-btn ${songType === 'auto' ? 'active' : ''}`}
                style={{ flex: 1 }}
                onClick={() => setSongType('auto')}
              >
                Auto
              </button>
              <button
                type="button"
                className={`seg-btn ${songType === 'full_band' ? 'active' : ''}`}
                style={{ flex: 1 }}
                onClick={() => setSongType('full_band')}
              >
                Full Band
              </button>
              <button
                type="button"
                className={`seg-btn ${songType === 'full_mix' ? 'active' : ''}`}
                style={{ flex: 1 }}
                onClick={() => setSongType('full_mix')}
              >
                Full Mix
              </button>
              <button
                type="button"
                className={`seg-btn ${songType === 'solo_piano' ? 'active' : ''}`}
                style={{ flex: 1 }}
                onClick={() => setSongType('solo_piano')}
              >
                Solo Piano
              </button>
            </div>

            {/* 2. Direct MP3 / WAV / M4A Transcription via Modal Transkun V2 Aug */}
            {backendHealth.state === 'ok' && (
              <div className="server-connected-note">
                Connected to your GPU backend
                {backendHealth.version ? ` (v${backendHealth.version})` : ''} — upload an MP3 and it
                comes back as sheet music with the backing track attached.
              </div>
            )}

            {txReport ? (
              <div className="tx-report">
                <strong>Last transcription</strong>
                <span>
                  {txReport.mode ? txReport.mode.replace('_', ' ') : 'mode unknown'}
                  {txReport.separator && txReport.separator !== 'none' ? ` · ${txReport.separator}` : ''}
                  {txReport.sourceStem ? ` · ${txReport.sourceStem}` : ''}
                  {typeof txReport.pianoRms === 'number' ? ` (RMS ${txReport.pianoRms})` : ''}
                </span>
                <span>
                  {txReport.noteCount ?? '—'} notes
                  {typeof txReport.notesPerSecond === 'number' ? ` · ${txReport.notesPerSecond}/s` : ''}
                  {txReport.polyphonyRemoved ? ` · removed ${txReport.polyphonyRemoved} impossible stack notes` : ''}
                  {txReport.handMoves ? ` · ${txReport.handMoves} hand moves` : ''}
                </span>
                {typeof txReport.maxSimultaneous === 'number' && txReport.maxSimultaneous > 6 ? (
                  <span className="tx-report-warn">
                    Still {txReport.maxSimultaneous} notes at once somewhere — that is model bleed, not
                    something a hand can play. A piano-only recording or the Transkun engine will be cleaner.
                  </span>
                ) : null}
              </div>
            ) : null}

            {uploadError ? (
              <div className="yt-error upload-error">
                {uploadError}
                <button type="button" className="mini-btn" onClick={() => setUploadError(null)}>
                  Dismiss
                </button>
              </div>
            ) : null}

            <label className="upload-hero-btn" style={{ cursor: ytLoading ? 'wait' : 'pointer' }}>
              <FileAudio size={20} />
              <div>
                <strong>{ytLoading ? 'Transcribing…' : 'Upload MP3 / Audio to Transcribe'}</strong>
                <span>
                  {songType === 'auto'
                    ? 'Auto-detects solo piano vs full band, then runs BS-RoFormer + de-reverb + Transkun V2 + PM2S on your GPU backend.'
                    : songType === 'full_band'
                      ? 'Removes drums/vocals, blends harmonic stems, and cross-checks weak notes against piano.wav.'
                      : songType === 'full_mix'
                        ? 'Transcribes the entire song directly with zero stem cuts (fastest; catches every chord section).'
                        : '44.1kHz normalized solo piano with gentle leveling to keep inner voicings & cluster chords.'}
                </span>
              </div>
              <input
                ref={uploadAudioInputRef}
                type="file"
                accept="audio/*,.mp3,.wav,.m4a,.ogg,.flac"
                hidden
                disabled={ytLoading}
                onChange={handleTranscribeAudioFile}
              />
            </label>

            {txStatus && (
              <div className="tx-progress-card">
                <div className="tx-progress-top">
                  <Loader2 size={14} className="spin" />
                  <span>{txStatus}</span>
                </div>
              </div>
            )}

            {/* 3. Optional YouTube Link via Live Colab Backend */}
            <div className="drawer-section-title">
              <PlaySquare size={15} /> YouTube Link
              <button
                type="button"
                className="cfg-toggle-btn"
                onClick={() => setShowBackendCfg((v) => !v)}
                title="Configure Live Transcription Server URL"
              >
                <Settings2 size={12} /> {backendUrl && !backendUrl.includes('colab.research') && !backendUrl.includes('github.com') ? 'Server Set' : 'Backend'}
              </button>
            </div>

            {/* Live backend health: a stopped/undeployed Modal app is the #1
                cause of "HTTP 404" and "Failed to fetch" here, so say it plainly. */}
            <div className={`backend-status ${backendHealth.state}`}>
              <span className="backend-status-dot" />
              <span className="backend-status-text">
                {backendHealth.state === 'checking'
                  ? 'Checking transcription server…'
                  : backendHealth.state === 'ok'
                    ? `Transcription server online${backendHealth.version ? ` · v${backendHealth.version}` : ''}`
                    : backendHealth.state === 'http-error'
                      ? `${backendHealth.detail ?? 'Server error'} — redeploy needed`
                      : backendHealth.state === 'unreachable'
                        ? (backendHealth.detail ?? 'Cannot reach the transcription server')
                        : 'Transcription server not checked yet'}
              </span>
              <button
                type="button"
                className="mini-btn"
                onClick={() => void checkBackendHealth()}
                disabled={backendHealth.state === 'checking'}
              >
                Recheck
              </button>
            </div>
            {backendHealth.state === 'http-error' || backendHealth.state === 'unreachable' ? (
              <>
                <div className="backend-fix-row">
                  {backendUrl ? (
                    <button
                      type="button"
                      className="copy-btn"
                      onClick={() => {
                        setBackendUrl('');
                        setBackendHealth({ state: 'idle' });
                        showToast('Cleared the dead server URL.');
                      }}
                    >
                      <Trash2 size={12} /> Forget URL
                    </button>
                  ) : null}
                  <a className="copy-btn" href={COLAB_URL} target="_blank" rel="noreferrer">
                    <ExternalLink size={12} /> Open Colab
                  </a>
                  <a className="copy-btn" href={LOCAL_PC_GUIDE_URL} target="_blank" rel="noreferrer">
                    <ExternalLink size={12} /> Run on your PC
                  </a>
                </div>
                <p className="yt-hint-text">
                  The URL above is what the phone is calling. A Colab tunnel or a PC server both
                  change their address between runs — paste the current one, or tap Forget.
                </p>
              </>
            ) : null}

            {backendHealth.state === 'ok' ? (
              backendInfo.youtube && !backendInfo.youtube.ytdlp ? (
                <div className="yt-cloud-note">
                  This server has no <code>yt-dlp</code>, so links cannot be fetched. Install it with
                  {' '}<code>pip install &quot;yt-dlp[default]&quot;</code> and restart, or upload the MP3 above.
                </div>
              ) : backendInfo.youtube && !backendInfo.youtube.jsRuntime ? (
                <div className="yt-cloud-note">
                  Links will fail until a JavaScript runtime is available: run
                  {' '}<code>pip install &quot;yt-dlp[deno]&quot;</code> or install Node.js 22+, then restart the
                  server. Uploading the MP3 works right now.
                </div>
              ) : (
                <div className="yt-cloud-note ok">
                  Paste any YouTube link (video, <code>youtu.be</code> or Shorts) — this server downloads the
                  audio and transcribes it. Nothing leaves your PC.
                </div>
              )
            ) : isDefaultModalBackend ? (
              <div className="yt-cloud-note">
                Yt links need a live server. Upload an MP3 above, or connect the Colab tunnel / your PC
                backend in Advanced.
              </div>
            ) : null}

            <form className="yt-form" onSubmit={handleTranscribeYouTubeNow}>
              <input
                type="url"
                placeholder="https://youtube.com/watch?v=... or playlist URL"
                value={ytInput}
                onChange={(e) => {
                  setYtInput(e.target.value);
                  if (ytError) setYtError(null);
                }}
              />
              <button type="submit" className="yt-add-btn" disabled={ytLoading}>
                {ytLoading ? <Loader2 size={14} className="spin" /> : 'Transcribe'}
              </button>
            </form>
            {ytError && (
              <div className="yt-error">
                <div>{ytError}</div>
                {/bot verification|blocked/i.test(ytError) && (
                  <button
                    type="button"
                    className="yt-upload-fallback-btn"
                    disabled={ytLoading}
                    onClick={() => uploadAudioInputRef.current?.click()}
                  >
                    <FileAudio size={13} /> Upload MP3 / M4A Instead
                  </button>
                )}
              </div>
            )}

            {parsedYt && (
              <div className="yt-preview-card">
                {parsedYt.kind === 'video' && (
                  <img
                    className="yt-thumb"
                    src={`https://i.ytimg.com/vi/${parsedYt.refId}/mqdefault.jpg`}
                    alt="YouTube video preview"
                  />
                )}
                <div className="yt-preview-actions">
                  <button type="button" className="copy-btn" onClick={handleCopyForColab}>
                    <Copy size={12} /> Copy URL for Colab
                  </button>
                  <a
                    href="https://colab.research.google.com/github/towntreasuregroceries/ivoryprep/blob/main/IvoryPrep_0Bob_Pipeline.ipynb"
                    target="_blank"
                    rel="noreferrer"
                    className="copy-btn"
                  >
                    <ExternalLink size={12} /> Open Colab
                  </a>
                </div>
              </div>
            )}

            {showBackendCfg && (
              <div className="backend-cfg-box">
                <label className="backend-label">
                  Live Transcription API URL
                </label>
                <div style={{ display: 'flex', gap: 6 }}>
                  <input
                    type="url"
                    className="backend-input"
                    placeholder={DEFAULT_BACKEND_URL}
                    value={backendUrl}
                    onChange={(e) => {
                      setBackendUrl(e.target.value);
                      if (ytError) setYtError(null);
                    }}
                  />
                  {backendUrl !== DEFAULT_BACKEND_URL && (
                    <button
                      type="button"
                      className="copy-btn"
                      onClick={() => {
                        setBackendUrl(DEFAULT_BACKEND_URL);
                        setYtError(null);
                        showToast('Reset to permanent Modal server URL.');
                      }}
                    >
                      Reset
                    </button>
                  )}
                </div>
                <p className="yt-hint-text">
                  Must be a live API endpoint (not a <code>colab.research.google.com</code> webpage link).
                </p>
              </div>
            )}

              </>
            )}

            <div className="drawer-section-title">Songs</div>
            <div className="song-list">
              {songs.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  className={`song-card ${s.id === activeSongId ? 'active' : ''}`}
                  onClick={() => {
                    setActiveSongId(s.id);
                    setShowSetlist(false);
                  }}
                >
                  <div className="song-card-title">{s.title}</div>
                  <div className="song-card-meta">
                    {formatKeyName(s.keyPc, s.keyMinor)} · {s.bpm} BPM · {s.notes.length} notes
                    {songAudioBuffersRef.current.has(s.id) ? ' · 🎧 Audio synced' : ''}
                  </div>
                </button>
              ))}
            </div>
          </aside>
        </div>
      )}

      {statusToast && <div className="toast">{statusToast}</div>}
    </div>
  );
}

interface MixerRowProps {
  label: string;
  color: string;
  value: number;
  muted: boolean;
  onChange: (val: number) => void;
  onToggleMute: () => void;
}

const MixerRow: React.FC<MixerRowProps> = ({
  label,
  color,
  value,
  muted,
  onChange,
  onToggleMute,
}) => (
  <div className="mixer-row">
    <button
      type="button"
      className={`mute-btn ${muted ? 'muted' : ''}`}
      onClick={onToggleMute}
      title={muted ? `Unmute ${label}` : `Mute ${label}`}
    >
      {muted ? <VolumeX size={14} /> : <Volume2 size={14} />}
    </button>
    <div className="mixer-meta">
      <div className="mixer-label-line">
        <span className="color-dot" style={{ backgroundColor: color }} />
        <span>{label}</span>
        <span className="mixer-pct">{muted ? 'M' : `${Math.round(value * 100)}%`}</span>
      </div>
      <input
        type="range"
        min={0}
        max={1}
        step={0.02}
        value={muted ? 0 : value}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </div>
  </div>
);

export default App;
