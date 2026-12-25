import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Copy,
  FileAudio,
  ListMusic,
  Minus,
  Music2,
  Pause,
  Play,
  Plus,
  Repeat,
  RotateCcw,
  SlidersHorizontal,
  Trash2,
  Upload,
  Volume2,
  VolumeX,
  X,
  PlaySquare,
} from 'lucide-react';
import { DEMO_REPERTOIRE } from './data/repertoire';
import type { Hand, KeyboardRange, SongData, StemMix, ViewMode } from './types/music';
import { audioEngine } from './music/audioEngine';
import { stemPlayer, type StemSlot } from './music/stemAudioPlayer';
import { parseMidiFile } from './music/midiParser';
import {
  ALL_KEY_PCS,
  formatChordSymbol,
  formatKeyName,
  formatPitchClass,
  getChordTonePcs,
  keyPreferFlats,
  transposePc,
} from './music/theory';
import { buildKeyLayouts, resolveKeyboardBounds } from './music/pianoLayout';
import { SheetMusicView } from './components/SheetMusicView';
import { PianoRollCanvas } from './components/PianoRollCanvas';
import { DigitalPiano } from './components/DigitalPiano';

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

interface QueuedYouTubeItem {
  id: string;
  url: string;
  kind: 'video' | 'playlist';
  refId: string;
  addedAt: string;
}

const YT_QUEUE_KEY = 'ivoryprep_yt_queue_v1';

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

export function App() {
  const [songs, setSongs] = useState<SongData[]>(DEMO_REPERTOIRE);
  const [activeSongId, setActiveSongId] = useState<string>(DEMO_REPERTOIRE[0].id);
  const song = useMemo(
    () => songs.find((s) => s.id === activeSongId) ?? songs[0],
    [songs, activeSongId]
  );

  const [isPlaying, setIsPlaying] = useState(false);
  const [currentBeat, setCurrentBeat] = useState(0);
  const [tempoScale, setTempoScale] = useState(1.0);
  const [transpose, setTranspose] = useState(0);
  const [viewMode, setViewMode] = useState<ViewMode>('split');
  const [keyboardRange, setKeyboardRange] = useState<KeyboardRange>('fit');
  const [loopEnabled, setLoopEnabled] = useState(false);
  const [loopStartBeat, setLoopStartBeat] = useState(0);
  const [loopEndBeat, setLoopEndBeat] = useState(8);
  const [mix, setMix] = useState<StemMix>(DEFAULT_MIX);

  const [showMixer, setShowMixer] = useState(false);
  const [showSetlist, setShowSetlist] = useState(false);
  const [stemNames, setStemNames] = useState<{ piano: string | null; band: string | null }>({
    piano: null,
    band: null,
  });
  const [statusToast, setStatusToast] = useState<string | null>(null);

  // YouTube queue state (persisted locally for 0-bob Colab batch workflow)
  const [ytInput, setYtInput] = useState('');
  const [ytError, setYtError] = useState<string | null>(null);
  const [ytQueue, setYtQueue] = useState<QueuedYouTubeItem[]>(() => {
    try {
      const saved = localStorage.getItem(YT_QUEUE_KEY);
      return saved ? (JSON.parse(saved) as QueuedYouTubeItem[]) : [];
    } catch {
      return [];
    }
  });

  useEffect(() => {
    try {
      localStorage.setItem(YT_QUEUE_KEY, JSON.stringify(ytQueue));
    } catch {
      // Ignore storage quota errors
    }
  }, [ytQueue]);

  const showToast = useCallback((msg: string) => {
    setStatusToast(msg);
    window.setTimeout(() => {
      setStatusToast((prev) => (prev === msg ? null : prev));
    }, 2800);
  }, []);

  // Refs for smooth 60fps animation loop
  const beatRef = useRef(currentBeat);
  beatRef.current = currentBeat;
  const isPlayingRef = useRef(isPlaying);
  isPlayingRef.current = isPlaying;
  const mixRef = useRef(mix);
  mixRef.current = mix;
  const transposeRef = useRef(transpose);
  transposeRef.current = transpose;
  const tempoScaleRef = useRef(tempoScale);
  tempoScaleRef.current = tempoScale;
  const songRef = useRef(song);
  songRef.current = song;
  const loopRef = useRef({ enabled: loopEnabled, start: loopStartBeat, end: loopEndBeat });
  loopRef.current = { enabled: loopEnabled, start: loopStartBeat, end: loopEndBeat };

  const firedNotesRef = useRef<Set<string>>(new Set());
  const firedChordsRef = useRef<Set<number>>(new Set());
  const lastMetroBeatRef = useRef<number>(-1);

  const beatsToSec = useCallback((beat: number, bpm = songRef.current.bpm) => (beat / bpm) * 60, []);

  // Keep stem player parameters synced in real time
  useEffect(() => {
    stemPlayer.setTranspose(transpose);
  }, [transpose]);

  useEffect(() => {
    stemPlayer.setTempo(tempoScale);
  }, [tempoScale]);

  useEffect(() => {
    stemPlayer.setMix(mix.stemPiano, mix.stemBand, mix.muteStemPiano, mix.muteStemBand);
  }, [mix.stemPiano, mix.stemBand, mix.muteStemPiano, mix.muteStemBand]);

  // Reset triggers & stop stems when song changes
  useEffect(() => {
    setIsPlaying(false);
    stemPlayer.pause();
    stemPlayer.unloadAll();
    setStemNames({ piano: null, band: null });
    setCurrentBeat(0);
    setLoopStartBeat(0);
    setLoopEndBeat(Math.min(song.totalBeats, song.timeSignature[0] * 2));
    firedNotesRef.current.clear();
    firedChordsRef.current.clear();
    lastMetroBeatRef.current = -1;
  }, [activeSongId, song.totalBeats, song.timeSignature]);

  const seekBeat = useCallback(
    (nextBeat: number) => {
      const clamped = Math.max(0, Math.min(songRef.current.totalBeats, nextBeat));
      beatRef.current = clamped;
      setCurrentBeat(clamped);
      firedNotesRef.current.clear();
      firedChordsRef.current.clear();
      lastMetroBeatRef.current = Math.floor(clamped) - 1;
      stemPlayer.seek(beatsToSec(clamped));
    },
    [beatsToSec]
  );

  const togglePlay = useCallback(() => {
    audioEngine.ensureContext();
    setIsPlaying((prev) => {
      const next = !prev;
      if (next) {
        let startBeat = beatRef.current;
        if (startBeat >= songRef.current.totalBeats - 0.05) {
          startBeat = 0;
          beatRef.current = 0;
          setCurrentBeat(0);
        }
        firedNotesRef.current.clear();
        firedChordsRef.current.clear();
        lastMetroBeatRef.current = Math.floor(startBeat) - 1;
        stemPlayer.play(beatsToSec(startBeat));
      } else {
        stemPlayer.pause();
      }
      return next;
    });
  }, [beatsToSec]);

  // Main 60fps playback scheduler
  useEffect(() => {
    if (!isPlaying) return;
    let rafId = 0;
    let lastTs = performance.now();

    const tick = (now: number) => {
      const dtSec = Math.min(0.1, (now - lastTs) / 1000);
      lastTs = now;

      const curSong = songRef.current;
      const curMix = mixRef.current;
      const effectiveBpm = curSong.bpm * tempoScaleRef.current;
      const prevBeat = beatRef.current;
      let nextBeat = prevBeat + (dtSec * effectiveBpm) / 60;

      // Loop handling
      const lp = loopRef.current;
      if (lp.enabled && lp.end > lp.start + 0.5 && nextBeat >= lp.end) {
        nextBeat = lp.start;
        firedNotesRef.current.clear();
        firedChordsRef.current.clear();
        lastMetroBeatRef.current = Math.floor(nextBeat) - 1;
        stemPlayer.seek(beatsToSec(nextBeat, curSong.bpm));
      } else if (nextBeat >= curSong.totalBeats) {
        beatRef.current = 0;
        setCurrentBeat(0);
        setIsPlaying(false);
        stemPlayer.pause();
        return;
      }

      // Schedule MIDI synth notes crossing [prevBeat, nextBeat)
      const secPerBeat = 60 / Math.max(1, effectiveBpm);
      for (const note of curSong.notes) {
        if (note.startBeat >= prevBeat - 0.02 && note.startBeat < nextBeat && !firedNotesRef.current.has(note.id)) {
          firedNotesRef.current.add(note.id);
          const isMuted = note.hand === 'L' ? curMix.muteLH : curMix.muteRH;
          const vol = note.hand === 'L' ? curMix.pianoLH : curMix.pianoRH;
          if (!isMuted && vol > 0.01) {
            audioEngine.playPianoNote(
              note.pitch + transposeRef.current,
              note.durationBeats * secPerBeat,
              note.velocity,
              vol
            );
          }
        }
      }

      // Schedule synth band pad chords
      if (!curMix.muteBand && curMix.band > 0.01) {
        curSong.chords.forEach((chord, idx) => {
          if (chord.startBeat >= prevBeat - 0.02 && chord.startBeat < nextBeat && !firedChordsRef.current.has(idx)) {
            firedChordsRef.current.add(idx);
            const rootPc = transposePc(chord.bassPc ?? chord.rootPc, transposeRef.current);
            const pcs = getChordTonePcs(chord, transposeRef.current);
            audioEngine.playBandPad(36 + rootPc, pcs, chord.durationBeats * secPerBeat, curMix.band);
          }
        });
      }

      // Schedule metronome clicks
      const metroBeat = Math.floor(nextBeat);
      if (metroBeat > lastMetroBeatRef.current) {
        lastMetroBeatRef.current = metroBeat;
        if (!curMix.muteMetronome && curMix.metronome > 0.01) {
          const isDownbeat = metroBeat % curSong.timeSignature[0] === 0;
          audioEngine.playMetronomeClick(isDownbeat, curMix.metronome);
        }
      }

      beatRef.current = nextBeat;
      setCurrentBeat(nextBeat);
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, beatsToSec]);

  // Keyboard shortcuts: Space, ↑/↓ transpose, ←/→ bar step, L loop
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
        seekBeat(beatRef.current + songRef.current.timeSignature[0]);
      } else if (e.code === 'ArrowLeft') {
        e.preventDefault();
        seekBeat(beatRef.current - songRef.current.timeSignature[0]);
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
    () => resolveKeyboardBounds(keyboardRange, song.notes, transpose),
    [keyboardRange, song.notes, transpose]
  );
  const keyLayouts = useMemo(
    () => buildKeyLayouts(bounds.minMidi, bounds.maxMidi),
    [bounds.minMidi, bounds.maxMidi]
  );

  const activeHandsByMidi = useMemo(() => {
    const map = new Map<number, Hand>();
    for (const note of song.notes) {
      if (currentBeat >= note.startBeat && currentBeat < note.startBeat + note.durationBeats) {
        map.set(note.pitch + transpose, note.hand);
      }
    }
    return map;
  }, [song.notes, currentBeat, transpose]);

  const activeChord = useMemo(() => {
    return (
      song.chords.find(
        (c) => currentBeat >= c.startBeat && currentBeat < c.startBeat + c.durationBeats
      ) ?? song.chords[0]
    );
  }, [song.chords, currentBeat]);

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
        throw new Error('Unsupported file type. Upload a .json Gig Pack or .mid file.');
      }
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Failed to import file.');
    }
  };

  const handleLoadStem = async (slot: StemSlot, e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const info = await stemPlayer.loadStemFile(slot, file);
      setStemNames((prev) => ({ ...prev, [slot]: info.name }));
      showToast(
        slot === 'piano'
          ? `Piano stem ready: ${info.name}`
          : `Band stem ready: ${info.name}`
      );
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Failed to decode audio stem.');
    }
  };

  const handleAddYouTubeLink = (e: React.FormEvent) => {
    e.preventDefault();
    const parsed = parseYouTubeLink(ytInput);
    if (!parsed) {
      setYtError('Paste a valid YouTube video or playlist URL.');
      return;
    }
    setYtError(null);
    if (ytQueue.some((q) => q.url === parsed.normalizedUrl)) {
      showToast('Already in your Colab queue.');
      return;
    }
    const item: QueuedYouTubeItem = {
      id: `yt-${Date.now()}`,
      url: parsed.normalizedUrl,
      kind: parsed.kind,
      refId: parsed.refId,
      addedAt: new Date().toISOString(),
    };
    setYtQueue((prev) => [item, ...prev]);
    setYtInput('');
    showToast(`Queued YouTube ${parsed.kind} for Colab.`);
  };

  const handleCopyYouTubeQueue = async () => {
    const lines = ytQueue.map((item) => `    "${item.url}",`).join('\n');
    const snippet = `YOUTUBE_URLS = [\n${lines}\n]`;
    try {
      await navigator.clipboard.writeText(snippet);
      showToast('Copied YOUTUBE_URLS list for Colab Cell 2!');
    } catch {
      showToast('Could not access clipboard — copy manually.');
    }
  };

  const currentBar = Math.floor(currentBeat / song.timeSignature[0]) + 1;
  const totalBars = Math.max(1, Math.ceil(song.totalBeats / song.timeSignature[0]));
  const hasRealStems = stemNames.piano !== null || stemNames.band !== null;

  return (
    <div className="app-shell">
      {/* Top Bar */}
      <header className="top-bar">
        <div className="brand-group">
          <button
            type="button"
            className="icon-btn"
            onClick={() => setShowSetlist(true)}
            title="Setlist, MIDI/Gig Pack Import & YouTube Queue"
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
              song={song}
              currentBeat={currentBeat}
              transposeSemitones={transpose}
              loopEnabled={loopEnabled}
              loopStartBeat={loopStartBeat}
              loopEndBeat={loopEndBeat}
              muteLH={mix.muteLH}
              muteRH={mix.muteRH}
              onSeekBeat={seekBeat}
            />
          </section>
        )}

        {(viewMode === 'split' || viewMode === 'roll') && (
          <section className={`roll-pane ${viewMode === 'roll' ? 'full' : ''}`}>
            <PianoRollCanvas
              song={song}
              currentBeat={currentBeat}
              transposeSemitones={transpose}
              keyLayouts={keyLayouts}
              muteLH={mix.muteLH}
              muteRH={mix.muteRH}
              onScrubBeat={seekBeat}
            />
          </section>
        )}

        {/* Interactive Keyboard */}
        <section className="piano-pane">
          <DigitalPiano
            keyLayouts={keyLayouts}
            activeHandsByMidi={activeHandsByMidi}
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
            onClick={() => seekBeat(currentBeat - song.timeSignature[0])}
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
            onClick={() => seekBeat(currentBeat + song.timeSignature[0])}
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
            <span className="semitone-tag">{transpose > 0 ? `+${transpose}` : transpose}</span>
          )}
        </div>

        {/* Tempo Control */}
        <div className="control-pill tempo-pill">
          <span className="pill-label">{Math.round(song.bpm * tempoScale)} BPM</span>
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

        {/* Loop + Keyboard Size */}
        <div className="transport-right">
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
                onClick={() => setLoopStartBeat(Math.floor(currentBeat))}
                title="Set A to current beat"
              >
                Set A
              </button>
              <button
                type="button"
                className="mini-btn"
                onClick={() =>
                  setLoopEndBeat(Math.max(loopStartBeat + 1, Math.ceil(currentBeat)))
                }
                title="Set B to current beat"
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

      {/* Stem Mixer Popover */}
      {showMixer && (
        <aside className="mixer-panel">
          <div className="panel-head">
            <span>Stem Mixer</span>
            <button type="button" className="icon-btn" onClick={() => setShowMixer(false)}>
              <X size={16} />
            </button>
          </div>

          <div className="mixer-section-title">MIDI Synth Voices</div>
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
            label="Band Pad / Bass"
            color="#818cf8"
            value={mix.band}
            muted={mix.muteBand}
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

          <div className="mixer-section-title">Real Audio Stems (Pitch-Shift Transpose)</div>
          <div className="stem-upload-row">
            <label className="upload-chip">
              <FileAudio size={14} />
              {stemNames.piano ? stemNames.piano : 'Load isolated_piano.mp3'}
              <input type="file" accept="audio/*" hidden onChange={(e) => handleLoadStem('piano', e)} />
            </label>
            <label className="upload-chip">
              <FileAudio size={14} />
              {stemNames.band ? stemNames.band : 'Load band_minus_piano.mp3'}
              <input type="file" accept="audio/*" hidden onChange={(e) => handleLoadStem('band', e)} />
            </label>
          </div>
          <MixerRow
            label="Stem: Isolated Piano"
            color="#2dd4bf"
            value={mix.stemPiano}
            muted={mix.muteStemPiano}
            onChange={(v) => setMix((m) => ({ ...m, stemPiano: v }))}
            onToggleMute={() => setMix((m) => ({ ...m, muteStemPiano: !m.muteStemPiano }))}
          />
          <MixerRow
            label="Stem: Band Backing"
            color="#a78bfa"
            value={mix.stemBand}
            muted={mix.muteStemBand}
            onChange={(v) => setMix((m) => ({ ...m, stemBand: v }))}
            onToggleMute={() => setMix((m) => ({ ...m, muteStemBand: !m.muteStemBand }))}
          />
          <p className="mixer-note">
            Real `.mp3`/`.wav` stems are transposed in real time using SoundTouchJS without changing tempo ({transpose > 0 ? `+${transpose}` : transpose} st).
          </p>
        </aside>
      )}

      {/* Setlist + Gig Pack Import + YouTube Link Queue Drawer */}
      {showSetlist && (
        <div className="drawer-backdrop" onClick={() => setShowSetlist(false)}>
          <aside className="setlist-drawer" onClick={(e) => e.stopPropagation()}>
            <div className="panel-head">
              <span>Setlist & Import</span>
              <button type="button" className="icon-btn" onClick={() => setShowSetlist(false)}>
                <X size={18} />
              </button>
            </div>

            <label className="import-dropzone">
              <Upload size={18} />
              <div>
                <strong>Import Gig Pack (.json) or MIDI (.mid)</strong>
                <span>Drop files exported from IvoryPrep_0Bob_Pipeline.ipynb</span>
              </div>
              <input type="file" accept=".json,.mid,.midi" hidden onChange={handleImportGigPackOrMidi} />
            </label>

            <div className="drawer-section-title">
              <PlaySquare size={15} /> Add YouTube Video or Playlist (0-Bob Queue)
            </div>
            <form className="yt-form" onSubmit={handleAddYouTubeLink}>
              <input
                type="url"
                placeholder="https://youtube.com/watch?v=... or playlist URL"
                value={ytInput}
                onChange={(e) => {
                  setYtInput(e.target.value);
                  if (ytError) setYtError(null);
                }}
              />
              <button type="submit" className="yt-add-btn">
                Queue
              </button>
            </form>
            {ytError && <div className="yt-error">{ytError}</div>}

            {ytQueue.length > 0 && (
              <div className="yt-queue-box">
                <div className="yt-queue-head">
                  <span>{ytQueue.length} queued for Google Colab</span>
                  <button type="button" className="copy-btn" onClick={handleCopyYouTubeQueue}>
                    <Copy size={12} /> Copy for Colab
                  </button>
                </div>
                <ul className="yt-queue-list">
                  {ytQueue.map((item) => (
                    <li key={item.id} className="yt-queue-item">
                      <span className="yt-badge">{item.kind === 'playlist' ? 'LIST' : 'VID'}</span>
                      <a href={item.url} target="_blank" rel="noreferrer" className="yt-link">
                        {item.url}
                      </a>
                      <button
                        type="button"
                        className="icon-btn tiny"
                        onClick={() => setYtQueue((prev) => prev.filter((x) => x.id !== item.id))}
                        title="Remove"
                      >
                        <Trash2 size={13} />
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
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
                  </div>
                </button>
              ))}
            </div>
          </aside>
        </div>
      )}

      {/* Quick transpose floating hint on touch/small screens */}
      {statusToast && <div className="toast">{statusToast}</div>}

      {/* Accessibility live helper */}
      <span className="sr-only">
        <ChevronUp size={12} />
        <ChevronDown size={12} />
      </span>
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
