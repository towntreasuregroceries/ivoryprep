import type { ChordEvent, NoteEvent, PedalEvent, SongData } from '../types/music';
import { getBeatsPerBar } from './theory';
import { beatToSec as beatToSecBase } from './timing';

/**
 * Tempo-octave safety valve: correct the 2x/0.5x tempo errors that auto beat
 * tracking regularly makes (e.g. 136 BPM detected when the true tempo is 71).
 * Multiplying the beat count by 0.5 halves the bar count and snaps 136 BPM back
 * to 68; ×2 doubles it for half-tempo detections. Wall-clock seconds are
 * preserved exactly via the scaled beat map — no re-transcription needed.
 */
export type TempoOctave = 0.5 | 1 | 2;

/** Meter override for re-grouping bar lines and re-quantizing the beat grid. */
export type MeterOption = 'auto' | '4/4' | '3/4' | '6/8' | '12/8';

export const METER_OPTIONS: readonly MeterOption[] = ['auto', '4/4', '3/4', '6/8', '12/8'];

const METER_TS: Record<Exclude<MeterOption, 'auto'>, [number, number]> = {
  '4/4': [4, 4],
  '3/4': [3, 4],
  '6/8': [6, 8],
  '12/8': [12, 8],
};

/**
 * Quantization grid (in effective beats) for a meter:
 *  - compound meters (6/8, 9/8, 12/8) snap to the eighth-note grid (1/3 beat)
 *  - simple meters (3/4, 4/4) snap to the quarter-note grid (1 beat)
 */
function meterGrid(ts: [number, number]): number {
  const [num, den] = ts;
  if (den === 8 && num >= 6 && num % 3 === 0) return 1 / 3;
  return 1;
}

export interface SongViewOptions {
  tempoOctave: TempoOctave;
  meter: MeterOption;
}

/**
 * Number of effective pulse beats per one transcribed quarter-note beat.
 * Combines the tempo-octave factor with compound-meter pulse rebasing, so callers
 * can convert a beat position between two view configurations by ratio alone:
 * `newBeat = oldBeat * (newScale / oldScale)` — wall-clock time is identical in
 * both domains because the beat map is derived from the same audio timeline.
 */
export function effectiveBeatScale(song: SongData, opts: SongViewOptions): number {
  const timeSignature: [number, number] =
    opts.meter === 'auto' ? song.timeSignature : METER_TS[opts.meter];
  const beatsPerBar = getBeatsPerBar(timeSignature);
  const pulseScale =
    beatsPerBar < timeSignature[0] && timeSignature[1] === 8 ? 2 / 3 : 1;
  return opts.tempoOctave * pulseScale;
}

/**
 * Derives an "effective" SongData from the raw song plus the user's tempo-octave
 * and meter overrides. The result has the same shape as SongData, so every view,
 * the scheduler, and the metronome keep working — they just read effective values:
 *  - bpm / timeSignature / totalBeats reflect the overrides
 *  - note/chord/pedal beat positions are mapped into the effective domain
 *    (tempo-octave scaling + compound-meter pulse rebasing, e.g. 12/8 counts in
 *    dotted-quarter pulses rather than quarter notes)
 *  - note onsets are snapped to the meter's quantization grid (bar lines & beats
 *    re-group cleanly); exact `startSec`/`durationSec` audio fields are preserved
 *    so playback never drifts from the original audio.
 *
 * When no overrides are active the original song is returned unchanged.
 */
export function buildEffectiveSong(song: SongData, opts: SongViewOptions): SongData {
  const { tempoOctave: octave, meter } = opts;
  if (octave === 1 && meter === 'auto') {
    return song;
  }

  const timeSignature: [number, number] =
    meter === 'auto' ? song.timeSignature : METER_TS[meter];
  const beatsPerBar = getBeatsPerBar(timeSignature);
  const grid = meter === 'auto' ? Infinity : meterGrid(timeSignature);
  const snap = (beat: number): number =>
    grid === Infinity ? beat : Math.round(beat / grid) * grid;

  // Compound meters (6/8, 9/8, 12/8) count in dotted-quarter pulses, each 1.5×
  // longer than the quarter-note beats the transcriber emits. Dividing by 1.5
  // re-expresses the same wall-clock music in dotted pulses, so a 4/4-at-60-BPM
  // transcription that is really 12/8 at dotted-quarter 90 collapses into proper
  // compound bar lines (bar count drops by ~1/3) instead of staying 4/4.
  const beatScale = effectiveBeatScale(song, opts);

  // Effective beat position of a song-domain beat: scale by the tempo octave and
  // pulse scale, then snap to the meter grid (onsets only — durations keep their
  // true length).
  const effOnset = (songBeat: number): number => snap(songBeat * beatScale);
  const effDuration = (songBeats: number): number => Math.max(0.03, songBeats * beatScale);

  // Effective beat map: effBeatTimes[i] = wall-clock second of effective beat i.
  // Wall time of effective beat b is the wall time of song beat b / beatScale, so
  // the playhead, barlines, and chords stay locked to original.mp3.
  const totalEffBeats = Math.max(
    ...song.notes.map(
      (n) =>
        effOnset(n.startBeat) +
        effDuration(Math.max(n.durationBeats, n.sustainBeats ?? n.durationBeats))
    ),
    song.totalBeats * beatScale
  );
  const roundedTotal = Math.ceil(totalEffBeats / beatsPerBar) * beatsPerBar;

  const effBeatTimes: number[] = [];
  for (let i = 0; i <= roundedTotal; i++) {
    effBeatTimes.push(beatToSecBase(i / beatScale, song));
  }

  const notes: NoteEvent[] = song.notes.map((n) => {
    const startBeat = effOnset(n.startBeat);
    const durationBeats = effDuration(n.durationBeats);
    const sustainBeats = effDuration(
      Math.max(n.durationBeats, n.sustainBeats ?? n.durationBeats)
    );
    return {
      ...n,
      startBeat,
      durationBeats,
      sustainBeats,
    };
  });

  const chords: ChordEvent[] = song.chords.map((c) => ({
    ...c,
    startBeat: effOnset(c.startBeat),
    durationBeats: effDuration(c.durationBeats),
  }));

  const pedalEvents: PedalEvent[] = (song.pedalEvents ?? []).map((p) => ({
    startBeat: effOnset(p.startBeat),
    endBeat: effOnset(p.endBeat),
  }));

  return {
    ...song,
    bpm: song.bpm * beatScale,
    timeSignature,
    totalBeats: roundedTotal,
    beatTimes: effBeatTimes,
    notes,
    chords,
    pedalEvents,
  };
}
