import type { NoteEvent, SongData } from '../types/music';

/**
 * Piecewise-linear mapping between musical beats and exact audio seconds.
 *
 * When `song.beatTimes` is provided (from real beat tracking on the audio),
 * `beatToSec` and `secToBeat` are exact mathematical inverses so the visual
 * playhead, barlines, chords, and synthesized piano notes NEVER drift out of
 * sync with `original.mp3` — even across rubato, intros, or tempo changes.
 */
function hasValidBeatMap(beatTimes?: number[]): beatTimes is number[] {
  if (!beatTimes || beatTimes.length < 2) return false;
  return beatTimes[beatTimes.length - 1] > beatTimes[0];
}

export function beatToSec(beat: number, song: Pick<SongData, 'bpm' | 'beatTimes'>): number {
  const b = Math.max(0, beat);
  const bt = song.beatTimes;
  if (hasValidBeatMap(bt)) {
    const lastIdx = bt.length - 1;
    if (b <= 0) return Math.max(0, bt[0]);
    if (b >= lastIdx) {
      const tailDt = Math.max(0.05, bt[lastIdx] - bt[lastIdx - 1]);
      return bt[lastIdx] + (b - lastIdx) * tailDt;
    }
    const i = Math.floor(b);
    const frac = b - i;
    return bt[i] + frac * (bt[i + 1] - bt[i]);
  }
  return (b * 60) / Math.max(1, song.bpm);
}

export function secToBeat(sec: number, song: Pick<SongData, 'bpm' | 'beatTimes'>): number {
  const t = Math.max(0, sec);
  const bt = song.beatTimes;
  if (hasValidBeatMap(bt)) {
    const lastIdx = bt.length - 1;
    if (t <= bt[0]) return 0;
    if (t >= bt[lastIdx]) {
      const tailDt = Math.max(0.05, bt[lastIdx] - bt[lastIdx - 1]);
      return lastIdx + (t - bt[lastIdx]) / tailDt;
    }
    // Binary search for interval bt[lo] <= t <= bt[lo + 1]
    let lo = 0;
    let hi = lastIdx - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (bt[mid] <= t) lo = mid;
      else hi = mid - 1;
    }
    const span = bt[lo + 1] - bt[lo];
    if (span <= 1e-6) return lo;
    return lo + (t - bt[lo]) / span;
  }
  return (t * Math.max(1, song.bpm)) / 60;
}

export function noteStartSec(note: NoteEvent, song: Pick<SongData, 'bpm' | 'beatTimes'>): number {
  return typeof note.startSec === 'number' && Number.isFinite(note.startSec)
    ? Math.max(0, note.startSec)
    : beatToSec(note.startBeat, song);
}

export function noteDurationSec(note: NoteEvent, song: Pick<SongData, 'bpm' | 'beatTimes'>): number {
  if (typeof note.durationSec === 'number' && Number.isFinite(note.durationSec) && note.durationSec > 0) {
    return note.durationSec;
  }
  const s = beatToSec(note.startBeat, song);
  const e = beatToSec(note.startBeat + note.durationBeats, song);
  return Math.max(0.02, e - s);
}
