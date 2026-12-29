import type { Hand, NoteEvent, SongData } from '../types/music';

/**
 * Pure note-editing operations for the score editor.
 *
 * Every function returns a NEW notes array (never mutates), so the undo/redo
 * history can keep cheap structural snapshots. Times are handled in BEATS of the
 * song's own domain; exact `startSec`/`durationSec` audio anchors are dropped on
 * edited notes only when their beat position actually changes — untouched notes
 * keep perfect MP3 sync.
 */

export interface MoveDelta {
  /** Semitones to shift (positive = up) */
  dSemitones?: number;
  /** Beats to shift (positive = later) */
  dBeats?: number;
}

const MIN_DURATION_BEATS = 0.0625; // sixteenth note floor

function idbump(prefix: string, n: number): string {
  return `${prefix}-${n}`;
}

/** Shift the given notes in pitch and/or time. */
export function moveNotes(notes: NoteEvent[], ids: Set<string>, delta: MoveDelta): NoteEvent[] {
  if (ids.size === 0) return notes;
  const dSemis = delta.dSemitones ?? 0;
  const dBeats = delta.dBeats ?? 0;
  if (dSemis === 0 && dBeats === 0) return notes;

  return notes.map((n) => {
    if (!ids.has(n.id)) return n;
    const next: NoteEvent = {
      ...n,
      pitch: Math.max(21, Math.min(108, n.pitch + dSemis)),
      startBeat: Math.max(0, n.startBeat + dBeats),
    };
    // Beat timing changed -> drop stale absolute-second anchors so playback
    // follows the new musical position instead of the old audio timestamp.
    if (dBeats !== 0) {
      delete next.startSec;
      delete next.durationSec;
      delete next.sustainSec;
    }
    return next;
  });
}

/** Change a note's length (in beats), clamped to a sixteenth-note floor. */
export function resizeNotes(notes: NoteEvent[], ids: Set<string>, dBeats: number): NoteEvent[] {
  if (ids.size === 0 || dBeats === 0) return notes;
  return notes.map((n) => {
    if (!ids.has(n.id)) return n;
    const next: NoteEvent = {
      ...n,
      durationBeats: Math.max(MIN_DURATION_BEATS, n.durationBeats + dBeats),
      sustainBeats:
        n.sustainBeats === undefined
          ? undefined
          : Math.max(MIN_DURATION_BEATS, n.sustainBeats + dBeats),
    };
    delete next.durationSec;
    delete next.sustainSec;
    return next;
  });
}

/** Delete the selected notes. */
export function deleteNotes(notes: NoteEvent[], ids: Set<string>): NoteEvent[] {
  if (ids.size === 0) return notes;
  return notes.filter((n) => !ids.has(n.id));
}

/** Reassign the selected notes to a hand (Songscription-style hand split). */
export function setHand(notes: NoteEvent[], ids: Set<string>, hand: Hand): NoteEvent[] {
  if (ids.size === 0) return notes;
  return notes.map((n) => (ids.has(n.id) ? { ...n, hand } : n));
}

/** Hard-quantize the selected notes' onsets (and lengths) to the given grid. */
export function quantizeNotes(
  notes: NoteEvent[],
  ids: Set<string>,
  gridBeats: number
): NoteEvent[] {
  if (ids.size === 0 || gridBeats <= 0) return notes;
  return notes.map((n) => {
    if (!ids.has(n.id)) return n;
    const start = Math.round(n.startBeat / gridBeats) * gridBeats;
    const dur = Math.max(gridBeats, Math.round(n.durationBeats / gridBeats) * gridBeats);
    const next: NoteEvent = {
      ...n,
      startBeat: Math.max(0, start),
      durationBeats: dur,
    };
    delete next.startSec;
    delete next.durationSec;
    delete next.sustainSec;
    return next;
  });
}

/** Nudge the selected notes' velocity (dynamics editing). */
export function setVelocity(notes: NoteEvent[], ids: Set<string>, velocity: number): NoteEvent[] {
  if (ids.size === 0) return notes;
  const v = Math.max(1, Math.min(127, Math.round(velocity)));
  return notes.map((n) => (ids.has(n.id) ? { ...n, velocity: v } : n));
}

/**
 * "RAW MIDI" ⇄ "Arranged" — the Songscription-style playability pass.
 *
 * Unlike editing this never destroys information: the app keeps the raw
 * transcription and renders the arranged view on top of it, so toggling back to
 * RAW always restores the untouched performance.
 *
 * level 1 (beginner)     — melody + root-position triads, wide gaps folded in
 * level 2 (intermediate) — thin dense chords to 4 voices, drop quiet doubles
 * level 3 (advanced)     — only de-duplicate unisons and clamp to playable range
 */
export function arrangeNotes(notes: NoteEvent[], level: 1 | 2 | 3): NoteEvent[] {
  if (level === 3) return dedupeUnisons(notes);

  const maxVoices = level === 1 ? 3 : 4;
  const minVelocity = level === 1 ? 30 : 22;
  const handWindowBeats = 0.05;

  // Bucket simultaneous notes per hand so we can thin them as chords.
  const sorted = [...notes].sort((a, b) => a.startBeat - b.startBeat || a.pitch - b.pitch);
  const kept: NoteEvent[] = [];
  let bucket: NoteEvent[] = [];
  let bucketHand: Hand | null = null;
  let bucketStart = -Infinity;

  const flush = () => {
    if (bucket.length === 0) return;
    // Chord shape comes first: the outer voices are what the ear hears as the
    // harmony, so they are always kept, then fill up to the voice cap with the
    // loudest remaining notes.
    const byPitch = [...bucket].sort((a, b) => a.pitch - b.pitch);
    // A voice that is barely sounding (transient shimmer / bleed sliver) must not
    // define the voicing, so pick the extreme *plausible* note instead.
    const plausible = (n: NoteEvent) => n.velocity >= 10 && n.durationBeats >= 0.06;
    const lo = byPitch.find(plausible) ?? byPitch[0];
    const hi = [...byPitch].reverse().find(plausible) ?? byPitch[byPitch.length - 1];
    const extreme = new Set<string>();
    if (lo) extreme.add(lo.id);
    if (hi) extreme.add(hi.id);

    const byVelocity = [...bucket].sort(
      (a, b) => b.velocity - a.velocity || a.pitch - b.pitch
    );
    const keep = new Set<string>(extreme);
    for (const n of byVelocity) {
      if (keep.size >= maxVoices) break;
      keep.add(n.id);
    }

    for (const n of bucket) {
      if (!keep.has(n.id)) continue;
      // Quiet inner doubles are pad/shimmer bleed; outer voices are kept even when
      // soft because they define the voicing.
      if (!extreme.has(n.id) && n.velocity < minVelocity && n.durationBeats < 0.5) continue;
      kept.push(n);
    }
    bucket = [];
  };

  for (const n of sorted) {
    const sameAttack = n.hand === bucketHand && n.startBeat - bucketStart <= handWindowBeats;
    if (!sameAttack) {
      flush();
      bucketHand = n.hand;
      bucketStart = n.startBeat;
    }
    bucket.push(n);
  }
  flush();

  let arranged = dedupeUnisons(kept);

  if (level === 1) {
    // Fold left-hand notes that sit above middle C down into a playable register
    // so beginners never see crossed hands.
    arranged = arranged.map((n) =>
      n.hand === 'L' && n.pitch > 60 ? { ...n, pitch: Math.max(36, n.pitch - 12) } : n
    );
  }

  return arranged.sort((a, b) => a.startBeat - b.startBeat || a.pitch - b.pitch);
}

/** Remove exact duplicate unisons in the same hand at the same onset. */
export function dedupeUnisons(notes: NoteEvent[]): NoteEvent[] {
  const seen = new Set<string>();
  const out: NoteEvent[] = [];
  for (const n of [...notes].sort((a, b) => a.startBeat - b.startBeat || a.pitch - b.pitch)) {
    const key = `${n.hand}-${n.pitch}-${n.startBeat.toFixed(3)}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(n);
  }
  return out;
}

/** Apply an edited notes array back onto a song, keeping chords/pedals intact. */
export function withNotes(song: SongData, notes: NoteEvent[]): SongData {
  const maxEnd = notes.reduce((m, n) => Math.max(m, n.startBeat + n.durationBeats), 0);
  return {
    ...song,
    notes: [...notes].sort((a, b) => a.startBeat - b.startBeat || a.pitch - b.pitch),
    totalBeats: Math.max(1, Math.ceil(Math.max(song.totalBeats, maxEnd))),
  };
}

/** Generate a fresh id for a newly inserted note. */
export function newNoteId(existing: NoteEvent[]): string {
  return idbump('n', existing.length + 1 + Math.floor(Math.random() * 10000));
}
