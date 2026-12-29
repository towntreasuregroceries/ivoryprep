import type { Hand, NoteEvent, SongData } from '../types/music';
import { getBeatsPerBar } from './theory';
import { deleteNotes, moveNotes, quantizeNotes, resizeNotes, setHand, setVelocity, withNotes } from './editOps';

/**
 * "Annie" — natural-language score edits, Songscription-style.
 *
 * Two engines:
 *  1. `requestAnniePlan` — the Modal backend asks Gemini for a small validated
 *     JSON plan (symbolic only, no audio ever leaves the device).
 *  2. `parseAnnieLocally` — a deterministic parser for the common phrasing, used
 *     when no GEMINI_API_KEY is configured, when offline, or when the model
 *     returns something unusable. Same plan shape, so the UI is identical.
 *
 * A plan is applied by `applyAnniePlan`, which routes through the same immutable
 * editOps as manual editing — so an assistant edit is a single undo step.
 */
export interface AnniePlan {
  dSemitones?: number;
  dBeats?: number;
  resizeBeats?: number;
  hand?: Hand;
  deleteBars?: number[];
  quantizeGrid?: number;
  velocity?: number;
  explanation?: string;
}

export interface AnnieRequest {
  instruction: string;
  song: SongData;
  selectedIds: string[];
}

const NUMBER_WORDS: Record<string, number> = {
  one: 1,
  two: 2,
  three: 3,
  four: 4,
  five: 5,
  six: 6,
  seven: 7,
  eight: 8,
  nine: 9,
  ten: 10,
  eleven: 11,
  twelve: 12,
  octave: 12,
};

function parseCount(text: string, fallback: number): number {
  const digit = text.match(/-?\d+/);
  if (digit) return Number(digit[0]);
  for (const [word, n] of Object.entries(NUMBER_WORDS)) {
    if (text.includes(word)) return n;
  }
  return fallback;
}

/** Deterministic fallback parser. Returns null when nothing recognizable is found. */
export function parseAnnieLocally(instruction: string): AnniePlan | null {
  const t = instruction.toLowerCase().trim();
  if (!t) return null;
  const plan: AnniePlan = {};

  // octave first — "up an octave" would otherwise match the semitone rule with 0
  if (/\boctave\b/.test(t)) {
    const down = /\b(down|lower|beneath|drop|deeper)\b/.test(t);
    plan.dSemitones = down ? -12 : 12;
    plan.explanation = `Moved ${down ? 'down' : 'up'} one octave`;
  } else if (/(transpose|shift|move|up|down|higher|lower)/.test(t)) {
    const up = /\b(up|higher|raise|above)\b/.test(t);
    const down = /\b(down|lower|below|beneath)\b/.test(t);
    if (up || down) {
      const n = Math.abs(parseCount(t, 1)) || 1;
      plan.dSemitones = up && !down ? n : -n;
      plan.explanation = `Transposed ${up && !down ? 'up' : 'down'} ${n} semitone${n === 1 ? '' : 's'}`;
    }
  }

  const barsMatch = t.match(/bars?\s+([\d,\s&and-]+)/);
  if (/\b(delete|remove|erase|cut)\b/.test(t) && barsMatch) {
    const bars = (barsMatch[1].match(/\d+/g) ?? []).map(Number).filter((b) => b > 0);
    if (bars.length > 0) {
      plan.deleteBars = bars;
      plan.explanation = `Deleted bar${bars.length > 1 ? 's' : ''} ${bars.join(', ')}`;
    }
  } else if (/\b(delete|remove|erase)\b/.test(t)) {
    plan.explanation = 'Removed the selection';
    plan.velocity = undefined;
    // No fields -> caller deletes the selection
  }

  if (/\b(left hand|lh|bass clef)\b/.test(t) && !/\b(right|rh)\b/.test(t)) {
    plan.hand = 'L';
    plan.explanation = plan.explanation ?? 'Moved the selection to the left hand';
  } else if (/\b(right hand|rh|treble clef)\b/.test(t) && !/\b(left|lh)\b/.test(t)) {
    plan.hand = 'R';
    plan.explanation = plan.explanation ?? 'Moved the selection to the right hand';
  }

  if (/quantiz/.test(t)) {
    const grid = /16/.test(t) ? 0.25 : /8/.test(t) ? 0.5 : /triplet/.test(t) ? 1 / 3 : 0.25;
    plan.quantizeGrid = grid;
    plan.explanation = `Quantized to the 1/${Math.round(4 / grid)} grid`;
  }

  if (/\b(softer|quieter|lighter|less)\b/.test(t)) {
    plan.velocity = 48;
    plan.explanation = 'Lowered dynamics to mp';
  } else if (/\b(louder|stronger|accent|more)\b/.test(t)) {
    plan.velocity = 96;
    plan.explanation = 'Raised dynamics to mf';
  }

  if (/\b(shorter|staccato|shorten)\b/.test(t)) {
    plan.resizeBeats = -0.25;
    plan.explanation = 'Shortened the selection';
  } else if (/\b(longer|sustain|hold|longer)\b/.test(t) && !/\bhand\b/.test(t)) {
    plan.resizeBeats = 0.5;
    plan.explanation = 'Lengthened the selection';
  }

  if (/\b(later|delay|push)\b/.test(t) && plan.dSemitones === undefined) {
    plan.dBeats = 0.25;
    plan.explanation = 'Pushed the selection later by a sixteenth';
  } else if (/\b(earlier|advance|pull)\b/.test(t) && plan.dSemitones === undefined) {
    plan.dBeats = -0.25;
    plan.explanation = 'Pulled the selection earlier by a sixteenth';
  }

  const hasAction =
    plan.dSemitones !== undefined ||
    plan.dBeats !== undefined ||
    plan.resizeBeats !== undefined ||
    plan.hand !== undefined ||
    (plan.deleteBars?.length ?? 0) > 0 ||
    plan.quantizeGrid !== undefined ||
    plan.velocity !== undefined;
  return hasAction ? plan : null;
}

/** Ask the Modal backend (Gemini) for a plan; throws a friendly Error on failure. */
export async function requestAnniePlan(
  apiBase: string,
  req: AnnieRequest
): Promise<AnniePlan> {
  const base = apiBase.trim().replace(/\/+$/, '');
  if (!base) throw new Error('No transcription server configured — using local commands.');

  const res = await fetch(`${base}/edit-notes`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      instruction: req.instruction,
      notes: req.song.notes.map((n) => ({
        id: n.id,
        pitch: n.pitch,
        startBeat: Number(n.startBeat.toFixed(4)),
        durationBeats: Number(n.durationBeats.toFixed(4)),
        hand: n.hand,
        velocity: n.velocity,
      })),
      selectedIds: req.selectedIds,
      bpm: req.song.bpm,
      timeSignature: req.song.timeSignature,
    }),
  });

  if (!res.ok) {
    let detail = `Annie is unavailable (HTTP ${res.status}).`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body?.detail) detail = body.detail;
    } catch {
      /* keep default */
    }
    throw new Error(detail);
  }
  const body = (await res.json()) as { plan?: AnniePlan };
  if (!body?.plan) throw new Error('Annie returned an empty plan.');
  return body.plan;
}

/** Bar number (1-based) -> beat span for the song's meter. */
export function barBeatRange(song: SongData, bar: number): { start: number; end: number } {
  const perBar = getBeatsPerBar(song.timeSignature);
  const start = (bar - 1) * perBar;
  return { start, end: start + perBar };
}

/**
 * Apply a plan. Selection-targeted ops hit `selectedIds`; bar ops hit every note
 * starting inside those bars (also covering notes that ring into the bar).
 */
export function applyAnniePlan(song: SongData, plan: AnniePlan, selectedIds: string[]): {
  song: SongData;
  applied: string[];
} {
  const applied: string[] = [];
  let notes: NoteEvent[] = song.notes;
  const selection = new Set(selectedIds);

  const barIds = new Set<string>();
  for (const bar of plan.deleteBars ?? []) {
    const { start, end } = barBeatRange(song, bar);
    for (const n of notes) {
      if (n.startBeat >= start && n.startBeat < end) barIds.add(n.id);
    }
  }

  const target = barIds.size > 0 ? barIds : selection;

  if (barIds.size > 0) {
    notes = deleteNotes(notes, barIds);
    applied.push(`deleted ${barIds.size} notes in bar ${(plan.deleteBars ?? []).join(', ')}`);
  }

  if (plan.dSemitones) {
    const ids = target.size > 0 ? target : new Set(notes.map((n) => n.id));
    notes = moveNotes(notes, ids, { dSemitones: plan.dSemitones });
    applied.push(`${plan.dSemitones > 0 ? '+' : ''}${plan.dSemitones} st`);
  }
  if (plan.dBeats) {
    const ids = target.size > 0 ? target : new Set(notes.map((n) => n.id));
    notes = moveNotes(notes, ids, { dBeats: plan.dBeats });
    applied.push(`${plan.dBeats > 0 ? '+' : ''}${plan.dBeats} beats`);
  }
  if (plan.resizeBeats) {
    const ids = target.size > 0 ? target : new Set(notes.map((n) => n.id));
    notes = resizeNotes(notes, ids, plan.resizeBeats);
    applied.push(`length ${plan.resizeBeats > 0 ? '+' : ''}${plan.resizeBeats}`);
  }
  if (plan.hand) {
    const ids = target.size > 0 ? target : new Set(notes.map((n) => n.id));
    notes = setHand(notes, ids, plan.hand);
    applied.push(`hand ${plan.hand}`);
  }
  if (plan.quantizeGrid) {
    const ids = target.size > 0 ? target : new Set(notes.map((n) => n.id));
    notes = quantizeNotes(notes, ids, plan.quantizeGrid);
    applied.push(`quantize 1/${Math.round(4 / plan.quantizeGrid)}`);
  }
  if (plan.velocity) {
    const ids = target.size > 0 ? target : new Set(notes.map((n) => n.id));
    notes = setVelocity(notes, ids, plan.velocity);
    applied.push(`velocity ${plan.velocity}`);
  }

  // Bare "delete" with a selection and no other action
  if (
    applied.length === 0 &&
    selection.size > 0 &&
    !plan.quantizeGrid &&
    !plan.velocity
  ) {
    notes = deleteNotes(notes, selection);
    applied.push('deleted selection');
  }

  return { song: notes === song.notes ? song : withNotes(song, notes), applied };
}
