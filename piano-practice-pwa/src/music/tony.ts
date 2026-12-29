import type { Hand, NoteEvent, SongData } from '../types/music';
import { getBeatsPerBar } from './theory';
import {
  deleteNotes,
  moveNotes,
  quantizeNotes,
  resizeNotes,
  setHand,
  setVelocity,
  withNotes,
} from './editOps';

/**
 * Tony — the local score-editing assistant.
 *
 * 100% on-device: no API key, no server, no network call, no cost. Tony parses a
 * plain-English instruction into a small typed plan and applies it through the
 * same immutable editOps as manual editing, so every Tony edit is one undo step.
 *
 * Supported phrasing (see TONY_EXAMPLES):
 *   transpose / octave up-down, move earlier-later, longer-shorter,
 *   left hand / right hand, delete bar N, delete grace notes,
 *   remove left/right hand, quantize to 1/8 · 1/16 · 1/32, louder/softer.
 */
export interface TonyPlan {
  dSemitones?: number;
  dBeats?: number;
  resizeBeats?: number;
  hand?: Hand;
  /** Restrict pitch/length ops to one hand (e.g. "drop the left hand an octave") */
  targetHand?: Hand;
  deleteBars?: number[];
  deleteHand?: Hand;
  deleteGrace?: boolean;
  quantizeGrid?: number;
  velocity?: number;
  explanation?: string;
}

/** Shown as tap-to-run suggestions under the Tony input. */
export const TONY_EXAMPLES: readonly string[] = [
  'drop the left hand an octave',
  'transpose up 2',
  'delete bar 8',
  'quantize to 1/16',
  'remove grace notes',
  'softer',
];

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

/** Deterministic local parser. Returns null when nothing recognizable is found. */
export function parseTonyLocally(instruction: string): TonyPlan | null {
  const t = instruction.toLowerCase().trim();
  if (!t) return null;
  const plan: TonyPlan = {};

  // Grace-note cleanup (check before the generic delete rule)
  if (/\b(grace|ornament|acciaccatura)\b/.test(t) && /\b(remove|delete|drop|clean|strip)\b/.test(t)) {
    plan.deleteGrace = true;
    plan.explanation = 'Removed grace notes';
  }

  // "remove the left hand" (delete it) vs "drop the left hand an octave" (move it)
  const handWord = /\b(left|right|lh|rh)\b/.test(t);
  const moveWord = /\b(move|put|assign|switch|send)\b/.test(t);
  const removeWord = /\b(remove|delete|drop|mute|silence|cut)\b/.test(t);
  const pitchWord = /\b(octave|semitone|semitones|key|step|steps|up|down|higher|lower)\b/.test(t);
  if (handWord && removeWord && !moveWord && !pitchWord && !/\bbar\b/.test(t)) {
    plan.deleteHand = /\b(left|lh)\b/.test(t) ? 'L' : 'R';
    plan.explanation = `Removed the ${plan.deleteHand === 'L' ? 'left' : 'right'} hand`;
  }

  // Octave first — "up an octave" must not fall through to the semitone rule
  if (/\boctave\b/.test(t)) {
    const down = /\b(down|lower|beneath|drop|deeper)\b/.test(t);
    plan.dSemitones = down ? -12 : 12;
    if (handWord && plan.deleteHand === undefined) {
      plan.targetHand = /\b(left|lh)\b/.test(t) ? 'L' : 'R';
    }
    plan.explanation = plan.explanation ?? `Moved ${down ? 'down' : 'up'} one octave`;
  } else if (/(transpose|shift|move|up|down|higher|lower)/.test(t)) {
    const up = /\b(up|higher|raise|above)\b/.test(t);
    const down = /\b(down|lower|below|beneath)\b/.test(t);
    if (up || down) {
      const n = Math.abs(parseCount(t, 1)) || 1;
      plan.dSemitones = up && !down ? n : -n;
      if (handWord && plan.deleteHand === undefined) {
        plan.targetHand = /\b(left|lh)\b/.test(t) ? 'L' : 'R';
      }
      plan.explanation = `Transposed ${up && !down ? 'up' : 'down'} ${n} semitone${n === 1 ? '' : 's'}`;
    }
  }

  const barsMatch = t.match(/bars?\s+([\d,\s&and-]+)/);
  if (/\b(delete|remove|erase|cut|clear)\b/.test(t) && barsMatch) {
    const bars = (barsMatch[1].match(/\d+/g) ?? []).map(Number).filter((b) => b > 0);
    if (bars.length > 0) {
      plan.deleteBars = bars;
      plan.explanation = `Deleted bar${bars.length > 1 ? 's' : ''} ${bars.join(', ')}`;
    }
  }

  if (moveWord && handWord) {
    plan.hand = /\b(left|lh)\b/.test(t) ? 'L' : 'R';
    plan.explanation = plan.explanation ?? `Moved the selection to the ${plan.hand === 'L' ? 'left' : 'right'} hand`;
  }

  if (/quantiz/.test(t)) {
    const grid = /32/.test(t)
      ? 0.125
      : /16/.test(t)
        ? 0.25
        : /triplet/.test(t)
          ? 1 / 3
          : 0.5;
    plan.quantizeGrid = grid;
    plan.explanation = `Quantized to the 1/${Math.round(4 / grid)} grid`;
  }

  if (/\b(softer|quieter|lighter|pianissimo|less)\b/.test(t)) {
    plan.velocity = 48;
    plan.explanation = 'Lowered dynamics to mp';
  } else if (/\b(louder|stronger|accent|forte|more)\b/.test(t)) {
    plan.velocity = 96;
    plan.explanation = 'Raised dynamics to mf';
  }

  if (/\b(shorter|staccato|shorten)\b/.test(t)) {
    plan.resizeBeats = -0.25;
    plan.explanation = 'Shortened the selection';
  } else if (/\b(longer|sustain|hold|lengthen)\b/.test(t) && !/\bhand\b/.test(t)) {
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
    plan.targetHand !== undefined ||
    plan.deleteHand !== undefined ||
    plan.deleteGrace ||
    (plan.deleteBars?.length ?? 0) > 0 ||
    plan.quantizeGrid !== undefined ||
    plan.velocity !== undefined;
  return hasAction ? plan : null;
}

/** Bar number (1-based) -> beat span for the song's meter. */
export function barBeatRange(song: SongData, bar: number): { start: number; end: number } {
  const perBar = getBeatsPerBar(song.timeSignature);
  const start = (bar - 1) * perBar;
  return { start, end: start + perBar };
}

/**
 * Apply a plan. Selection-targeted ops hit `selectedIds`; bar/hand ops hit every
 * matching note; when nothing is selected, the ops apply to the whole score.
 */
export function applyTonyPlan(
  song: SongData,
  plan: TonyPlan,
  selectedIds: string[]
): { song: SongData; applied: string[] } {
  const applied: string[] = [];
  let notes: NoteEvent[] = song.notes;
  const selection = new Set(selectedIds);

  // Bar deletion and whole-hand removal are explicit, note-selecting operations.
  const doomed = new Set<string>();
  for (const bar of plan.deleteBars ?? []) {
    const { start, end } = barBeatRange(song, bar);
    for (const n of notes) {
      if (n.startBeat >= start && n.startBeat < end) doomed.add(n.id);
    }
  }
  if (plan.deleteHand) {
    for (const n of notes) {
      if (n.hand === plan.deleteHand) doomed.add(n.id);
    }
  }
  if (plan.deleteGrace) {
    for (const n of notes) {
      if (n.isGrace || n.durationBeats <= 0.15) doomed.add(n.id);
    }
  }

  if (doomed.size > 0) {
    notes = deleteNotes(notes, doomed);
    if ((plan.deleteBars?.length ?? 0) > 0) {
      applied.push(`deleted ${doomed.size} notes in bar ${(plan.deleteBars ?? []).join(', ')}`);
    }
    if (plan.deleteHand) applied.push(`removed ${plan.deleteHand === 'L' ? 'left' : 'right'} hand`);
    if (plan.deleteGrace) {
      applied.push(`removed ${doomed.size} grace note${doomed.size === 1 ? '' : 's'}`);
    }
  }

  const target = selection.size > 0 ? selection : null;
  const ids = (): Set<string> => {
    if (plan.targetHand) {
      const hand = plan.targetHand;
      const handIds = new Set(notes.filter((n) => n.hand === hand).map((n) => n.id));
      return target ? new Set([...target].filter((id) => handIds.has(id))) : handIds;
    }
    return target ?? new Set(notes.map((n) => n.id));
  };

  if (plan.dSemitones) {
    notes = moveNotes(notes, ids(), { dSemitones: plan.dSemitones });
    applied.push(`${plan.dSemitones > 0 ? '+' : ''}${plan.dSemitones} st`);
  }
  if (plan.dBeats) {
    notes = moveNotes(notes, ids(), { dBeats: plan.dBeats });
    applied.push(`${plan.dBeats > 0 ? '+' : ''}${plan.dBeats} beats`);
  }
  if (plan.resizeBeats) {
    notes = resizeNotes(notes, ids(), plan.resizeBeats);
    applied.push(`length ${plan.resizeBeats > 0 ? '+' : ''}${plan.resizeBeats}`);
  }
  if (plan.hand) {
    notes = setHand(notes, ids(), plan.hand);
    applied.push(`hand ${plan.hand}`);
  }
  if (plan.quantizeGrid) {
    notes = quantizeNotes(notes, ids(), plan.quantizeGrid);
    applied.push(`quantize 1/${Math.round(4 / plan.quantizeGrid)}`);
  }
  if (plan.velocity) {
    notes = setVelocity(notes, ids(), plan.velocity);
    applied.push(`velocity ${plan.velocity}`);
  }

  // Bare "delete" with a selection and no other recognized action
  if (applied.length === 0 && selection.size > 0) {
    notes = deleteNotes(notes, selection);
    applied.push('deleted selection');
  }

  return { song: notes === song.notes ? song : withNotes(song, notes), applied };
}
