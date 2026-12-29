import type { FingerNumber, Hand, NoteEvent } from '../types/music';
import { isBlackKey } from './pianoLayout';

/**
 * Ergonomic semitone span bounds for anatomical finger pairs (lo < hi, 1=thumb .. 5=pinky).
 * [minComfort, ideal, maxComfort, maxStretch]
 */
const PAIR_SPAN: Record<string, readonly [number, number, number, number]> = {
  '1-2': [1, 3, 6, 8],
  '1-3': [2, 5, 8, 10],
  '1-4': [3, 6, 9, 12],
  '1-5': [5, 8, 12, 14],
  '2-3': [1, 2, 3, 5],
  '2-4': [2, 3, 5, 7],
  '2-5': [3, 5, 7, 9],
  '3-4': [1, 2, 3, 4],
  '3-5': [2, 3, 5, 7],
  '4-5': [1, 2, 3, 5],
};

/** Neutral semitone distance from thumb (finger 1) in a relaxed five-finger hand shape. */
const THUMB_OFFSET: Record<FingerNumber, number> = {
  1: 0,
  2: 2,
  3: 4,
  4: 5.5,
  5: 7.5,
};

const ALL_FINGERS: readonly FingerNumber[] = [1, 2, 3, 4, 5];

/** Precomputed combinations C(5, k) in ascending anatomical order (1..5). */
function combinations(k: number): FingerNumber[][] {
  const out: FingerNumber[][] = [];
  const walk = (startIdx: number, cur: FingerNumber[]) => {
    if (cur.length === k) {
      out.push([...cur]);
      return;
    }
    for (let i = startIdx; i < ALL_FINGERS.length; i++) {
      cur.push(ALL_FINGERS[i]);
      walk(i + 1, cur);
      cur.pop();
    }
  };
  walk(0, []);
  return out;
}

const COMBOS: Record<number, FingerNumber[][]> = {
  1: combinations(1),
  2: combinations(2),
  3: combinations(3),
  4: combinations(4),
  5: combinations(5),
};

interface NoteCluster {
  startBeat: number;
  endBeat: number;
  /** Distinct transposed MIDI pitches sorted ascending */
  pitches: number[];
  /** Original NoteEvent IDs belonging to each pitch index */
  noteIdsByPitch: string[][];
  /** If any note already specifies an explicit finger, record it by pitch index */
  fixedFingerByPitch: Array<FingerNumber | undefined>;
}

/**
 * Evaluates biomechanical comfort of assigning `fingers` (ordered by ascending pitch)
 * to `pitches` (sorted ascending) for a single hand. Lower cost = more natural.
 */
function chordLocalCost(pitches: number[], fingers: FingerNumber[], hand: Hand): number {
  let cost = 0;
  const n = pitches.length;
  const span = n > 1 ? pitches[n - 1] - pitches[0] : 0;

  // Map pairs into anatomical order (1 -> 5) so LH and RH share the same span physics
  for (let i = 0; i < n; i++) {
    const f = fingers[i];
    const p = pitches[i];
    if (isBlackKey(p)) {
      if (f === 1) {
        // Thumb on black key is awkward in chords/runs (less so if every note is black)
        cost += n === 1 ? 1.8 : 2.6;
      } else if (f === 5 && n > 1) {
        cost += 0.9;
      }
    }
    // Slight preference for stronger fingers on single notes
    if (n === 1) {
      if (f === 4) cost += 0.35;
      if (f === 5) cost += 0.7;
    }
  }

  if (n > 1) {
    // Check adjacent and outer finger-pair spans
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const semiDist = pitches[j] - pitches[i];
        const fa = fingers[i];
        const fb = fingers[j];
        const lo = Math.min(fa, fb);
        const hi = Math.max(fa, fb);
        const bounds = PAIR_SPAN[`${lo}-${hi}`];
        if (!bounds) continue;
        const [minC, ideal, maxC, maxS] = bounds;

        // Adjacent pairs matter most; outer pair ensures hand can physically reach
        const weight = j === i + 1 ? 1.4 : i === 0 && j === n - 1 ? 1.6 : 0.45;
        if (semiDist < minC) {
          cost += (minC - semiDist) * 2.2 * weight;
        } else if (semiDist > maxS) {
          cost += ((semiDist - maxS) * 9.0 + 12) * weight;
        } else if (semiDist > maxC) {
          cost += ((semiDist - maxC) * 3.2 + 2.5) * weight;
        } else {
          // Gentle quadratic pull toward the natural span
          const norm = (semiDist - ideal) / Math.max(1, maxC - minC);
          cost += norm * norm * 0.9 * weight;
        }
      }
    }

    // Standard pianistic chord biases for crisp, textbook readability
    const key = fingers.join('-');
    if (n === 2) {
      if (semiSpanClass(span) === '2nd') {
        if ((hand === 'R' && key === '1-2') || (hand === 'L' && key === '2-1')) cost -= 1.2;
      } else if (semiSpanClass(span) === '3rd') {
        if ((hand === 'R' && key === '1-3') || (hand === 'L' && key === '3-1')) cost -= 1.4;
        if ((hand === 'R' && key === '2-4') || (hand === 'L' && key === '4-2')) cost -= 0.4;
      } else if (semiSpanClass(span) === '4th') {
        if ((hand === 'R' && key === '1-4') || (hand === 'L' && key === '4-1')) cost -= 1.1;
        if ((hand === 'R' && key === '1-3') || (hand === 'L' && key === '3-1')) cost -= 0.6;
      } else {
        if ((hand === 'R' && key === '1-5') || (hand === 'L' && key === '5-1')) cost -= 1.8;
      }
    } else if (n === 3) {
      const d0 = pitches[1] - pitches[0];
      const d1 = pitches[2] - pitches[1];
      if (span <= 5) {
        if ((hand === 'R' && key === '1-2-3') || (hand === 'L' && key === '3-2-1')) cost -= 1.2;
      } else if (hand === 'R') {
        if (d0 <= 4 && d1 >= 5 && key === '1-2-5') cost -= 1.5;
        else if (d0 >= 6 && key === '1-2-5') cost -= 0.8;
        else if (key === '1-3-5') cost -= 1.4;
        else if (key === '1-2-5') cost -= 0.5;
      } else {
        // LH: ascending pitches go 5 -> mid -> 1
        if (d0 >= 5 && d1 <= 4 && key === '5-2-1') cost -= 1.5;
        else if (d1 >= 5 && d0 <= 4 && key === '5-3-1') cost -= 1.3;
        else if (key === '5-3-1') cost -= 1.1;
        else if (key === '5-2-1') cost -= 0.6;
      }
    } else if (n === 4) {
      if (span <= 6) {
        if ((hand === 'R' && key === '1-2-3-4') || (hand === 'L' && key === '4-3-2-1')) cost -= 1.0;
      } else if (hand === 'R') {
        if (key === '1-2-3-5') cost -= 0.9;
        if (key === '1-2-4-5') cost -= 0.8;
        if (key === '1-3-4-5') cost -= 0.3;
      } else {
        if (key === '5-3-2-1') cost -= 0.9;
        if (key === '5-4-2-1') cost -= 0.8;
        if (key === '5-4-3-1') cost -= 0.4;
      }
    }
  }

  return cost;
}

function semiSpanClass(span: number): '2nd' | '3rd' | '4th' | '5th+' {
  if (span <= 2) return '2nd';
  if (span <= 4) return '3rd';
  if (span <= 6) return '4th';
  return '5th+';
}

/**
 * Estimates where the hand's thumb (finger 1) rests in MIDI space for continuity scoring.
 */
function estimateThumbAnchor(pitches: number[], fingers: FingerNumber[], hand: Hand): number {
  let sum = 0;
  for (let i = 0; i < pitches.length; i++) {
    const off = THUMB_OFFSET[fingers[i]];
    sum += hand === 'R' ? pitches[i] - off : pitches[i] + off;
  }
  return sum / Math.max(1, pitches.length);
}

function transitionCost(
  prev: NoteCluster,
  prevFingers: FingerNumber[],
  cur: NoteCluster,
  curFingers: FingerNumber[],
  hand: Hand
): number {
  const gapBeats = Math.max(0, cur.startBeat - prev.startBeat);
  const timeWeight = gapBeats > 2.5 ? 0.3 : gapBeats > 1.2 ? 0.65 : 1.0;

  const prevAnchor = estimateThumbAnchor(prev.pitches, prevFingers, hand);
  const curAnchor = estimateThumbAnchor(cur.pitches, curFingers, hand);
  let cost = Math.abs(curAnchor - prevAnchor) * 0.42 * timeWeight;

  // Melody-to-melody fluency rules
  if (prev.pitches.length === 1 && cur.pitches.length === 1) {
    const dp = cur.pitches[0] - prev.pitches[0];
    const pf = prevFingers[0];
    const cf = curFingers[0];

    if (dp === 0) {
      // Repeated same pitch: fine to reuse the same finger (or alternate lightly)
      if (pf !== cf && gapBeats < 0.75) cost += 0.6;
    } else {
      // Avoid using the same finger consecutively on different pitches
      if (pf === cf) cost += gapBeats < 1.5 ? 4.2 : 1.8;

      const absDp = Math.abs(dp);
      const dfAnat = cf - pf; // +1 means moving toward pinky
      const dirOk = hand === 'R' ? (dp > 0 ? dfAnat > 0 : dfAnat < 0) : (dp > 0 ? dfAnat < 0 : dfAnat > 0);
      const absDf = Math.abs(dfAnat);

      if (absDp <= 2) {
        // Stepwise melody strongly favors adjacent fingers in the right direction
        if (dirOk && absDf === 1) cost -= 1.2;
        else if (dirOk && absDf === 2) cost -= 0.2;
        else if (!dirOk && gapBeats < 1.5) {
          // Thumb pass under / cross over is allowed when involving thumb (1)
          if (pf === 1 || cf === 1) cost += 1.4;
          else cost += 4.5;
        }
      } else if (absDp <= 7 && dirOk) {
        const lo = Math.min(pf, cf);
        const hi = Math.max(pf, cf);
        const bounds = PAIR_SPAN[`${lo}-${hi}`];
        if (bounds && absDp <= bounds[2]) {
          cost -= 0.5;
        } else if (bounds && absDp > bounds[3]) {
          cost += 2.2 * timeWeight;
        }
      } else if (absDp <= 7 && !dirOk && gapBeats < 1.5) {
        cost += (pf === 1 || cf === 1 ? 1.8 : 4.0) * timeWeight;
      }
    }
  } else if (
    prev.pitches.length === cur.pitches.length &&
    prev.pitches.every((p, idx) => p === cur.pitches[idx])
  ) {
    // Identical repeated chord keeps identical fingering
    const same = prevFingers.every((f, idx) => f === curFingers[idx]);
    if (same) cost -= 2.5;
    else cost += 2.0;
  }

  return cost;
}

/**
 * Generates candidate fingerings ordered to match `pitches` (sorted ascending).
 * Handles rare 6+ note chords gracefully by distributing across 1..5 / 5..1.
 */
function buildCandidates(cluster: NoteCluster, hand: Hand): FingerNumber[][] {
  const n = cluster.pitches.length;
  if (n <= 0) return [];

  // Clusters are capped at 5 pitches by clusterHandNotes, so every candidate is a
  // strictly-unique 1..5 combination (never two labels on one chord).
  const base: FingerNumber[][] = COMBOS[n].map((combo) =>
    hand === 'R' ? combo : [...combo].reverse()
  );

  // Honor explicit finger overrides if present on imported notes
  const hasFixed = cluster.fixedFingerByPitch.some((f) => f !== undefined);
  if (!hasFixed) return base;

  const filtered = base.filter((cand) =>
    cluster.fixedFingerByPitch.every((f, idx) => f === undefined || cand[idx] === f)
  );
  if (filtered.length > 0) return filtered;

  return [
    base[0].map((fallback, idx) => cluster.fixedFingerByPitch[idx] ?? fallback),
  ];
}

/**
 * Groups notes into simultaneous chord clusters using a FIXED ±30 ms onset window
 * (tempo-independent). Micro-retriggers and bleed notes that stack onto overlapping
 * pitches within this window are deduplicated by pitch, so every simultaneous chord
 * gets strictly unique finger numbers (never "1 1 3 3 4 5" on adjacent notes).
 */
const ONSET_WINDOW_SEC = 0.03;

function noteOnsetSec(n: NoteEvent, secPerBeat: number): number {
  return typeof n.startSec === 'number' && Number.isFinite(n.startSec)
    ? n.startSec
    : n.startBeat * secPerBeat;
}

function clusterHandNotes(
  notes: NoteEvent[],
  transposeSemitones: number,
  secPerBeat: number
): NoteCluster[] {
  const sorted = [...notes].sort((a, b) => a.startBeat - b.startBeat || a.pitch - b.pitch);
  const clusters: NoteCluster[] = [];

  let i = 0;
  while (i < sorted.length) {
    const startTime = noteOnsetSec(sorted[i], secPerBeat);
    const rawGroup: NoteEvent[] = [sorted[i]];
    i++;
    while (
      i < sorted.length &&
      noteOnsetSec(sorted[i], secPerBeat) - startTime <= ONSET_WINDOW_SEC
    ) {
      rawGroup.push(sorted[i]);
      i++;
    }

    // Deduplicate identical pitches inside the same chord cluster
    const byPitch = new Map<number, { ids: string[]; fixed?: FingerNumber }>();
    let endBeat = rawGroup[0].startBeat;
    for (const n of rawGroup) {
      const p = n.pitch + transposeSemitones;
      endBeat = Math.max(endBeat, n.startBeat + n.durationBeats);
      const existing = byPitch.get(p);
      if (existing) {
        existing.ids.push(n.id);
        if (!existing.fixed && n.finger) existing.fixed = n.finger;
      } else {
        byPitch.set(p, { ids: [n.id], fixed: n.finger });
      }
    }

    let pitches = Array.from(byPitch.keys()).sort((a, b) => a - b);
    let noteIdsByPitch = pitches.map((p) => byPitch.get(p)!.ids);
    let fixedFingerByPitch = pitches.map((p) => byPitch.get(p)!.fixed);

    // One hand has only five fingers. For 6+ note clusters (wide voicings or a
    // lingering bleed note) label five evenly-spread chord tones — always
    // including the outer notes — so every simultaneous label stays UNIQUE
    // instead of printing something like "1 1 3 3 4 5".
    if (pitches.length > 5) {
      const n = pitches.length;
      const keepIdx: number[] = [];
      for (let k = 0; k < 5; k++) keepIdx.push(Math.round((k * (n - 1)) / 4));
      const uniqueIdx = Array.from(new Set(keepIdx)).sort((a, b) => a - b);
      pitches = uniqueIdx.map((i) => pitches[i]);
      noteIdsByPitch = uniqueIdx.map((i) => noteIdsByPitch[i]);
      fixedFingerByPitch = uniqueIdx.map((i) => fixedFingerByPitch[i]);
    }

    clusters.push({
      startBeat: rawGroup[0].startBeat,
      endBeat,
      pitches,
      noteIdsByPitch,
      fixedFingerByPitch,
    });
  }

  return clusters;
}

function solveHand(
  notes: NoteEvent[],
  hand: Hand,
  transposeSemitones: number,
  secPerBeat: number,
  out: Map<string, FingerNumber>
): void {
  const clusters = clusterHandNotes(notes, transposeSemitones, secPerBeat);
  if (clusters.length === 0) return;

  const allCands = clusters.map((c) => buildCandidates(c, hand));
  const dpCost: number[][] = [];
  const dpPrev: number[][] = [];

  // Base step
  dpCost.push(allCands[0].map((cand) => chordLocalCost(clusters[0].pitches, cand, hand)));
  dpPrev.push(allCands[0].map(() => -1));

  // Forward pass (Viterbi DP)
  for (let t = 1; t < clusters.length; t++) {
    const curCluster = clusters[t];
    const prevCluster = clusters[t - 1];
    const curCands = allCands[t];
    const prevCands = allCands[t - 1];
    const rowCost: number[] = [];
    const rowPrev: number[] = [];

    for (let j = 0; j < curCands.length; j++) {
      const cand = curCands[j];
      const local = chordLocalCost(curCluster.pitches, cand, hand);
      let bestCost = Infinity;
      let bestPrev = 0;
      for (let k = 0; k < prevCands.length; k++) {
        const total = dpCost[t - 1][k] + transitionCost(prevCluster, prevCands[k], curCluster, cand, hand) + local;
        if (total < bestCost) {
          bestCost = total;
          bestPrev = k;
        }
      }
      rowCost.push(bestCost);
      rowPrev.push(bestPrev);
    }

    dpCost.push(rowCost);
    dpPrev.push(rowPrev);
  }

  // Backtrack best fingering path
  const lastRow = dpCost[dpCost.length - 1];
  let bestIdx = 0;
  for (let j = 1; j < lastRow.length; j++) {
    if (lastRow[j] < lastRow[bestIdx]) bestIdx = j;
  }

  for (let t = clusters.length - 1; t >= 0; t--) {
    const chosen = allCands[t][bestIdx];
    const cluster = clusters[t];
    for (let pIdx = 0; pIdx < cluster.pitches.length; pIdx++) {
      const finger = chosen[pIdx];
      for (const noteId of cluster.noteIdsByPitch[pIdx]) {
        out.set(noteId, finger);
      }
    }
    bestIdx = dpPrev[t][bestIdx];
  }
}

/**
 * Computes ergonomic piano finger numbers (1=thumb .. 5=pinky) for every NoteEvent.
 * Uses the song's transposed pitches so black-key thumb penalties match what you actually play.
 * Simultaneous chords are clustered with a fixed ±30 ms onset window and deduplicated by
 * pitch, so every simultaneous chord key gets a strictly unique finger number.
 * Any explicit `note.finger` already on a NoteEvent is preserved.
 *
 * `secPerBeat` (default 0.5 = 120 BPM) converts beat positions to seconds for the
 * onset window when a note has no exact `startSec` field.
 */
export function computeSongFingerings(
  notes: NoteEvent[],
  transposeSemitones = 0,
  secPerBeat = 0.5
): Map<string, FingerNumber> {
  const result = new Map<string, FingerNumber>();
  const leftNotes: NoteEvent[] = [];
  const rightNotes: NoteEvent[] = [];

  for (const n of notes) {
    if (n.hand === 'L') leftNotes.push(n);
    else rightNotes.push(n);
  }

  solveHand(leftNotes, 'L', transposeSemitones, secPerBeat, result);
  solveHand(rightNotes, 'R', transposeSemitones, secPerBeat, result);
  return result;
}
