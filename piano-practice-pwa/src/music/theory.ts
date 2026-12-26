import type { ChordEvent } from '../types/music';

export const ALL_KEY_PCS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] as const;

const SHARP_NAMES = ['C', 'C♯', 'D', 'D♯', 'E', 'F', 'F♯', 'G', 'G♯', 'A', 'A♯', 'B'];
const FLAT_NAMES = ['C', 'D♭', 'D', 'E♭', 'E', 'F', 'G♭', 'G', 'A♭', 'A', 'B♭', 'B'];
const LETTER_NAMES = ['C', 'D', 'E', 'F', 'G', 'A', 'B'];

/**
 * Preferred spelling for major keys (prefers D♭ over C♯, E♭ over D♯, G♭ over F♯, A♭ over G♯, B♭ over A♯).
 * Matches gigging-pianist expectations when transposing (e.g. C + 1 → D♭ major with flats).
 */
const MAJOR_PREFER_FLATS = new Set([1, 3, 5, 6, 8, 10]);

/**
 * Number of sharps (positive) or flats (negative) for major key pitch class.
 */
export const MAJOR_KEY_SIG: Record<number, number> = {
  0: 0,   // C
  1: -5,  // Db
  2: 2,   // D
  3: -3,  // Eb
  4: 4,   // E
  5: -1,  // F
  6: -6,  // Gb
  7: 1,   // G
  8: -4,  // Ab
  9: 3,   // A
  10: -2, // Bb
  11: 5,  // B
};

/**
 * Relative major pitch class for a minor key tonic.
 */
export function keyPreferFlats(keyPc: number, keyMinor = false): boolean {
  const effectiveMajorPc = keyMinor ? (keyPc + 3) % 12 : keyPc;
  return MAJOR_PREFER_FLATS.has(mod12(effectiveMajorPc));
}

export function keySignatureAccidentals(keyPc: number, keyMinor = false): number {
  const effectiveMajorPc = keyMinor ? (keyPc + 3) % 12 : keyPc;
  return MAJOR_KEY_SIG[mod12(effectiveMajorPc)] ?? 0;
}

/**
 * Returns the number of tracked pulse beats per bar.
 * Compound meters (6/8, 9/8, 12/8) use dotted-quarter pulses (2, 3, 4 beats/bar).
 */
export function getBeatsPerBar(timeSignature: [number, number]): number {
  const [num, den] = timeSignature;
  if (den === 8 && num >= 6 && num % 3 === 0) return num / 3;
  return Math.max(1, num);
}

export function mod12(n: number): number {
  return ((n % 12) + 12) % 12;
}

export function transposePc(pc: number, semitones: number): number {
  return mod12(pc + semitones);
}

export function formatPitchClass(pc: number, preferFlats: boolean): string {
  const idx = mod12(pc);
  return preferFlats ? FLAT_NAMES[idx] : SHARP_NAMES[idx];
}

export function formatKeyName(keyPc: number, keyMinor = false): string {
  const preferFlats = keyPreferFlats(keyPc, keyMinor);
  return `${formatPitchClass(keyPc, preferFlats)}${keyMinor ? 'm' : ''}`;
}

export function midiToNoteName(midi: number, preferFlats = false): string {
  const pc = mod12(midi);
  const octave = Math.floor(midi / 12) - 1;
  return `${formatPitchClass(pc, preferFlats)}${octave}`;
}

export function midiToFreq(midi: number): number {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

/**
 * Formats a chord event transposed by `semitones` with proper enharmonic spelling
 * for the target key signature.
 */
export function formatChordSymbol(
  chord: ChordEvent,
  semitones: number,
  targetKeyPc: number,
  keyMinor = false
): string {
  const preferFlats = keyPreferFlats(targetKeyPc, keyMinor);
  const root = formatPitchClass(transposePc(chord.rootPc, semitones), preferFlats);
  const bass =
    chord.bassPc !== undefined
      ? `/${formatPitchClass(transposePc(chord.bassPc, semitones), preferFlats)}`
      : '';
  return `${root}${chord.quality}${bass}`;
}

/**
 * Returns chord tone pitch classes (transposed) for live chord-chip display.
 */
export function getChordTonePcs(chord: ChordEvent, semitones: number): number[] {
  const root = transposePc(chord.rootPc, semitones);
  const q = chord.quality.toLowerCase();
  let intervals = [0, 4, 7];

  if (q === 'dim7') intervals = [0, 3, 6, 9];
  else if (q.startsWith('m7b5') || q.startsWith('ø')) intervals = [0, 3, 6, 10];
  else if (q.startsWith('dim')) intervals = [0, 3, 6];
  else if (q.startsWith('aug')) intervals = [0, 4, 8];
  else if (q === '7sus4') intervals = [0, 5, 7, 10];
  else if (q.startsWith('sus4')) intervals = [0, 5, 7];
  else if (q.startsWith('sus2')) intervals = [0, 2, 7];
  else if (q === '6/9') intervals = [0, 4, 7, 9, 2];
  else if (q.startsWith('maj9')) intervals = [0, 4, 7, 11, 2];
  else if (q.startsWith('maj7')) intervals = [0, 4, 7, 11];
  else if (q.startsWith('m11')) intervals = [0, 3, 7, 10, 2, 5];
  else if (q.startsWith('m9')) intervals = [0, 3, 7, 10, 2];
  else if (q.startsWith('m7')) intervals = [0, 3, 7, 10];
  else if (q.startsWith('m6')) intervals = [0, 3, 7, 9];
  else if (q.startsWith('m')) intervals = [0, 3, 7];
  else if (q === '7b9') intervals = [0, 4, 7, 10, 1];
  else if (q === '7#9') intervals = [0, 4, 7, 10, 3];
  else if (q.startsWith('13')) intervals = [0, 4, 7, 10, 2, 9];
  else if (q.startsWith('11')) intervals = [0, 4, 7, 10, 2, 5];
  else if (q.startsWith('9')) intervals = [0, 4, 7, 10, 2];
  else if (q.startsWith('7')) intervals = [0, 4, 7, 10];
  else if (q.startsWith('6')) intervals = [0, 4, 7, 9];
  else if (q.includes('add9')) intervals = [0, 4, 7, 2];

  return intervals.map((i) => mod12(root + i));
}

/**
 * Converts a MIDI pitch to a diatonic staff step (C4 = 28) plus accidental glyph
 * relative to the given key signature.
 */
const DIATONIC_SHARP: Array<[number, number]> = [
  [0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [3, 0],
  [3, 1], [4, 0], [4, 1], [5, 0], [5, 1], [6, 0],
];
const DIATONIC_FLAT: Array<[number, number]> = [
  [0, 0], [1, -1], [1, 0], [2, -1], [2, 0], [3, 0],
  [4, -1], [4, 0], [5, -1], [5, 0], [6, -1], [6, 0],
];

// Order of sharps/flats in key signatures as diatonic pitch classes (0=C .. 6=B)
const SHARP_ORDER_LETTERS = [3, 0, 4, 1, 5, 2, 6]; // F C G D A E B
const FLAT_ORDER_LETTERS = [6, 2, 5, 1, 4, 0, 3];  // B E A D G C F

export interface StaffPosition {
  /** Diatonic step: C4 = 28, D4 = 29, E4 = 30, ... */
  step: number;
  /** Letter name C..B */
  letter: string;
  /** Accidental to display relative to key signature: '' | '♯' | '♭' | '♮' */
  accidental: string;
}

export function midiToStaffPosition(
  midi: number,
  keyPc: number,
  keyMinor = false
): StaffPosition {
  const preferFlats = keyPreferFlats(keyPc, keyMinor);
  const sigCount = keySignatureAccidentals(keyPc, keyMinor);
  const pc = mod12(midi);
  const octave = Math.floor(midi / 12) - 1;
  const [letterIdx, actualAlter] = preferFlats ? DIATONIC_FLAT[pc] : DIATONIC_SHARP[pc];

  // Expected alteration from the key signature
  let keyAlter = 0;
  if (sigCount > 0 && SHARP_ORDER_LETTERS.slice(0, sigCount).includes(letterIdx)) {
    keyAlter = 1;
  } else if (sigCount < 0 && FLAT_ORDER_LETTERS.slice(0, -sigCount).includes(letterIdx)) {
    keyAlter = -1;
  }

  let accidental = '';
  if (actualAlter !== keyAlter) {
    if (actualAlter === 1) accidental = '♯';
    else if (actualAlter === -1) accidental = '♭';
    else accidental = '♮';
  }

  return {
    step: octave * 7 + letterIdx,
    letter: LETTER_NAMES[letterIdx],
    accidental,
  };
}

/** Treble clef key-signature staff steps (from F5 line) */
export const TREBLE_SHARP_STEPS = [38, 35, 39, 36, 33, 37, 34]; // F5 C5 G5 D5 A4 E5 B4
export const TREBLE_FLAT_STEPS = [34, 37, 33, 36, 32, 35, 31];  // B4 E5 A4 D5 G4 C5 F4

/** Bass clef key-signature staff steps (from A3 line) */
export const BASS_SHARP_STEPS = [24, 21, 25, 22, 19, 23, 20];   // F3 C3 G3 D3 A2 E3 B2
export const BASS_FLAT_STEPS = [20, 23, 19, 22, 18, 21, 17];    // B2 E3 A2 D3 G2 C3 F2
