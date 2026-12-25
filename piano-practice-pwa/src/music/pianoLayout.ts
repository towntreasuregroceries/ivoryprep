import type { KeyboardRange, NoteEvent } from '../types/music';

const BLACK_PCS = new Set([1, 3, 6, 8, 10]);

export function isBlackKey(midi: number): boolean {
  return BLACK_PCS.has(((midi % 12) + 12) % 12);
}

export interface KeyLayout {
  midi: number;
  isBlack: boolean;
  /** X position normalized 0..1 of the total keyboard width */
  x: number;
  /** Width normalized 0..1 of the total keyboard width */
  width: number;
}

export interface KeyboardBounds {
  minMidi: number;
  maxMidi: number;
}

export function resolveKeyboardBounds(
  range: KeyboardRange,
  notes: NoteEvent[],
  transposeSemitones: number
): KeyboardBounds {
  if (range === '88') return { minMidi: 21, maxMidi: 108 }; // A0 - C8
  if (range === '61') return { minMidi: 36, maxMidi: 96 };  // C2 - C7
  if (range === '49') return { minMidi: 36, maxMidi: 84 };  // C2 - C6

  // 'fit': wrap around the song's note span with a comfortable margin
  if (notes.length === 0) return { minMidi: 36, maxMidi: 84 };

  let low = Infinity;
  let high = -Infinity;
  for (const n of notes) {
    const p = n.pitch + transposeSemitones;
    if (p < low) low = p;
    if (p > high) high = p;
  }

  // Pad by a few keys and snap to white keys
  low = Math.max(21, low - 4);
  high = Math.min(108, high + 4);
  while (isBlackKey(low) && low > 21) low--;
  while (isBlackKey(high) && high < 108) high++;

  // Keep at least ~2.5 octaves visible
  if (high - low < 31) {
    const center = Math.round((low + high) / 2);
    low = Math.max(21, center - 16);
    high = Math.min(108, center + 16);
    while (isBlackKey(low) && low > 21) low--;
    while (isBlackKey(high) && high < 108) high++;
  }

  return { minMidi: low, maxMidi: high };
}

/**
 * Computes pixel-aligned normalized geometry for every key in [minMidi, maxMidi].
 * Shared identically between PianoRollCanvas and DigitalPiano.
 */
export function buildKeyLayouts(minMidi: number, maxMidi: number): KeyLayout[] {
  const whiteMidis: number[] = [];
  for (let m = minMidi; m <= maxMidi; m++) {
    if (!isBlackKey(m)) whiteMidis.push(m);
  }
  const whiteCount = Math.max(1, whiteMidis.length);
  const whiteW = 1 / whiteCount;
  const blackW = whiteW * 0.62;

  const whiteIndexByMidi = new Map<number, number>();
  whiteMidis.forEach((m, idx) => whiteIndexByMidi.set(m, idx));

  const layouts: KeyLayout[] = [];
  for (let m = minMidi; m <= maxMidi; m++) {
    if (!isBlackKey(m)) {
      const idx = whiteIndexByMidi.get(m)!;
      layouts.push({
        midi: m,
        isBlack: false,
        x: idx * whiteW,
        width: whiteW,
      });
    } else {
      // Position centered on the boundary after the preceding white key
      const prevWhiteIdx = whiteIndexByMidi.get(m - 1);
      const base = prevWhiteIdx !== undefined ? (prevWhiteIdx + 1) * whiteW : 0;
      layouts.push({
        midi: m,
        isBlack: true,
        x: base - blackW / 2,
        width: blackW,
      });
    }
  }
  return layouts;
}
