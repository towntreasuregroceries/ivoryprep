import type { ChordEvent, NoteEvent, SongData } from '../types/music';

function n(
  id: string,
  pitch: number,
  startBeat: number,
  durationBeats: number,
  hand: 'L' | 'R',
  velocity = 88
): NoteEvent {
  return { id, pitch, startBeat, durationBeats, velocity, hand };
}

function buildBallad(): SongData {
  const chords: ChordEvent[] = [
    { startBeat: 0, durationBeats: 4, rootPc: 0, quality: 'maj7' },
    { startBeat: 4, durationBeats: 4, rootPc: 9, quality: 'm7' },
    { startBeat: 8, durationBeats: 4, rootPc: 5, quality: 'maj7' },
    { startBeat: 12, durationBeats: 4, rootPc: 7, quality: '7sus4' },
    { startBeat: 16, durationBeats: 4, rootPc: 0, quality: 'add9', bassPc: 4 },
    { startBeat: 20, durationBeats: 4, rootPc: 5, quality: 'maj7' },
    { startBeat: 24, durationBeats: 4, rootPc: 2, quality: 'm7' },
    { startBeat: 28, durationBeats: 4, rootPc: 7, quality: '7' },
  ];

  const notes: NoteEvent[] = [];
  let i = 0;
  const addLH = (pitches: number[], beat: number, dur: number, vel = 76) => {
    pitches.forEach((p, idx) => notes.push(n(`b-l-${i++}`, p, beat + idx * 0.02, dur, 'L', vel)));
  };
  const addRH = (p: number, beat: number, dur: number, vel = 94) => {
    notes.push(n(`b-r-${i++}`, p, beat, dur, 'R', vel));
  };

  // Bar 1: Cmaj7
  addLH([48, 55, 59], 0, 3.8);
  addRH(64, 0, 1.5); addRH(67, 1.5, 0.5); addRH(71, 2, 1.0); addRH(72, 3, 1.0);
  // Bar 2: Am7
  addLH([45, 52, 55], 4, 3.8);
  addRH(71, 4, 1.0); addRH(67, 5, 1.0); addRH(64, 6, 1.5); addRH(62, 7.5, 0.5);
  // Bar 3: Fmaj7
  addLH([41, 48, 52], 8, 3.8);
  addRH(64, 8, 1.0); addRH(69, 9, 1.0); addRH(72, 10, 1.5); addRH(69, 11.5, 0.5);
  // Bar 4: G7sus4
  addLH([43, 50, 53], 12, 3.8);
  addRH(67, 12, 1.5); addRH(65, 13.5, 0.5); addRH(62, 14, 1.8);
  // Bar 5: Cadd9/E
  addLH([40, 48, 55], 16, 3.8);
  addRH(67, 16, 1.0); addRH(74, 17, 1.0); addRH(72, 18, 1.0); addRH(71, 19, 1.0);
  // Bar 6: Fmaj7
  addLH([41, 48, 52], 20, 3.8);
  addRH(69, 20, 1.5); addRH(67, 21.5, 0.5); addRH(64, 22, 1.8);
  // Bar 7: Dm7
  addLH([38, 45, 50], 24, 3.8);
  addRH(65, 24, 1.0); addRH(69, 25, 1.0); addRH(72, 26, 1.0); addRH(69, 27, 1.0);
  // Bar 8: G7 -> resolves
  addLH([43, 47, 53], 28, 3.8);
  addRH(67, 28, 1.0); addRH(65, 29, 1.0); addRH(64, 30, 1.0); addRH(62, 31, 0.9);

  return {
    id: 'demo-warm-ballad',
    title: 'Morning Grace (Warm Ballad)',
    artist: 'IvoryPrep Demo Setlist',
    bpm: 76,
    timeSignature: [4, 4],
    keyPc: 0,
    keyMinor: false,
    totalBeats: 32,
    notes,
    chords,
    source: 'demo',
  };
}

function buildAutumnJazz(): SongData {
  // ii-V-I-IV in Bb major feel (Autumn-inspired groove)
  const chords: ChordEvent[] = [
    { startBeat: 0, durationBeats: 4, rootPc: 0, quality: 'm7' },
    { startBeat: 4, durationBeats: 4, rootPc: 5, quality: '7' },
    { startBeat: 8, durationBeats: 4, rootPc: 10, quality: 'maj7' },
    { startBeat: 12, durationBeats: 4, rootPc: 3, quality: 'maj7' },
    { startBeat: 16, durationBeats: 4, rootPc: 9, quality: 'm7b5' },
    { startBeat: 20, durationBeats: 4, rootPc: 2, quality: '7' },
    { startBeat: 24, durationBeats: 4, rootPc: 7, quality: 'm7' },
    { startBeat: 28, durationBeats: 4, rootPc: 7, quality: 'm7' },
  ];

  const notes: NoteEvent[] = [];
  let i = 0;
  const addLH = (pitches: number[], beat: number, dur: number, vel = 72) => {
    pitches.forEach((p) => notes.push(n(`j-l-${i++}`, p, beat, dur, 'L', vel)));
  };
  const addRH = (p: number, beat: number, dur: number, vel = 90) => {
    notes.push(n(`j-r-${i++}`, p, beat, dur, 'R', vel));
  };

  // Walking shell voicings + lyrical melody
  addLH([48, 55, 58], 0, 2.5); addLH([48, 58], 3, 0.8);
  addRH(63, 0.5, 0.5); addRH(67, 1, 0.5); addRH(70, 1.5, 1.5); addRH(69, 3.2, 0.7);

  addLH([41, 51, 57], 4, 2.5); addLH([41, 51], 7, 0.8);
  addRH(62, 4.5, 0.5); addRH(65, 5, 0.5); addRH(69, 5.5, 1.5); addRH(67, 7.2, 0.7);

  addLH([46, 53, 57], 8, 2.5); addLH([46, 57], 11, 0.8);
  addRH(60, 8.5, 0.5); addRH(62, 9, 0.5); addRH(67, 9.5, 1.5); addRH(65, 11.2, 0.7);

  addLH([39, 50, 55], 12, 3.5);
  addRH(65, 12, 1.0); addRH(62, 13.5, 0.5); addRH(60, 14, 1.8);

  addLH([45, 51, 55], 16, 2.5); addLH([45, 55], 19, 0.8);
  addRH(62, 16.5, 0.5); addRH(63, 17, 0.5); addRH(67, 17.5, 1.5); addRH(66, 19.2, 0.7);

  addLH([38, 48, 54], 20, 2.5); addLH([38, 54], 23, 0.8);
  addRH(69, 20, 1.0); addRH(67, 21, 0.5); addRH(66, 21.5, 1.0); addRH(62, 22.5, 1.2);

  addLH([43, 50, 53], 24, 3.8);
  addRH(62, 24, 0.75); addRH(65, 25, 0.75); addRH(67, 26, 1.8);

  addLH([43, 50, 53, 58], 28, 3.8);
  addRH(70, 28, 1.5); addRH(67, 29.5, 0.5); addRH(62, 30, 1.8);

  return {
    id: 'demo-autumn-jazz',
    title: 'Autumn Leaves Groove (G minor)',
    artist: 'IvoryPrep Demo Setlist',
    bpm: 112,
    timeSignature: [4, 4],
    keyPc: 7,
    keyMinor: true,
    totalBeats: 32,
    notes,
    chords,
    source: 'demo',
  };
}

function buildSundayGroove(): SongData {
  // Bright pop/gospel groove in Eb major
  const chords: ChordEvent[] = [
    { startBeat: 0, durationBeats: 4, rootPc: 3, quality: 'add9' },
    { startBeat: 4, durationBeats: 4, rootPc: 10, quality: 'add9', bassPc: 2 },
    { startBeat: 8, durationBeats: 4, rootPc: 0, quality: 'm7' },
    { startBeat: 12, durationBeats: 4, rootPc: 8, quality: 'maj7' },
  ];

  const notes: NoteEvent[] = [];
  let i = 0;
  const push = (p: number, b: number, d: number, h: 'L' | 'R', v = 90) =>
    notes.push(n(`g-${i++}`, p, b, d, h, v));

  // Syncopated 16-beat groove
  const groove = [
    { lh: [39, 46, 51], rh: [[63, 67, 74], [67, 70, 75], [63, 67, 70]], rootBeat: 0 },
    { lh: [38, 46, 50], rh: [[62, 65, 72], [65, 70, 74], [62, 65, 70]], rootBeat: 4 },
    { lh: [36, 43, 48], rh: [[63, 67, 70], [67, 70, 74], [63, 67, 72]], rootBeat: 8 },
    { lh: [44, 51, 56], rh: [[63, 67, 72], [63, 68, 72], [67, 70, 75]], rootBeat: 12 },
  ];

  for (const bar of groove) {
    bar.lh.forEach((p) => push(p, bar.rootBeat, 1.8, 'L', 82));
    bar.lh.forEach((p) => push(p, bar.rootBeat + 2.5, 1.3, 'L', 74));

    bar.rh[0].forEach((p) => push(p, bar.rootBeat, 1.2, 'R', 92));
    bar.rh[1].forEach((p) => push(p, bar.rootBeat + 1.5, 1.0, 'R', 88));
    bar.rh[2].forEach((p) => push(p, bar.rootBeat + 2.75, 1.1, 'R', 94));
  }

  return {
    id: 'demo-sunday-groove',
    title: 'Sunday Keys Groove (E♭ major)',
    artist: 'IvoryPrep Demo Setlist',
    bpm: 92,
    timeSignature: [4, 4],
    keyPc: 3,
    keyMinor: false,
    totalBeats: 16,
    notes,
    chords,
    source: 'demo',
  };
}

export const DEMO_REPERTOIRE: SongData[] = [
  buildBallad(),
  buildAutumnJazz(),
  buildSundayGroove(),
];
