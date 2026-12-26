import type { ChordEvent, Hand, NoteEvent, PedalEvent, SongData } from '../types/music';
import { mod12 } from './theory';

/**
 * Minimal, dependency-free Standard MIDI File (.mid) parser with CC64 sustain pedal
 * extraction and a dynamic LH/RH hand splitter.
 */
export async function parseMidiFile(file: File): Promise<SongData> {
  const buf = await file.arrayBuffer();
  const view = new DataView(buf);
  let pos = 0;

  const readStr = (len: number) => {
    let s = '';
    for (let i = 0; i < len && pos + i < view.byteLength; i++) {
      s += String.fromCharCode(view.getUint8(pos + i));
    }
    pos += len;
    return s;
  };
  const readU16 = () => {
    const v = view.getUint16(pos, false);
    pos += 2;
    return v;
  };
  const readU32 = () => {
    const v = view.getUint32(pos, false);
    pos += 4;
    return v;
  };
  const readVLQ = () => {
    let val = 0;
    while (pos < view.byteLength) {
      const b = view.getUint8(pos++);
      val = (val << 7) | (b & 0x7f);
      if ((b & 0x80) === 0) break;
    }
    return val;
  };

  if (readStr(4) !== 'MThd') {
    throw new Error('Not a valid MIDI file (missing MThd header).');
  }
  const headerLen = readU32();
  readU16(); // format
  const trackCount = readU16();
  const division = readU16();
  const ticksPerBeat = division > 0 ? division : 480;
  pos = 8 + headerLen;

  let bpm = 120;
  let timeSignature: [number, number] = [4, 4];
  let keyPc = 0;
  let keyMinor = false;

  interface RawNote {
    pitch: number;
    startTick: number;
    endTick: number;
    velocity: number;
    track: number;
    ch: number;
  }

  interface RawPedalCc {
    tick: number;
    value: number;
    track: number;
    ch: number;
  }

  const rawNotes: RawNote[] = [];
  const rawPedalCcs: RawPedalCc[] = [];

  for (let t = 0; t < trackCount && pos + 8 <= view.byteLength; t++) {
    const chunkId = readStr(4);
    const chunkLen = readU32();
    const trackEnd = Math.min(view.byteLength, pos + chunkLen);
    if (chunkId !== 'MTrk') {
      pos = trackEnd;
      continue;
    }

    let tick = 0;
    let runningStatus = 0;
    const active = new Map<number, { startTick: number; velocity: number }>();

    while (pos < trackEnd) {
      tick += readVLQ();
      if (pos >= trackEnd) break;
      let status = view.getUint8(pos);
      if (status < 0x80) {
        status = runningStatus;
      } else {
        pos++;
        if (status < 0xf0) runningStatus = status;
      }

      if (status === 0xff) {
        const metaType = view.getUint8(pos++);
        const len = readVLQ();
        if (metaType === 0x51 && len === 3) {
          const mpqn =
            (view.getUint8(pos) << 16) |
            (view.getUint8(pos + 1) << 8) |
            view.getUint8(pos + 2);
          if (mpqn > 0) bpm = Math.round(60000000 / mpqn);
        } else if (metaType === 0x58 && len >= 2) {
          timeSignature = [view.getUint8(pos), Math.pow(2, view.getUint8(pos + 1))];
        } else if (metaType === 0x59 && len >= 2) {
          const sf = view.getInt8(pos); // -7..+7
          const mi = view.getUint8(pos + 1);
          keyMinor = mi === 1;
          keyPc = mod12(sf * 7 + (keyMinor ? 9 : 0));
        }
        pos += len;
      } else if (status === 0xf0 || status === 0xf7) {
        const len = readVLQ();
        pos += len;
      } else {
        const type = status & 0xf0;
        const ch = status & 0x0f;
        if (type === 0x90) {
          const pitch = view.getUint8(pos++);
          const vel = view.getUint8(pos++);
          const key = (ch << 8) | pitch;
          if (vel > 0) {
            active.set(key, { startTick: tick, velocity: vel });
          } else {
            const on = active.get(key);
            if (on) {
              rawNotes.push({ pitch, startTick: on.startTick, endTick: tick, velocity: on.velocity, track: t, ch });
              active.delete(key);
            }
          }
        } else if (type === 0x80) {
          const pitch = view.getUint8(pos++);
          pos++; // release vel
          const key = (ch << 8) | pitch;
          const on = active.get(key);
          if (on) {
            rawNotes.push({ pitch, startTick: on.startTick, endTick: tick, velocity: on.velocity, track: t, ch });
            active.delete(key);
          }
        } else if (type === 0xb0) {
          const ccNum = view.getUint8(pos++);
          const ccVal = view.getUint8(pos++);
          if (ccNum === 64) {
            rawPedalCcs.push({ tick, value: ccVal, track: t, ch });
          }
        } else if (type === 0xc0 || type === 0xd0) {
          pos += 1;
        } else {
          pos += 2;
        }
      }
    }
    pos = trackEnd;
  }

  rawNotes.sort((a, b) => a.startTick - b.startTick || a.pitch - b.pitch);
  const maxTick = Math.max(
    rawNotes.reduce((acc, n) => Math.max(acc, n.endTick), 0),
    rawPedalCcs.reduce((acc, c) => Math.max(acc, c.tick), 0)
  );

  // Convert CC64 events into crisp pedal intervals (only 15ms glitch debounce)
  rawPedalCcs.sort((a, b) => a.tick - b.tick);
  const bridgeBeats = (0.015 * bpm) / 60;
  const minPedalBeats = (0.02 * bpm) / 60;
  const rawIntervals: PedalEvent[] = [];
  let downBeat: number | null = null;
  for (const cc of rawPedalCcs) {
    const beat = cc.tick / ticksPerBeat;
    if (cc.value >= 64 && downBeat === null) {
      downBeat = beat;
    } else if (cc.value < 64 && downBeat !== null) {
      if (beat - downBeat >= minPedalBeats) {
        rawIntervals.push({ startBeat: downBeat, endBeat: beat });
      }
      downBeat = null;
    }
  }
  if (downBeat !== null) {
    const endBeat = maxTick / ticksPerBeat;
    if (endBeat - downBeat >= minPedalBeats) {
      rawIntervals.push({ startBeat: downBeat, endBeat });
    }
  }

  const pedalEvents: PedalEvent[] = [];
  for (const iv of rawIntervals) {
    const prev = pedalEvents[pedalEvents.length - 1];
    if (prev && iv.startBeat - prev.endBeat <= bridgeBeats) {
      prev.endBeat = Math.max(prev.endBeat, iv.endBeat);
    } else {
      pedalEvents.push({
        startBeat: Math.round(iv.startBeat * 1000) / 1000,
        endBeat: Math.round(iv.endBeat * 1000) / 1000,
      });
    }
  }

  // Dynamic LH/RH hand splitter (moving center based on rolling pitch distribution)
  let rollingCenter = 60;
  const notes: NoteEvent[] = rawNotes.map((rn, idx) => {
    const startBeat = rn.startTick / ticksPerBeat;
    const durationBeats = Math.max(0.03, (rn.endTick - rn.startTick) / ticksPerBeat);
    let hand: Hand = rn.pitch < rollingCenter ? 'L' : 'R';
    if (rn.pitch <= 52) hand = 'L';
    else if (rn.pitch >= 67) hand = 'R';
    // Gently pull rolling center toward recent midpoint
    rollingCenter = rollingCenter * 0.96 + Math.min(66, Math.max(54, rn.pitch)) * 0.04;
    return {
      id: `midi-${idx}`,
      pitch: rn.pitch,
      startBeat: Math.round(startBeat * 1000) / 1000,
      durationBeats: Math.round(durationBeats * 1000) / 1000,
      sustainBeats: Math.round(durationBeats * 1000) / 1000,
      velocity: rn.velocity,
      hand,
    };
  });

  // Tag short ornamental grace notes (15–55ms) resolving rapidly into a nearby pitch
  const secPerBeat = 60 / Math.max(1, bpm);
  for (let i = 0; i < notes.length; i++) {
    const n = notes[i];
    const durSec = n.durationBeats * secPerBeat;
    if (durSec < 0.015 || durSec > 0.055) continue;
    for (let j = i + 1; j < Math.min(notes.length, i + 8); j++) {
      const nxt = notes[j];
      const gapSec = (nxt.startBeat - n.startBeat) * secPerBeat;
      if (gapSec > 0.14) break;
      if (gapSec < 0.012) continue;
      const nxtDurSec = nxt.durationBeats * secPerBeat;
      const dist = Math.abs(nxt.pitch - n.pitch);
      if (dist >= 1 && dist <= 4 && nxtDurSec >= Math.max(durSec * 1.8, 0.09)) {
        n.isGrace = true;
        break;
      }
    }
  }

  // Apply CC64 sustain pedal extension with tight 25ms catch window & same-pitch re-articulation
  const catchBeats = (0.025 * bpm) / 60;
  const reStrikeGuard = (0.015 * bpm) / 60;
  const maxSustainBeats = (12.0 * bpm) / 60;
  const byPitch = new Map<number, NoteEvent[]>();
  for (const n of notes) {
    const list = byPitch.get(n.pitch) ?? [];
    list.push(n);
    byPitch.set(n.pitch, list);
  }
  for (const list of byPitch.values()) {
    list.sort((a, b) => a.startBeat - b.startBeat);
    for (let i = 0; i < list.length; i++) {
      const n = list[i];
      const keyEnd = n.startBeat + n.durationBeats;
      let susEnd = keyEnd;
      for (const p of pedalEvents) {
        if (p.startBeat <= susEnd + catchBeats && p.endBeat > susEnd) {
          susEnd = p.endBeat;
        }
      }
      if (i + 1 < list.length) {
        const nextStart = list[i + 1].startBeat;
        if (susEnd > nextStart - reStrikeGuard) {
          susEnd = Math.max(keyEnd, nextStart - reStrikeGuard);
        }
      }
      const susBeats = Math.min(maxSustainBeats, Math.max(n.durationBeats, susEnd - n.startBeat));
      n.sustainBeats = Math.round(susBeats * 1000) / 1000;
    }
  }

  const maxBeat = notes.reduce(
    (acc, n) => Math.max(acc, n.startBeat + Math.max(n.durationBeats, n.sustainBeats ?? 0)),
    16
  );
  const beatsPerBar = timeSignature[0];
  const totalBeats = Math.ceil(maxBeat / beatsPerBar) * beatsPerBar;

  // Infer simple bar-level chords from pitch classes sounding in each bar
  const chords: ChordEvent[] = [];
  for (let b = 0; b < totalBeats; b += beatsPerBar) {
    const barNotes = notes.filter(
      (n) =>
        n.startBeat < b + beatsPerBar &&
        n.startBeat + Math.max(n.durationBeats, n.sustainBeats ?? 0) > b + 0.05
    );
    if (barNotes.length === 0) continue;
    const lowNote = barNotes.reduce((a, c) => (a.pitch <= c.pitch ? a : c));
    const rootPc = mod12(lowNote.pitch);
    const pcs = new Set(barNotes.map((n) => mod12(n.pitch)));
    const hasMin3 = pcs.has(mod12(rootPc + 3));
    const hasMaj3 = pcs.has(mod12(rootPc + 4));
    const hasMin7 = pcs.has(mod12(rootPc + 10));
    const hasMaj7 = pcs.has(mod12(rootPc + 11));
    let quality = '';
    if (hasMin3 && !hasMaj3) quality = hasMin7 ? 'm7' : 'm';
    else if (hasMaj7) quality = 'maj7';
    else if (hasMin7) quality = '7';
    chords.push({ startBeat: b, durationBeats: beatsPerBar, rootPc, quality });
  }

  return {
    id: `midi-${Date.now()}`,
    title: file.name.replace(/\.(mid|midi)$/i, ''),
    artist: 'Imported MIDI',
    bpm,
    timeSignature,
    keyPc,
    keyMinor,
    totalBeats,
    notes,
    chords,
    pedalEvents,
    source: 'midi',
  };
}
