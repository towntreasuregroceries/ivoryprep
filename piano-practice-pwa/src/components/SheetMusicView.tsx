import React, { useMemo, useRef, useEffect } from 'react';
import type { SongData } from '../types/music';
import {
  BASS_FLAT_STEPS,
  BASS_SHARP_STEPS,
  TREBLE_FLAT_STEPS,
  TREBLE_SHARP_STEPS,
  formatChordSymbol,
  getBeatsPerBar,
  keySignatureAccidentals,
  midiToStaffPosition,
  transposePc,
} from '../music/theory';

interface SheetMusicViewProps {
  song: SongData;
  currentBeat: number;
  transposeSemitones: number;
  loopEnabled: boolean;
  loopStartBeat: number;
  loopEndBeat: number;
  muteLH: boolean;
  muteRH: boolean;
  onSeekBeat: (beat: number) => void;
  /** Score editing: selected note ids render with a teal ring */
  selectedNoteIds?: Set<string>;
  /** Click a chord column to select every note in it (shift = add) */
  onSelectNotes?: (ids: string[], additive: boolean) => void;
}

// Refined compact engraving proportions with generous chord-symbol headroom
const LINE_GAP = 7.5;
const HALF_STEP = LINE_GAP / 2;
const TREBLE_TOP_Y = 78;  // F5 (step 38) — plenty of headroom below chord & 8va lanes
const BASS_TOP_Y = 152;   // A3 (step 24)
const BAR_WIDTH = 204;
const SVG_HEIGHT = 228;
const QUANTIZE_GRID = 0.25; // Sixteenth-note visual grid (preserves runs & inner entrances)
const DYNAMIC_LABELS = ['pp', 'p', 'mp', 'mf', 'f', 'ff'] as const;

function stepToTrebleY(step: number): number {
  return TREBLE_TOP_Y + (38 - step) * HALF_STEP;
}

function stepToBassY(step: number): number {
  return BASS_TOP_Y + (24 - step) * HALF_STEP;
}

function snapBeat(beat: number): number {
  return Math.round(beat / QUANTIZE_GRID) * QUANTIZE_GRID;
}

export const SheetMusicView: React.FC<SheetMusicViewProps> = ({
  song,
  currentBeat,
  transposeSemitones,
  loopEnabled,
  loopStartBeat,
  loopEndBeat,
  muteLH,
  muteRH,
  onSeekBeat,
  selectedNoteIds,
  onSelectNotes,
}) => {
  const scrollerRef = useRef<HTMLDivElement | null>(null);
  const [sigNum, sigDen] = song.timeSignature;
  const beatsPerBar = getBeatsPerBar(song.timeSignature);
  const barCount = Math.max(1, Math.ceil(song.totalBeats / beatsPerBar));
  const targetKeyPc = transposePc(song.keyPc, transposeSemitones);
  const sigCount = keySignatureAccidentals(targetKeyPc, song.keyMinor);
  const absSig = Math.abs(sigCount);
  const timeSigX = 54 + absSig * 7 + (absSig > 0 ? 5 : 0);
  const clefMargin = Math.max(106, timeSigX + (sigNum >= 10 ? 28 : 22));
  const pxPerBeat = BAR_WIDTH / beatsPerBar;
  const totalWidth = clefMargin + barCount * BAR_WIDTH + 28;

  const beatToX = (beat: number) => clefMargin + beat * pxPerBeat;

  const playheadX = beatToX(Math.max(0, Math.min(song.totalBeats, currentBeat)));

  // Auto-scroll smoothly to keep the playhead in view
  useEffect(() => {
    const el = scrollerRef.current;
    if (!el) return;
    const targetLeft = playheadX - el.clientWidth * 0.35;
    if (playheadX < el.scrollLeft + 40 || playheadX > el.scrollLeft + el.clientWidth - 80) {
      el.scrollTo({ left: Math.max(0, targetLeft), behavior: 'auto' });
    }
  }, [playheadX]);

  const { chordColumns, beamGroups, graceRenderNotes, dynamicMarks, octaveBrackets } = useMemo(() => {
    const secPerBeat = 60 / Math.max(1, song.bpm);

    // Display-only de-stutter: merge micro-repeated same-pitch fragments (< 0.22 beat gap)
    // so older saved transcriptions & pad shimmer never clutter the engraved staff.
    const sortedRaw = [...song.notes].sort((a, b) => a.startBeat - b.startBeat || a.pitch - b.pitch);
    const cleanedNotes: typeof song.notes = [];
    const lastByPitchHand = new Map<string, (typeof song.notes)[number]>();
    for (const n of sortedRaw) {
      const k = `${n.hand}-${n.pitch}`;
      const prev = lastByPitchHand.get(k);
      if (prev) {
        const ioi = n.startBeat - prev.startBeat;
        const prevEnd = prev.startBeat + prev.durationBeats;
        const gap = n.startBeat - prevEnd;
        const isDisplayStutter =
          ioi < 0.18 && gap < 0.08 && n.velocity <= prev.velocity + 10;
        if (isDisplayStutter) {
          prev.durationBeats = Math.max(prev.durationBeats, n.startBeat + n.durationBeats - prev.startBeat);
          prev.velocity = Math.max(prev.velocity, n.velocity);
          continue;
        }
      }
      const copy = { ...n };
      cleanedNotes.push(copy);
      lastByPitchHand.set(k, copy);
    }

    const mappedAll = cleanedNotes.map((note) => {
      const pitch = note.pitch + transposeSemitones;
      const isTreble = note.hand === 'R' ? pitch >= 55 : pitch >= 62;
      const isActive =
        currentBeat >= note.startBeat && currentBeat < note.startBeat + Math.max(0.08, note.durationBeats);
      const isMuted = note.hand === 'L' ? muteLH : muteRH;
      const durSec = note.durationBeats * secPerBeat;
      const isGrace = Boolean(note.isGrace) || (durSec >= 0.015 && durSec <= 0.055);
      const qBeat = snapBeat(note.startBeat);
      return { note, pitch, isTreble, isActive, isMuted, isGrace, qBeat };
    });

    type MappedNote = (typeof mappedAll)[number];

    // Separate ornamental grace notes BEFORE quantization so they never crush into chord buckets
    const graceNotesRaw = mappedAll.filter((m) => m.isGrace);
    const mapped = mappedAll.filter((m) => !m.isGrace);

    // Derive relative dynamic markings (pp..ff) from song-wide velocity percentiles per 2-bar phrase
    const dynMarks: Array<{ key: string; x: number; label: string }> = [];
    const velValues = mapped.map((m) => m.note.velocity).sort((a, b) => a - b);
    if (velValues.length >= 6) {
      const pVal = (pct: number) =>
        velValues[Math.min(velValues.length - 1, Math.floor(pct * velValues.length))];
      const thresholds = [pVal(0.14), pVal(0.30), pVal(0.50), pVal(0.70), pVal(0.86)];
      const classify = (v: number): string => {
        let idx = 0;
        for (const t of thresholds) {
          if (v > t) idx++;
        }
        return DYNAMIC_LABELS[idx];
      };
      const phraseBeats = beatsPerBar * 2;
      let lastLabel = '';
      for (let pb = 0; pb < song.totalBeats; pb += phraseBeats) {
        const seg = mapped.filter(
          (m) => m.note.startBeat >= pb && m.note.startBeat < pb + phraseBeats
        );
        if (seg.length === 0) continue;
        // Median velocity of the phrase resists one stray loud bass hit
        const sortedSeg = seg.map((m) => m.note.velocity).sort((a, b) => a - b);
        const medV = sortedSeg[Math.floor(sortedSeg.length / 2)];
        const label = classify(medV);
        if (label !== lastLabel) {
          dynMarks.push({ key: `dyn-${pb}`, x: beatToX(seg[0].qBeat) + 4, label });
          lastLabel = label;
        }
      }
    }

    // Build miniature acciaccatura coordinates tucked cleanly left of each quantized beat
    const graceRenderNotes = graceNotesRaw.map((g, idx) => {
      const is8va = g.isTreble && g.pitch >= 84;
      const displayPitch = is8va ? g.pitch - 12 : g.pitch;
      const pos = midiToStaffPosition(displayPitch, targetKeyPc, song.keyMinor);
      const y = g.isTreble ? stepToTrebleY(pos.step) : stepToBassY(pos.step);
      const anchorX = beatToX(g.qBeat) + 14;
      return {
        key: `gr-${g.note.id}-${idx}`,
        x: anchorX - 9.5,
        y,
        accidental: pos.accidental,
        hand: g.note.hand,
        isActive: g.isActive,
        isMuted: g.isMuted,
      };
    });

    // Group notes quantized to the same sixteenth-note slot on the same staff + hand
    const bucketMap = new Map<string, MappedNote[]>();
    for (const item of mapped) {
      const key = `${item.isTreble ? 'T' : 'B'}-${item.note.hand}-${item.qBeat.toFixed(2)}`;
      const existing = bucketMap.get(key);
      if (existing) {
        existing.push(item);
      } else {
        bucketMap.set(key, [item]);
      }
    }

    interface PositionedNote {
      id: string;
      step: number;
      accidental: string;
      y: number;
      headOffsetX: number;
      accOffsetX: number;
    }

    interface ChordCol {
      key: string;
      qBeat: number;
      barIdx: number;
      halfBarIdx: number;
      maxDuration: number;
      x: number;
      isTreble: boolean;
      hand: 'L' | 'R';
      is8va: boolean;
      stemUp: boolean;
      stemX: number;
      stemY1: number;
      stemY2: number;
      isActive: boolean;
      isMuted: boolean;
      ledgerYs: number[];
      notes: PositionedNote[];
      beamed: boolean;
    }

    const cols: ChordCol[] = Array.from(bucketMap.values()).map((group) => {
      const first = group[0];
      const qBeat = first.qBeat;
      const isTreble = first.isTreble;
      const hand = first.note.hand;
      const barIdx = Math.floor(qBeat / beatsPerBar);
      const halfBarIdx = Math.floor((qBeat % beatsPerBar) / Math.max(1, beatsPerBar / 2));

      // Use 8va display on treble chords reaching C6 (84+) so ledger lines never collide
      // with chord names — but compute it from SUSTAINED notes only (>= ~100 ms). One
      // ghost overtone at C7 (a transient bleed sliver) must never force the whole bar
      // into 8va or produce colliding 8va markings.
      const sustained = group.filter((g) => g.note.durationBeats * secPerBeat >= 0.1);
      const sustainedMaxPitch =
        sustained.length > 0 ? Math.max(...sustained.map((g) => g.pitch)) : -1;
      const is8va = isTreble && sustained.length > 0 && sustainedMaxPitch >= 84;

      // Convert pitches to staff positions (shifted down 1 octave when marked 8va)
      const byStep = new Map<string, { item: MappedNote; step: number; accidental: string }>();
      for (const item of group) {
        const displayPitch = is8va ? item.pitch - 12 : item.pitch;
        const pos = midiToStaffPosition(displayPitch, targetKeyPc, song.keyMinor);
        const k = `${pos.step}:${pos.accidental}`;
        const prev = byStep.get(k);
        if (!prev || item.note.velocity > prev.item.note.velocity) {
          byStep.set(k, { item, step: pos.step, accidental: pos.accidental });
        }
      }

      const unique = Array.from(byStep.values()).sort((a, b) => a.step - b.step);
      const x = beatToX(qBeat) + 14;
      const maxDuration = unique.reduce((m, u) => Math.max(m, u.item.note.durationBeats), 0);
      const isActive = unique.some((u) => u.item.isActive);
      const isMuted = unique.every((u) => u.item.isMuted);

      const avgStep = unique.reduce((s, u) => s + u.step, 0) / unique.length;
      const stemUp = isTreble ? avgStep < 34 : avgStep < 19;
      const stemX = stemUp ? x + 4 : x - 4;

      const positioned: PositionedNote[] = unique.map((u) => ({
        id: u.item.note.id,
        step: u.step,
        accidental: u.accidental,
        y: isTreble ? stepToTrebleY(u.step) : stepToBassY(u.step),
        headOffsetX: 0,
        accOffsetX: 0,
      }));

      // Offset adjacent 2nd/cluster noteheads cleanly
      if (stemUp) {
        for (let i = 1; i < positioned.length; i++) {
          if (positioned[i].step - positioned[i - 1].step <= 1 && positioned[i - 1].headOffsetX === 0) {
            positioned[i].headOffsetX = 7.8;
          }
        }
      } else {
        for (let i = positioned.length - 2; i >= 0; i--) {
          if (positioned[i + 1].step - positioned[i].step <= 1 && positioned[i + 1].headOffsetX === 0) {
            positioned[i].headOffsetX = -7.8;
          }
        }
      }

      // Stagger accidentals horizontally so they don't overlap
      let accCol = 0;
      let lastAccStep = -999;
      for (let i = positioned.length - 1; i >= 0; i--) {
        if (!positioned[i].accidental) continue;
        if (Math.abs(lastAccStep - positioned[i].step) <= 4) {
          accCol = (accCol + 1) % 3;
        } else {
          accCol = 0;
        }
        positioned[i].accOffsetX = accCol * 7.5;
        lastAccStep = positioned[i].step;
      }

      const minY = Math.min(...positioned.map((n) => n.y));
      const maxY = Math.max(...positioned.map((n) => n.y));
      const stemY1 = stemUp ? maxY : minY;
      const stemY2 = stemUp ? minY - 22 : maxY + 22;

      const ledgerSet = new Set<number>();
      for (const n of positioned) {
        if (isTreble) {
          for (let s = 40; s <= n.step; s += 2) ledgerSet.add(stepToTrebleY(s));
          for (let s = 28; s >= n.step; s -= 2) ledgerSet.add(stepToTrebleY(s));
        } else {
          for (let s = 26; s <= n.step; s += 2) ledgerSet.add(stepToBassY(s));
          for (let s = 12; s >= n.step; s -= 2) ledgerSet.add(stepToBassY(s));
        }
      }

      return {
        key: `${hand}-${isTreble ? 'T' : 'B'}-${qBeat.toFixed(2)}`,
        qBeat,
        barIdx,
        halfBarIdx,
        maxDuration,
        x,
        isTreble,
        hand,
        is8va,
        stemUp,
        stemX,
        stemY1,
        stemY2,
        isActive,
        isMuted,
        ledgerYs: Array.from(ledgerSet),
        notes: positioned,
        beamed: false,
      };
    });

    cols.sort((a, b) => a.qBeat - b.qBeat || (a.isTreble === b.isTreble ? 0 : a.isTreble ? -1 : 1));

    // Collapse consecutive 8va columns into single clean dashed spanning brackets (never stacked text!)
    interface OctaveBracket {
      key: string;
      x1: number;
      x2: number;
      y: number;
    }
    const octCols = cols.filter((c) => c.is8va);
    const brackets: OctaveBracket[] = [];
    if (octCols.length > 0) {
      let startCol = octCols[0];
      let endCol = octCols[0];
      let minStemTop = Math.min(TREBLE_TOP_Y - 14, startCol.stemY2 - 6);
      const flushBracket = (idx: number) => {
        brackets.push({
          key: `oct-${idx}`,
          x1: startCol.x - 6,
          x2: endCol.x + 12,
          y: Math.max(46, Math.min(TREBLE_TOP_Y - 16, minStemTop)),
        });
      };
      let bIdx = 0;
      for (let i = 1; i < octCols.length; i++) {
        const cur = octCols[i];
        if (cur.qBeat - endCol.qBeat <= 2.25 && cur.barIdx - endCol.barIdx <= 1) {
          endCol = cur;
          minStemTop = Math.min(minStemTop, cur.stemY2 - 6);
        } else {
          flushBracket(bIdx++);
          startCol = cur;
          endCol = cur;
          minStemTop = Math.min(TREBLE_TOP_Y - 14, cur.stemY2 - 6);
        }
      }
      flushBracket(bIdx);
    }

    // Group consecutive eighth notes inside the same bar/half-bar/staff/hand into clean beams
    interface BeamGroup {
      key: string;
      x1: number;
      y1: number;
      x2: number;
      y2: number;
      color: string;
      muted: boolean;
    }
    const beams: BeamGroup[] = [];
    const byLane = new Map<string, ChordCol[]>();
    for (const col of cols) {
      if (col.maxDuration >= 0.72) continue;
      const laneKey = `${col.barIdx}-${col.halfBarIdx}-${col.isTreble ? 'T' : 'B'}-${col.hand}`;
      const list = byLane.get(laneKey);
      if (list) list.push(col);
      else byLane.set(laneKey, [col]);
    }

    for (const [laneKey, list] of byLane.entries()) {
      if (list.length < 2) continue;
      // Only beam notes spaced cleanly (<= 0.65 beats apart)
      let run: ChordCol[] = [list[0]];
      const flushRun = (idx: number) => {
        if (run.length < 2) {
          run = [];
          return;
        }
        const stemUp = run.filter((c) => c.stemUp).length >= run.length / 2;
        const first = run[0];
        const last = run[run.length - 1];
        // Level or gently sloped beam line
        const rawEndY1 = stemUp
          ? Math.min(...first.notes.map((n) => n.y)) - 22
          : Math.max(...first.notes.map((n) => n.y)) + 22;
        const rawEndY2 = stemUp
          ? Math.min(...last.notes.map((n) => n.y)) - 22
          : Math.max(...last.notes.map((n) => n.y)) + 22;
        const clampedY2 = rawEndY1 + Math.max(-10, Math.min(10, rawEndY2 - rawEndY1));
        const baseY = stemUp
          ? Math.min(rawEndY1, clampedY2)
          : Math.max(rawEndY1, clampedY2);
        const y1 = baseY;
        const y2 = baseY + Math.max(-8, Math.min(8, rawEndY2 - rawEndY1)) * 0.4;

        for (let i = 0; i < run.length; i++) {
          const c = run[i];
          const t = run.length > 1 ? i / (run.length - 1) : 0;
          const beamY = y1 + (y2 - y1) * t;
          c.stemUp = stemUp;
          c.stemX = stemUp ? c.x + 4 : c.x - 4;
          c.stemY1 = stemUp ? Math.max(...c.notes.map((n) => n.y)) : Math.min(...c.notes.map((n) => n.y));
          c.stemY2 = beamY;
          c.beamed = true;
        }
        const muted = run.every((c) => c.isMuted);
        const active = run.some((c) => c.isActive);
        const color = muted
          ? '#b9b2a5'
          : first.hand === 'R'
            ? active
              ? '#0f766e'
              : '#115e59'
            : active
              ? '#b45309'
              : '#92400e';
        beams.push({
          key: `beam-${laneKey}-${idx}`,
          x1: first.stemX,
          y1,
          x2: last.stemX,
          y2,
          color,
          muted,
        });
        run = [];
      };

      let rIdx = 0;
      for (let i = 1; i < list.length; i++) {
        if (list[i].qBeat - list[i - 1].qBeat <= 0.65 && run.length < 4) {
          run.push(list[i]);
        } else {
          flushRun(rIdx++);
          run = [list[i]];
        }
      }
      flushRun(rIdx);
    }

    return {
      chordColumns: cols,
      beamGroups: beams,
      graceRenderNotes,
      dynamicMarks: dynMarks,
      octaveBrackets: brackets,
    };
  }, [song, transposeSemitones, targetKeyPc, currentBeat, muteLH, muteRH, beatsPerBar, clefMargin, pxPerBeat]);

  const handleSvgClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const clickX = e.clientX - rect.left;
    const rawBeat = (clickX - clefMargin) / pxPerBeat;
    const barIdx = Math.max(0, Math.min(barCount - 1, Math.floor(rawBeat / beatsPerBar)));
    onSeekBeat(barIdx * beatsPerBar);
  };

  // Deduplicate/space chord symbols so labels never overlap visually
  const visibleChords = useMemo(() => {
    const out: Array<{ key: string; x: number; sym: string; active: boolean }> = [];
    let lastX = -999;
    song.chords.forEach((chord, idx) => {
      const x = clefMargin + chord.startBeat * pxPerBeat + 6;
      const sym = formatChordSymbol(chord, transposeSemitones, targetKeyPc, song.keyMinor);
      const active =
        currentBeat >= chord.startBeat && currentBeat < chord.startBeat + chord.durationBeats;
      if (x - lastX < 48 && out.length > 0 && out[out.length - 1].sym === sym) {
        return;
      }
      if (x - lastX < 38) {
        return;
      }
      out.push({ key: `ch-${idx}`, x, sym, active });
      lastX = x;
    });
    return out;
  }, [song.chords, song.keyMinor, clefMargin, pxPerBeat, transposeSemitones, targetKeyPc, currentBeat]);

  return (
    <div className="sheet-wrapper">
      <div className="sheet-scroll" ref={scrollerRef}>
        <svg
          width={totalWidth}
          height={SVG_HEIGHT}
          viewBox={`0 0 ${totalWidth} ${SVG_HEIGHT}`}
          className="sheet-svg"
          onClick={handleSvgClick}
        >
          {/* Warm ivory paper background */}
          <rect x={0} y={0} width={totalWidth} height={SVG_HEIGHT} fill="#f7f2e7" />

          {/* Loop region highlight */}
          {loopEnabled && (
            <rect
              x={beatToX(loopStartBeat)}
              y={10}
              width={Math.max(4, (loopEndBeat - loopStartBeat) * pxPerBeat)}
              height={SVG_HEIGHT - 18}
              fill="rgba(45, 169, 159, 0.12)"
              stroke="rgba(45, 169, 159, 0.35)"
              strokeWidth={1}
            />
          )}

          {/* Treble & Bass 5-line staves */}
          {[0, 1, 2, 3, 4].map((i) => (
            <React.Fragment key={i}>
              <line
                x1={14}
                x2={totalWidth - 14}
                y1={TREBLE_TOP_Y + i * LINE_GAP}
                y2={TREBLE_TOP_Y + i * LINE_GAP}
                stroke="#4a4337"
                strokeWidth={0.85}
                opacity={0.7}
              />
              <line
                x1={14}
                x2={totalWidth - 14}
                y1={BASS_TOP_Y + i * LINE_GAP}
                y2={BASS_TOP_Y + i * LINE_GAP}
                stroke="#4a4337"
                strokeWidth={0.85}
                opacity={0.7}
              />
            </React.Fragment>
          ))}

          {/* Left brace line */}
          <line
            x1={14}
            x2={14}
            y1={TREBLE_TOP_Y}
            y2={BASS_TOP_Y + 4 * LINE_GAP}
            stroke="#2e2922"
            strokeWidth={2.2}
          />

          {/* Clef symbols */}
          <text x={19} y={TREBLE_TOP_Y + 26} fontSize={39} fontFamily="Georgia, serif" fill="#2e2922">
            𝄞
          </text>
          <text x={20} y={BASS_TOP_Y + 24} fontSize={31} fontFamily="Georgia, serif" fill="#2e2922">
            𝄢
          </text>

          {/* Key signature accidentals */}
          {sigCount > 0 &&
            TREBLE_SHARP_STEPS.slice(0, sigCount).map((st, idx) => (
              <text key={`ts-${idx}`} x={50 + idx * 7} y={stepToTrebleY(st) + 4} fontSize={11.5} fill="#2e2922">
                ♯
              </text>
            ))}
          {sigCount > 0 &&
            BASS_SHARP_STEPS.slice(0, sigCount).map((st, idx) => (
              <text key={`bs-${idx}`} x={50 + idx * 7} y={stepToBassY(st) + 4} fontSize={11.5} fill="#2e2922">
                ♯
              </text>
            ))}
          {sigCount < 0 &&
            TREBLE_FLAT_STEPS.slice(0, -sigCount).map((st, idx) => (
              <text key={`tf-${idx}`} x={50 + idx * 7} y={stepToTrebleY(st) + 4} fontSize={11.5} fill="#2e2922">
                ♭
              </text>
            ))}
          {sigCount < 0 &&
            BASS_FLAT_STEPS.slice(0, -sigCount).map((st, idx) => (
              <text key={`bf-${idx}`} x={50 + idx * 7} y={stepToBassY(st) + 4} fontSize={11.5} fill="#2e2922">
                ♭
              </text>
            ))}

          {/* Time signature stacked cleanly on both staves */}
          <g fill="#2e2922" fontFamily="Georgia, serif" fontWeight={700} fontSize={15} textAnchor="middle">
            <text x={timeSigX} y={TREBLE_TOP_Y + 13}>{sigNum}</text>
            <text x={timeSigX} y={TREBLE_TOP_Y + 28}>{sigDen}</text>
            <text x={timeSigX} y={BASS_TOP_Y + 13}>{sigNum}</text>
            <text x={timeSigX} y={BASS_TOP_Y + 28}>{sigDen}</text>
          </g>

          {/* Barlines and bar numbers */}
          {Array.from({ length: barCount + 1 }).map((_, barIdx) => {
            const x = clefMargin + barIdx * BAR_WIDTH;
            return (
              <React.Fragment key={`bar-${barIdx}`}>
                <line
                  x1={x}
                  x2={x}
                  y1={TREBLE_TOP_Y}
                  y2={BASS_TOP_Y + 4 * LINE_GAP}
                  stroke="#3b352c"
                  strokeWidth={barIdx === barCount ? 2 : 0.85}
                  opacity={barIdx === barCount ? 0.9 : 0.45}
                />
                {barIdx < barCount && (
                  <text x={x + 4} y={14} fontSize={9.5} fill="#7d7362" fontFamily="system-ui, sans-serif">
                    {barIdx + 1}
                  </text>
                )}
              </React.Fragment>
            );
          })}

          {/* Dedicated Chord Symbol Lane (clear above treble staff) */}
          {visibleChords.map((ch) => (
            <text
              key={ch.key}
              x={ch.x}
              y={30}
              fontSize={12}
              fontWeight={ch.active ? 800 : 700}
              fill={ch.active ? '#0f766e' : '#1f1b16'}
              fontFamily="system-ui, -apple-system, sans-serif"
            >
              {ch.sym}
            </text>
          ))}

          {/* Spanning 8va dashed octave brackets (one clean bracket per high phrase) */}
          {octaveBrackets.map((br) => (
            <g key={br.key} opacity={0.78}>
              <text
                x={br.x1}
                y={br.y + 3}
                fontSize={9.5}
                fontStyle="italic"
                fontWeight={700}
                fill="#5c5346"
                fontFamily="Georgia, serif"
              >
                8va
              </text>
              {br.x2 - br.x1 > 28 && (
                <>
                  <line
                    x1={br.x1 + 19}
                    x2={br.x2}
                    y1={br.y}
                    y2={br.y}
                    stroke="#5c5346"
                    strokeWidth={0.95}
                    strokeDasharray="3,2.5"
                  />
                  <line
                    x1={br.x2}
                    x2={br.x2}
                    y1={br.y}
                    y2={br.y + 6}
                    stroke="#5c5346"
                    strokeWidth={0.95}
                  />
                </>
              )}
            </g>
          ))}

          {/* Expressive Dynamic Markings (pp–ff) between treble & bass staves */}
          {dynamicMarks.map((dm) => (
            <text
              key={dm.key}
              x={dm.x}
              y={(TREBLE_TOP_Y + 4 * LINE_GAP + BASS_TOP_Y) / 2 + 4}
              fontSize={12.5}
              fontFamily="Georgia, serif"
              fontStyle="italic"
              fontWeight={700}
              fill="#3b352c"
              opacity={0.85}
            >
              {dm.label}
            </text>
          ))}

          {/* Beamed eighth/sixteenth-note connectors */}
          {beamGroups.map((beam) => (
            <line
              key={beam.key}
              x1={beam.x1}
              y1={beam.y1}
              x2={beam.x2}
              y2={beam.y2}
              stroke={beam.color}
              strokeWidth={3.1}
              strokeLinecap="butt"
              opacity={beam.muted ? 0.4 : 0.95}
            />
          ))}

          {/* Ornamental Grace Notes (miniature slashed acciaccaturas) */}
          {graceRenderNotes.map((gn) => {
            const gColor = gn.isMuted
              ? '#b9b2a5'
              : gn.hand === 'R'
                ? gn.isActive
                  ? '#0d9488'
                  : '#115e59'
                : gn.isActive
                  ? '#d97706'
                  : '#92400e';
            const gx = gn.x;
            const gy = gn.y;
            return (
              <g key={gn.key} opacity={gn.isMuted ? 0.4 : 0.92}>
                {gn.accidental && (
                  <text x={gx - 7.5} y={gy + 2.5} fontSize={8} fill={gColor} fontWeight={600}>
                    {gn.accidental}
                  </text>
                )}
                <line x1={gx + 2.6} x2={gx + 2.6} y1={gy} y2={gy - 13} stroke={gColor} strokeWidth={0.95} />
                <line x1={gx - 0.5} x2={gx + 6} y1={gy - 5.5} y2={gy - 11.5} stroke={gColor} strokeWidth={0.95} />
                <path
                  d={`M ${gx + 2.6} ${gy - 13} Q ${gx + 6.5} ${gy - 10} ${gx + 5} ${gy - 6}`}
                  fill="none"
                  stroke={gColor}
                  strokeWidth={0.95}
                />
                <ellipse
                  cx={gx}
                  cy={gy}
                  rx={2.8}
                  ry={2.1}
                  transform={`rotate(-18 ${gx} ${gy})`}
                  fill={gColor}
                />
              </g>
            );
          })}

          {/* Grouped Chord Columns */}
          {chordColumns.map((col) => {
            const fill = col.isMuted
              ? '#b9b2a5'
              : col.hand === 'R'
                ? col.isActive
                  ? '#0d9488'
                  : '#115e59'
                : col.isActive
                  ? '#d97706'
                  : '#92400e';
            const isWhole = col.maxDuration >= 3.5;
            const isHollow = col.maxDuration >= 1.75;
            const isDotted =
              (col.maxDuration >= 1.32 && col.maxDuration < 1.75) ||
              (col.maxDuration >= 2.65 && col.maxDuration < 3.5);
            const isEighth = col.maxDuration < 0.72;
            const isSixteenth = col.maxDuration < 0.36;
            const hasRightOffset = col.notes.some((n) => n.headOffsetX > 0);
            const hasLeftOffset = col.notes.some((n) => n.headOffsetX < 0);
            const colSelected =
              !!selectedNoteIds && col.notes.some((n) => selectedNoteIds.has(n.id));

            return (
              <g
                key={col.key}
                opacity={col.isMuted ? 0.42 : 1}
                className={onSelectNotes ? 'note-col clickable' : 'note-col'}
                onClick={
                  onSelectNotes
                    ? (e) => {
                        e.stopPropagation();
                        onSelectNotes(
                          col.notes.map((n) => n.id),
                          e.shiftKey
                        );
                      }
                    : undefined
                }
              >
                {colSelected && (
                  <rect
                    x={col.x - 12}
                    y={Math.min(...col.notes.map((n) => n.y)) - 8}
                    width={24}
                    height={
                      Math.max(...col.notes.map((n) => n.y)) -
                      Math.min(...col.notes.map((n) => n.y)) +
                      16
                    }
                    rx={5}
                    fill="rgba(20, 184, 166, 0.18)"
                    stroke="rgba(20, 184, 166, 0.9)"
                    strokeWidth={1}
                  />
                )}
                {col.ledgerYs.map((ly, li) => (
                  <line
                    key={li}
                    x1={col.x - (hasLeftOffset ? 14 : 7.5)}
                    x2={col.x + (hasRightOffset ? 14 : 7.5)}
                    y1={ly}
                    y2={ly}
                    stroke="#3b352c"
                    strokeWidth={0.85}
                  />
                ))}

                {!isWhole && (
                  <line
                    x1={col.stemX}
                    x2={col.stemX}
                    y1={col.stemY1}
                    y2={col.stemY2}
                    stroke={fill}
                    strokeWidth={1.15}
                  />
                )}

                {/* Individual flag(s) for un-beamed eighth & sixteenth notes */}
                {isEighth && !isWhole && !col.beamed && (
                  <path
                    d={
                      col.stemUp
                        ? `M ${col.stemX} ${col.stemY2} Q ${col.stemX + 6.5} ${col.stemY2 + 5} ${col.stemX + 4} ${col.stemY2 + 12}`
                        : `M ${col.stemX} ${col.stemY2} Q ${col.stemX + 6.5} ${col.stemY2 - 5} ${col.stemX + 4} ${col.stemY2 - 12}`
                    }
                    fill="none"
                    stroke={fill}
                    strokeWidth={1.35}
                    strokeLinecap="round"
                  />
                )}
                {isSixteenth && !isWhole && !col.beamed && (
                  <path
                    d={
                      col.stemUp
                        ? `M ${col.stemX} ${col.stemY2 + 5} Q ${col.stemX + 6.5} ${col.stemY2 + 10} ${col.stemX + 4} ${col.stemY2 + 16}`
                        : `M ${col.stemX} ${col.stemY2 - 5} Q ${col.stemX + 6.5} ${col.stemY2 - 10} ${col.stemX + 4} ${col.stemY2 - 16}`
                    }
                    fill="none"
                    stroke={fill}
                    strokeWidth={1.25}
                    strokeLinecap="round"
                  />
                )}

                {col.notes.map((n) => {
                  const nx = col.x + n.headOffsetX;
                  return (
                    <React.Fragment key={n.id}>
                      {n.accidental && (
                        <text
                          x={col.x - 10 - n.accOffsetX}
                          y={n.y + 3.5}
                          fontSize={10.5}
                          fill={fill}
                          fontWeight={600}
                        >
                          {n.accidental}
                        </text>
                      )}
                      <ellipse
                        cx={nx}
                        cy={n.y}
                        rx={4.3}
                        ry={3.2}
                        transform={`rotate(-18 ${nx} ${n.y})`}
                        fill={isHollow ? '#f7f2e7' : fill}
                        stroke={fill}
                        strokeWidth={isHollow ? 1.5 : 0.7}
                      />
                      {isDotted && (
                        <circle cx={nx + 7.2} cy={n.y - 0.8} r={1.3} fill={fill} />
                      )}
                    </React.Fragment>
                  );
                })}
              </g>
            );
          })}

          {/* Live playhead sweep */}
          <line
            x1={playheadX}
            x2={playheadX}
            y1={12}
            y2={SVG_HEIGHT - 8}
            stroke="#0f766e"
            strokeWidth={2}
          />
          <polygon
            points={`${playheadX - 4.5},12 ${playheadX + 4.5},12 ${playheadX},19`}
            fill="#0f766e"
          />
        </svg>
      </div>
      <div className="sheet-hint">Click any bar to seek</div>
    </div>
  );
};
