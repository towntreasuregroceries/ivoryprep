import React, { useMemo, useRef, useEffect } from 'react';
import type { SongData } from '../types/music';
import {
  BASS_FLAT_STEPS,
  BASS_SHARP_STEPS,
  TREBLE_FLAT_STEPS,
  TREBLE_SHARP_STEPS,
  formatChordSymbol,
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
}

// Refined compact engraving proportions with generous chord-symbol headroom
const LINE_GAP = 7.5;
const HALF_STEP = LINE_GAP / 2;
const TREBLE_TOP_Y = 74;  // F5 (step 38) — plenty of headroom below chord lane
const BASS_TOP_Y = 148;   // A3 (step 24)
const BAR_WIDTH = 204;
const CLEF_MARGIN = 104;
const SVG_HEIGHT = 224;
const QUANTIZE_GRID = 0.5; // Eighth-note visual grid (playback/roll keep raw human timing)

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
}) => {
  const scrollerRef = useRef<HTMLDivElement | null>(null);
  const beatsPerBar = song.timeSignature[0];
  const barCount = Math.max(1, Math.ceil(song.totalBeats / beatsPerBar));
  const targetKeyPc = transposePc(song.keyPc, transposeSemitones);
  const sigCount = keySignatureAccidentals(targetKeyPc, song.keyMinor);
  const pxPerBeat = BAR_WIDTH / beatsPerBar;
  const totalWidth = CLEF_MARGIN + barCount * BAR_WIDTH + 28;

  const beatToX = (beat: number) => CLEF_MARGIN + beat * pxPerBeat;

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

  const { chordColumns, beamGroups } = useMemo(() => {
    const mapped = song.notes.map((note) => {
      const pitch = note.pitch + transposeSemitones;
      const isTreble = note.hand === 'R' ? pitch >= 55 : pitch >= 62;
      const isActive =
        currentBeat >= note.startBeat && currentBeat < note.startBeat + note.durationBeats;
      const isMuted = note.hand === 'L' ? muteLH : muteRH;
      const qBeat = snapBeat(note.startBeat);
      return { note, pitch, isTreble, isActive, isMuted, qBeat };
    });

    type MappedNote = (typeof mapped)[number];

    // Group notes quantized to the same eighth-note slot on the same staff + hand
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
      const halfBarIdx = Math.floor((qBeat % beatsPerBar) / 2);

      // Use 8va display on treble chords reaching C6 (84+) so ledger lines never collide with chord names
      const maxPitch = Math.max(...group.map((g) => g.pitch));
      const is8va = isTreble && maxPitch >= 84;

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

    return { chordColumns: cols, beamGroups: beams };
  }, [song, transposeSemitones, targetKeyPc, currentBeat, muteLH, muteRH, beatsPerBar]);

  const handleSvgClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const clickX = e.clientX - rect.left;
    const rawBeat = (clickX - CLEF_MARGIN) / pxPerBeat;
    const barIdx = Math.max(0, Math.min(barCount - 1, Math.floor(rawBeat / beatsPerBar)));
    onSeekBeat(barIdx * beatsPerBar);
  };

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

          {/* Barlines and bar numbers */}
          {Array.from({ length: barCount + 1 }).map((_, barIdx) => {
            const x = CLEF_MARGIN + barIdx * BAR_WIDTH;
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
          {song.chords.map((chord, idx) => {
            const x = beatToX(chord.startBeat) + 6;
            const sym = formatChordSymbol(chord, transposeSemitones, targetKeyPc, song.keyMinor);
            const active =
              currentBeat >= chord.startBeat && currentBeat < chord.startBeat + chord.durationBeats;
            return (
              <text
                key={`ch-${idx}`}
                x={x}
                y={30}
                fontSize={12}
                fontWeight={active ? 800 : 700}
                fill={active ? '#0f766e' : '#1f1b16'}
                fontFamily="system-ui, -apple-system, sans-serif"
              >
                {sym}
              </text>
            );
          })}

          {/* Beamed eighth-note connectors */}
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
            const isEighth = col.maxDuration < 0.72;
            const hasRightOffset = col.notes.some((n) => n.headOffsetX > 0);
            const hasLeftOffset = col.notes.some((n) => n.headOffsetX < 0);

            return (
              <g key={col.key} opacity={col.isMuted ? 0.42 : 1}>
                {col.is8va && (
                  <text
                    x={col.x - 6}
                    y={Math.min(TREBLE_TOP_Y - 12, col.stemY2 - 6)}
                    fontSize={9}
                    fontStyle="italic"
                    fontWeight={600}
                    fill="#6b6254"
                    fontFamily="Georgia, serif"
                  >
                    8va
                  </text>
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

                {/* Only draw an individual flag for un-beamed eighth notes */}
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
