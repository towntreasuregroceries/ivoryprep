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

const LINE_GAP = 10;
const HALF_STEP = LINE_GAP / 2;
const TREBLE_TOP_Y = 58;  // F5 (step 38)
const BASS_TOP_Y = 140;   // A3 (step 24)
const BAR_WIDTH = 220;
const CLEF_MARGIN = 112;
const SVG_HEIGHT = 216;

function stepToTrebleY(step: number): number {
  return TREBLE_TOP_Y + (38 - step) * HALF_STEP;
}

function stepToBassY(step: number): number {
  return BASS_TOP_Y + (24 - step) * HALF_STEP;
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
  const totalWidth = CLEF_MARGIN + barCount * BAR_WIDTH + 32;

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

  const chordColumns = useMemo(() => {
    const ONSET_GROUP_BEATS = 0.14;
    const mapped = song.notes.map((note) => {
      const pitch = note.pitch + transposeSemitones;
      const pos = midiToStaffPosition(pitch, targetKeyPc, song.keyMinor);
      const isTreble = note.hand === 'R' ? pitch >= 55 : pitch >= 62;
      const y = isTreble ? stepToTrebleY(pos.step) : stepToBassY(pos.step);
      const isActive =
        currentBeat >= note.startBeat && currentBeat < note.startBeat + note.durationBeats;
      const isMuted = note.hand === 'L' ? muteLH : muteRH;
      return { note, pitch, pos, isTreble, y, isActive, isMuted };
    });

    type MappedNote = (typeof mapped)[number];
    interface ChordCol {
      key: string;
      startBeat: number;
      maxDuration: number;
      x: number;
      isTreble: boolean;
      hand: 'L' | 'R';
      stemUp: boolean;
      stemX: number;
      stemY1: number;
      stemY2: number;
      isActive: boolean;
      isMuted: boolean;
      ledgerYs: number[];
      notes: Array<
        MappedNote & {
          headOffsetX: number;
          accOffsetX: number;
        }
      >;
    }

    // Group notes played together on the same staff + hand into one chord column
    const buckets: MappedNote[][] = [];
    const sorted = [...mapped].sort(
      (a, b) =>
        a.note.startBeat - b.note.startBeat ||
        (a.isTreble === b.isTreble ? 0 : a.isTreble ? -1 : 1) ||
        a.note.hand.localeCompare(b.note.hand) ||
        a.pos.step - b.pos.step
    );

    for (const item of sorted) {
      const match = buckets.find((bucket) => {
        const ref = bucket[0];
        return (
          ref.isTreble === item.isTreble &&
          ref.note.hand === item.note.hand &&
          Math.abs(item.note.startBeat - ref.note.startBeat) <= ONSET_GROUP_BEATS
        );
      });
      if (match) {
        match.push(item);
      } else {
        buckets.push([item]);
      }
    }

    return buckets.map((group): ChordCol => {
      // Deduplicate identical diatonic pitch steps with same accidental inside one onset
      const byStep = new Map<string, MappedNote>();
      for (const item of group) {
        const k = `${item.pos.step}:${item.pos.accidental}`;
        const prev = byStep.get(k);
        if (!prev || item.note.velocity > prev.note.velocity) {
          byStep.set(k, item);
        }
      }
      const unique = Array.from(byStep.values()).sort((a, b) => a.pos.step - b.pos.step);

      const startBeat = unique[0].note.startBeat;
      const isTreble = unique[0].isTreble;
      const hand = unique[0].note.hand;
      const x = beatToX(startBeat) + 12;
      const maxDuration = unique.reduce((m, n) => Math.max(m, n.note.durationBeats), 0);
      const isActive = unique.some((n) => n.isActive);
      const isMuted = unique.every((n) => n.isMuted);

      // Standard engraving stem direction: treble/RH usually up unless very high, bass/LH down unless very low
      const avgStep = unique.reduce((s, n) => s + n.pos.step, 0) / unique.length;
      const stemUp = isTreble ? avgStep < 37 : avgStep < 18;
      const stemX = stemUp ? x + 5 : x - 5;

      // Offset adjacent 2nd/cluster noteheads to avoid overlapping blobs
      const positioned = unique.map((item) => ({
        ...item,
        headOffsetX: 0,
        accOffsetX: 0,
      }));
      if (stemUp) {
        for (let i = 1; i < positioned.length; i++) {
          if (
            positioned[i].pos.step - positioned[i - 1].pos.step <= 1 &&
            positioned[i - 1].headOffsetX === 0
          ) {
            positioned[i].headOffsetX = 9.8;
          }
        }
      } else {
        for (let i = positioned.length - 2; i >= 0; i--) {
          if (
            positioned[i + 1].pos.step - positioned[i].pos.step <= 1 &&
            positioned[i + 1].headOffsetX === 0
          ) {
            positioned[i].headOffsetX = -9.8;
          }
        }
      }

      // Stagger accidentals horizontally when two altered notes are close vertically
      let accColumn = 0;
      let lastAccStep = -999;
      for (let i = positioned.length - 1; i >= 0; i--) {
        if (!positioned[i].pos.accidental) continue;
        if (Math.abs(lastAccStep - positioned[i].pos.step) <= 4) {
          accColumn = (accColumn + 1) % 3;
        } else {
          accColumn = 0;
        }
        positioned[i].accOffsetX = accColumn * 9;
        lastAccStep = positioned[i].pos.step;
      }

      const minY = Math.min(...positioned.map((n) => n.y));
      const maxY = Math.max(...positioned.map((n) => n.y));
      const stemY1 = stemUp ? maxY : minY;
      const stemY2 = stemUp ? minY - 26 : maxY + 26;

      // Collect unique ledger lines for the entire chord column
      const ledgerSet = new Set<number>();
      for (const n of positioned) {
        if (isTreble) {
          for (let s = 40; s <= n.pos.step; s += 2) ledgerSet.add(stepToTrebleY(s));
          for (let s = 28; s >= n.pos.step; s -= 2) ledgerSet.add(stepToTrebleY(s));
        } else {
          for (let s = 26; s <= n.pos.step; s += 2) ledgerSet.add(stepToBassY(s));
          for (let s = 12; s >= n.pos.step; s -= 2) ledgerSet.add(stepToBassY(s));
        }
      }

      return {
        key: `${hand}-${isTreble ? 'T' : 'B'}-${unique[0].note.id}`,
        startBeat,
        maxDuration,
        x,
        isTreble,
        hand,
        stemUp,
        stemX,
        stemY1,
        stemY2,
        isActive,
        isMuted,
        ledgerYs: Array.from(ledgerSet),
        notes: positioned,
      };
    });
  }, [song, transposeSemitones, targetKeyPc, currentBeat, muteLH, muteRH]);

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
              y={16}
              width={Math.max(4, (loopEndBeat - loopStartBeat) * pxPerBeat)}
              height={SVG_HEIGHT - 28}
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
                x2={totalWidth - 16}
                y1={TREBLE_TOP_Y + i * LINE_GAP}
                y2={TREBLE_TOP_Y + i * LINE_GAP}
                stroke="#4a4337"
                strokeWidth={1}
                opacity={0.72}
              />
              <line
                x1={14}
                x2={totalWidth - 16}
                y1={BASS_TOP_Y + i * LINE_GAP}
                y2={BASS_TOP_Y + i * LINE_GAP}
                stroke="#4a4337"
                strokeWidth={1}
                opacity={0.72}
              />
            </React.Fragment>
          ))}

          {/* Left brace line */}
          <line x1={14} x2={14} y1={TREBLE_TOP_Y} y2={BASS_TOP_Y + 4 * LINE_GAP} stroke="#2e2922" strokeWidth={2.5} />

          {/* Clef symbols */}
          <text x={20} y={TREBLE_TOP_Y + 34} fontSize={50} fontFamily="Georgia, serif" fill="#2e2922">
            𝄞
          </text>
          <text x={22} y={BASS_TOP_Y + 32} fontSize={40} fontFamily="Georgia, serif" fill="#2e2922">
            𝄢
          </text>

          {/* Key signature accidentals */}
          {sigCount > 0 &&
            TREBLE_SHARP_STEPS.slice(0, sigCount).map((st, idx) => (
              <text
                key={`ts-${idx}`}
                x={58 + idx * 8}
                y={stepToTrebleY(st) + 5}
                fontSize={14}
                fill="#2e2922"
              >
                ♯
              </text>
            ))}
          {sigCount > 0 &&
            BASS_SHARP_STEPS.slice(0, sigCount).map((st, idx) => (
              <text
                key={`bs-${idx}`}
                x={58 + idx * 8}
                y={stepToBassY(st) + 5}
                fontSize={14}
                fill="#2e2922"
              >
                ♯
              </text>
            ))}
          {sigCount < 0 &&
            TREBLE_FLAT_STEPS.slice(0, -sigCount).map((st, idx) => (
              <text
                key={`tf-${idx}`}
                x={58 + idx * 8}
                y={stepToTrebleY(st) + 5}
                fontSize={14}
                fill="#2e2922"
              >
                ♭
              </text>
            ))}
          {sigCount < 0 &&
            BASS_FLAT_STEPS.slice(0, -sigCount).map((st, idx) => (
              <text
                key={`bf-${idx}`}
                x={58 + idx * 8}
                y={stepToBassY(st) + 5}
                fontSize={14}
                fill="#2e2922"
              >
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
                  strokeWidth={barIdx === barCount ? 2.2 : 1}
                  opacity={barIdx === barCount ? 0.9 : 0.45}
                />
                {barIdx < barCount && (
                  <text
                    x={x + 6}
                    y={24}
                    fontSize={10}
                    fill="#7d7362"
                    fontFamily="system-ui, sans-serif"
                  >
                    {barIdx + 1}
                  </text>
                )}
              </React.Fragment>
            );
          })}

          {/* Chord symbols above bars */}
          {song.chords.map((chord, idx) => {
            const x = beatToX(chord.startBeat) + 8;
            const sym = formatChordSymbol(chord, transposeSemitones, targetKeyPc, song.keyMinor);
            const active =
              currentBeat >= chord.startBeat && currentBeat < chord.startBeat + chord.durationBeats;
            return (
              <text
                key={`ch-${idx}`}
                x={x}
                y={38}
                fontSize={12.5}
                fontWeight={active ? 800 : 700}
                fill={active ? '#0f766e' : '#1f1b16'}
                fontFamily="system-ui, -apple-system, sans-serif"
              >
                {sym}
              </text>
            );
          })}

          {/* Grouped Chord Columns (shared stems, staggered 2nds, deduplicated ledger lines) */}
          {chordColumns.map((col) => {
            const fill = col.isMuted
              ? '#b9b2a5'
              : col.hand === 'R'
                ? col.isActive
                  ? '#0f766e'
                  : '#14b8a6'
                : col.isActive
                  ? '#b45309'
                  : '#d97706';
            const isWhole = col.maxDuration >= 3.5;
            const isHollow = col.maxDuration >= 1.75;
            const isEighth = col.maxDuration < 0.72;
            const hasRightOffset = col.notes.some((n) => n.headOffsetX > 0);
            const hasLeftOffset = col.notes.some((n) => n.headOffsetX < 0);

            return (
              <g key={col.key} opacity={col.isMuted ? 0.42 : 1}>
                {col.ledgerYs.map((ly, li) => (
                  <line
                    key={li}
                    x1={col.x - (hasLeftOffset ? 18 : 9)}
                    x2={col.x + (hasRightOffset ? 18 : 9)}
                    y1={ly}
                    y2={ly}
                    stroke="#3b352c"
                    strokeWidth={1}
                  />
                ))}

                {/* Single shared vertical stem for the entire chord */}
                {!isWhole && (
                  <line
                    x1={col.stemX}
                    x2={col.stemX}
                    y1={col.stemY1}
                    y2={col.stemY2}
                    stroke={fill}
                    strokeWidth={1.35}
                  />
                )}

                {/* Subtle eighth-note flag for short notes/chords */}
                {isEighth && !isWhole && (
                  <path
                    d={
                      col.stemUp
                        ? `M ${col.stemX} ${col.stemY2} Q ${col.stemX + 8} ${col.stemY2 + 6} ${col.stemX + 5} ${col.stemY2 + 15}`
                        : `M ${col.stemX} ${col.stemY2} Q ${col.stemX + 8} ${col.stemY2 - 6} ${col.stemX + 5} ${col.stemY2 - 15}`
                    }
                    fill="none"
                    stroke={fill}
                    strokeWidth={1.5}
                    strokeLinecap="round"
                  />
                )}

                {/* Noteheads & staggered accidentals */}
                {col.notes.map((n) => {
                  const nx = col.x + n.headOffsetX;
                  return (
                    <React.Fragment key={n.note.id}>
                      {n.pos.accidental && (
                        <text
                          x={col.x - 13 - n.accOffsetX}
                          y={n.y + 4}
                          fontSize={12}
                          fill={fill}
                          fontWeight={600}
                        >
                          {n.pos.accidental}
                        </text>
                      )}
                      <ellipse
                        cx={nx}
                        cy={n.y}
                        rx={5.5}
                        ry={4.1}
                        transform={`rotate(-18 ${nx} ${n.y})`}
                        fill={isHollow ? '#f7f2e7' : fill}
                        stroke={fill}
                        strokeWidth={isHollow ? 1.8 : 0.8}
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
            y1={14}
            y2={SVG_HEIGHT - 10}
            stroke="#0f766e"
            strokeWidth={2.2}
          />
          <polygon
            points={`${playheadX - 5},14 ${playheadX + 5},14 ${playheadX},22`}
            fill="#0f766e"
          />
        </svg>
      </div>
      <div className="sheet-hint">Click any bar to seek</div>
    </div>
  );
};
