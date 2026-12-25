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

  const renderedNotes = useMemo(() => {
    return song.notes.map((note) => {
      const pitch = note.pitch + transposeSemitones;
      const pos = midiToStaffPosition(pitch, targetKeyPc, song.keyMinor);
      const isTreble = note.hand === 'R' ? pitch >= 55 : pitch >= 62;
      const y = isTreble ? stepToTrebleY(pos.step) : stepToBassY(pos.step);
      const x = beatToX(note.startBeat) + 12;

      // Ledger lines if outside the 5 staff lines
      const ledgerYs: number[] = [];
      if (isTreble) {
        for (let s = 40; s <= pos.step; s += 2) ledgerYs.push(stepToTrebleY(s));
        for (let s = 28; s >= pos.step; s -= 2) ledgerYs.push(stepToTrebleY(s));
      } else {
        for (let s = 26; s <= pos.step; s += 2) ledgerYs.push(stepToBassY(s));
        for (let s = 12; s >= pos.step; s -= 2) ledgerYs.push(stepToBassY(s));
      }

      const isActive =
        currentBeat >= note.startBeat && currentBeat < note.startBeat + note.durationBeats;
      const isMuted = note.hand === 'L' ? muteLH : muteRH;
      return { note, x, y, pos, isTreble, ledgerYs, isActive, isMuted };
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
            const x = beatToX(chord.startBeat) + 10;
            const sym = formatChordSymbol(chord, transposeSemitones, targetKeyPc, song.keyMinor);
            const active =
              currentBeat >= chord.startBeat && currentBeat < chord.startBeat + chord.durationBeats;
            return (
              <text
                key={`ch-${idx}`}
                x={x}
                y={38}
                fontSize={14}
                fontWeight={active ? 800 : 700}
                fill={active ? '#0f766e' : '#1f1b16'}
                fontFamily="system-ui, -apple-system, sans-serif"
              >
                {sym}
              </text>
            );
          })}

          {/* Notes */}
          {renderedNotes.map(({ note, x, y, pos, ledgerYs, isActive, isMuted }) => {
            const fill = isMuted
              ? '#b9b2a5'
              : note.hand === 'R'
                ? isActive
                  ? '#0f766e'
                  : '#14b8a6'
                : isActive
                  ? '#b45309'
                  : '#d97706';
            const isHollow = note.durationBeats >= 2;

            return (
              <g key={note.id} opacity={isMuted ? 0.42 : 1}>
                {ledgerYs.map((ly, li) => (
                  <line
                    key={li}
                    x1={x - 9}
                    x2={x + 9}
                    y1={ly}
                    y2={ly}
                    stroke="#3b352c"
                    strokeWidth={1}
                  />
                ))}
                {pos.accidental && (
                  <text x={x - 13} y={y + 4} fontSize={12} fill={fill} fontWeight={600}>
                    {pos.accidental}
                  </text>
                )}
                <ellipse
                  cx={x}
                  cy={y}
                  rx={5.5}
                  ry={4.1}
                  transform={`rotate(-18 ${x} ${y})`}
                  fill={isHollow ? '#f7f2e7' : fill}
                  stroke={fill}
                  strokeWidth={isHollow ? 1.8 : 0.8}
                />
                {/* Stem */}
                <line
                  x1={note.hand === 'R' ? x + 5 : x - 5}
                  x2={note.hand === 'R' ? x + 5 : x - 5}
                  y1={y}
                  y2={note.hand === 'R' ? y - 26 : y + 26}
                  stroke={fill}
                  strokeWidth={1.3}
                />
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
