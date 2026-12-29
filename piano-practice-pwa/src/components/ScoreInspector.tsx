import React from 'react';
import {
  ArrowDown,
  ArrowUp,
  Gauge,
  Pencil,
  Redo2,
  Sparkles,
  Trash2,
  Undo2,
  Wand2,
} from 'lucide-react';
import type { Hand } from '../types/music';
import type { MeterOption, TempoOctave } from '../music/songView';
import { METER_OPTIONS } from '../music/songView';
import { TONY_EXAMPLES } from '../music/tony';

interface ScoreInspectorProps {
  /* Raw ⇄ Arranged */
  arrangement: 'raw' | 'arranged';
  onArrangement: (next: 'raw' | 'arranged') => void;
  arrangeLevel: 1 | 2 | 3;
  onArrangeLevel: (level: 1 | 2 | 3) => void;
  rawNoteCount: number;
  arrangedNoteCount: number;

  /* Editing */
  editMode: boolean;
  onEditMode: (next: boolean) => void;
  selectedCount: number;
  selectedSummary: string | null;
  onNudge: (dSemitones: number, dBeats: number) => void;
  onResize: (dBeats: number) => void;
  onHand: (hand: Hand) => void;
  onQuantize: (grid: number) => void;
  onDeleteSelection: () => void;
  canUndo: boolean;
  canRedo: boolean;
  onUndo: () => void;
  onRedo: () => void;

  /* Tempo & meter */
  tempoOctave: TempoOctave;
  onTempoOctave: (next: TempoOctave) => void;
  meterOverride: MeterOption;
  onMeter: (next: MeterOption) => void;
  detectedBpm: number;
  effectiveBpm: number;
  timeSignature: [number, number];
  barCount: number;

  /* Tony (local, on-device) */
  tonyValue: string;
  onTonyValue: (next: string) => void;
  onTonySubmit: (e: React.FormEvent) => void;
  onTonyExample: (instruction: string) => void;
  tonyStatus: string | null;
}

export const ScoreInspector: React.FC<ScoreInspectorProps> = ({
  arrangement,
  onArrangement,
  arrangeLevel,
  onArrangeLevel,
  rawNoteCount,
  arrangedNoteCount,
  editMode,
  onEditMode,
  selectedCount,
  selectedSummary,
  onNudge,
  onResize,
  onHand,
  onQuantize,
  onDeleteSelection,
  canUndo,
  canRedo,
  onUndo,
  onRedo,
  tempoOctave,
  onTempoOctave,
  meterOverride,
  onMeter,
  detectedBpm,
  effectiveBpm,
  timeSignature,
  barCount,
  tonyValue,
  onTonyValue,
  onTonySubmit,
  onTonyExample,
  tonyStatus,
}) => {
  const compound = timeSignature[1] === 8 && timeSignature[0] % 3 === 0;

  return (
    <aside className="inspector" aria-label="Score inspector">
      {/* RAW ⇄ Arranged */}
      <section className="inspector-block">
        <div className="inspector-title">
          <Wand2 size={13} /> Arrangement
        </div>
        <div className="segmented full">
          <button
            type="button"
            className={`seg-btn ${arrangement === 'raw' ? 'active' : ''}`}
            onClick={() => onArrangement('raw')}
            title="The untouched transcription"
          >
            RAW MIDI
          </button>
          <button
            type="button"
            className={`seg-btn ${arrangement === 'arranged' ? 'active' : ''}`}
            onClick={() => onArrangement('arranged')}
            title="Non-destructive playability pass — raw notes are always kept"
          >
            Arranged
          </button>
        </div>
        {arrangement === 'arranged' && (
          <>
            <div className="segmented full level-row">
              {([1, 2, 3] as const).map((level) => (
                <button
                  key={level}
                  type="button"
                  className={`seg-btn ${arrangeLevel === level ? 'active' : ''}`}
                  onClick={() => onArrangeLevel(level)}
                >
                  {level === 1 ? 'Beginner' : level === 2 ? 'Intermediate' : 'Advanced'}
                </button>
              ))}
            </div>
            <p className="inspector-hint">
              {arrangedNoteCount} of {rawNoteCount} notes kept · dense voicings thinned,
              quiet doubles dropped. Toggle back to RAW anytime.
            </p>
          </>
        )}
      </section>

      {/* Editing */}
      <section className="inspector-block">
        <div className="inspector-title">
          <Pencil size={13} /> Edit
          <button
            type="button"
            className={`pill-toggle compact ${editMode ? 'active' : ''}`}
            onClick={() => onEditMode(!editMode)}
            title="Click a note in the score or roll to select it"
          >
            {editMode ? 'On' : 'Off'}
          </button>
        </div>

        <div className="undo-row">
          <button type="button" className="mini-btn" onClick={onUndo} disabled={!canUndo}>
            <Undo2 size={13} /> Undo
          </button>
          <button type="button" className="mini-btn" onClick={onRedo} disabled={!canRedo}>
            <Redo2 size={13} /> Redo
          </button>
        </div>

        {selectedCount === 0 ? (
          <p className="inspector-hint">
            {editMode
              ? 'Click a note head or a falling note to select it. Shift-click adds to the selection.'
              : 'Turn Edit on to correct wrong notes, reassign hands, or thin chords.'}
          </p>
        ) : (
          <>
            <div className="selection-summary">
              <strong>{selectedCount}</strong> note{selectedCount === 1 ? '' : 's'} selected
              {selectedSummary && <span className="selection-detail">{selectedSummary}</span>}
            </div>
            <div className="edit-grid">
              <button type="button" className="mini-btn" onClick={() => onNudge(1, 0)} title="Up a semitone (↑)">
                <ArrowUp size={13} /> ½
              </button>
              <button type="button" className="mini-btn" onClick={() => onNudge(-1, 0)} title="Down a semitone (↓)">
                <ArrowDown size={13} /> ½
              </button>
              <button type="button" className="mini-btn" onClick={() => onNudge(12, 0)}>
                +8va
              </button>
              <button type="button" className="mini-btn" onClick={() => onNudge(-12, 0)}>
                −8va
              </button>
              <button type="button" className="mini-btn" onClick={() => onNudge(0, 0.25)}>
                → 1/16
              </button>
              <button type="button" className="mini-btn" onClick={() => onNudge(0, -0.25)}>
                ← 1/16
              </button>
              <button type="button" className="mini-btn" onClick={() => onResize(0.25)}>
                Longer
              </button>
              <button type="button" className="mini-btn" onClick={() => onResize(-0.25)}>
                Shorter
              </button>
              <button type="button" className="mini-btn" onClick={() => onHand('L')}>
                → LH
              </button>
              <button type="button" className="mini-btn" onClick={() => onHand('R')}>
                → RH
              </button>
              <button type="button" className="mini-btn" onClick={() => onQuantize(0.25)}>
                Quantize
              </button>
              <button type="button" className="mini-btn danger" onClick={onDeleteSelection}>
                <Trash2 size={13} /> Delete
              </button>
            </div>
          </>
        )}
      </section>

      {/* Tony — local only: no server, no API key, no cost */}
      <section className="inspector-block">
        <div className="inspector-title">
          <Sparkles size={13} /> Ask Tony
          <span className="local-badge" title="Runs entirely on this device — no server, no API key">
            offline
          </span>
        </div>
        <form className="tony-form" onSubmit={onTonySubmit}>
          <input
            className="tony-input"
            value={tonyValue}
            onChange={(e) => onTonyValue(e.target.value)}
            placeholder='e.g. "drop the left hand an octave"'
            aria-label="Describe the edit you want"
          />
          <button type="submit" className="mini-btn accent" disabled={!tonyValue.trim()}>
            Apply
          </button>
        </form>
        <div className="tony-chips">
          {TONY_EXAMPLES.map((ex) => (
            <button key={ex} type="button" className="tony-chip" onClick={() => onTonyExample(ex)}>
              {ex}
            </button>
          ))}
        </div>
        {tonyStatus && <p className="inspector-hint tony-status">{tonyStatus}</p>}
      </section>

      {/* Tempo & meter */}
      <section className="inspector-block">
        <div className="inspector-title">
          <Gauge size={13} /> Tempo &amp; Meter
        </div>
        <div className="inspector-row">
          <span className="inspector-label">Tempo</span>
          <div className="segmented">
            {([0.5, 1, 2] as const).map((oct) => (
              <button
                key={oct}
                type="button"
                className={`seg-btn ${tempoOctave === oct ? 'active' : ''}`}
                onClick={() => onTempoOctave(oct as TempoOctave)}
                title={
                  oct === 0.5
                    ? 'Halve the tempo (fixes 2× errors like 136 → 68 BPM)'
                    : oct === 2
                      ? 'Double the tempo (fixes half-time detections)'
                      : 'Use the detected tempo'
                }
              >
                {oct === 0.5 ? '×0.5' : oct === 2 ? '×2' : '1×'}
              </button>
            ))}
          </div>
        </div>
        <div className="inspector-row">
          <span className="inspector-label">Meter</span>
          <div className="segmented">
            {METER_OPTIONS.map((m) => (
              <button
                key={m}
                type="button"
                className={`seg-btn ${meterOverride === m ? 'active' : ''}`}
                onClick={() => onMeter(m)}
              >
                {m === 'auto' ? 'Auto' : m}
              </button>
            ))}
          </div>
        </div>
        <p className="inspector-hint">
          {compound ? '♩. = ' : '♩ = '}
          {Math.round(effectiveBpm)} BPM · {timeSignature[0]}/{timeSignature[1]} · {barCount} bars
          {tempoOctave !== 1 ? ` (detected ${Math.round(detectedBpm)})` : ''}
        </p>
      </section>
    </aside>
  );
};
