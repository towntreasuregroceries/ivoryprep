import React from 'react';
import type { KeyLayout } from '../music/pianoLayout';
import type { FingerNumber, Hand } from '../types/music';
import { midiToNoteName } from '../music/theory';

interface DigitalPianoProps {
  keyLayouts: KeyLayout[];
  activeHandsByMidi: Map<number, Hand>;
  activeFingersByMidi: Map<number, FingerNumber>;
  showFingerings: boolean;
  preferFlats: boolean;
  onPressKey: (midi: number) => void;
}

export const DigitalPiano: React.FC<DigitalPianoProps> = ({
  keyLayouts,
  activeHandsByMidi,
  activeFingersByMidi,
  showFingerings,
  preferFlats,
  onPressKey,
}) => {
  const whiteKeys = keyLayouts.filter((k) => !k.isBlack);
  const blackKeys = keyLayouts.filter((k) => k.isBlack);

  return (
    <div className="piano-bed" role="group" aria-label="Digital Piano Keyboard">
      {whiteKeys.map((k) => {
        const hand = activeHandsByMidi.get(k.midi);
        const finger = showFingerings ? activeFingersByMidi.get(k.midi) : undefined;
        const isC = k.midi % 12 === 0;
        return (
          <button
            key={k.midi}
            type="button"
            className={`piano-key white ${hand === 'R' ? 'active-rh' : hand === 'L' ? 'active-lh' : ''}`}
            style={{ left: `${k.x * 100}%`, width: `${k.width * 100}%` }}
            onPointerDown={(e) => {
              e.preventDefault();
              onPressKey(k.midi);
            }}
            aria-label={midiToNoteName(k.midi, preferFlats)}
          >
            {finger && <span className={`key-finger white-finger ${isC ? 'above-c' : ''}`}>{finger}</span>}
            {isC && <span className="key-label">{midiToNoteName(k.midi, preferFlats)}</span>}
          </button>
        );
      })}
      {blackKeys.map((k) => {
        const hand = activeHandsByMidi.get(k.midi);
        const finger = showFingerings ? activeFingersByMidi.get(k.midi) : undefined;
        return (
          <button
            key={k.midi}
            type="button"
            className={`piano-key black ${hand === 'R' ? 'active-rh' : hand === 'L' ? 'active-lh' : ''}`}
            style={{ left: `${k.x * 100}%`, width: `${k.width * 100}%` }}
            onPointerDown={(e) => {
              e.preventDefault();
              onPressKey(k.midi);
            }}
            aria-label={midiToNoteName(k.midi, preferFlats)}
          >
            {finger && <span className="key-finger black-finger">{finger}</span>}
          </button>
        );
      })}
    </div>
  );
};
