import React from 'react';
import type { KeyLayout } from '../music/pianoLayout';
import type { Hand } from '../types/music';
import { midiToNoteName } from '../music/theory';

interface DigitalPianoProps {
  keyLayouts: KeyLayout[];
  activeHandsByMidi: Map<number, Hand>;
  preferFlats: boolean;
  onPressKey: (midi: number) => void;
}

export const DigitalPiano: React.FC<DigitalPianoProps> = ({
  keyLayouts,
  activeHandsByMidi,
  preferFlats,
  onPressKey,
}) => {
  const whiteKeys = keyLayouts.filter((k) => !k.isBlack);
  const blackKeys = keyLayouts.filter((k) => k.isBlack);

  return (
    <div className="piano-bed" role="group" aria-label="Digital Piano Keyboard">
      {whiteKeys.map((k) => {
        const hand = activeHandsByMidi.get(k.midi);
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
            {isC && <span className="key-label">{midiToNoteName(k.midi, preferFlats)}</span>}
          </button>
        );
      })}
      {blackKeys.map((k) => {
        const hand = activeHandsByMidi.get(k.midi);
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
          />
        );
      })}
    </div>
  );
};
