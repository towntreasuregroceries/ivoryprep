export type Hand = 'L' | 'R';

export type FingerNumber = 1 | 2 | 3 | 4 | 5;

export type ViewMode = 'split' | 'sheet' | 'roll';

export type KeyboardRange = 'fit' | '49' | '61' | '88';

export interface NoteEvent {
  id: string;
  /** MIDI pitch number (0-127), Middle C = 60 */
  pitch: number;
  /** Start time in beats from start of song (0-indexed) */
  startBeat: number;
  /** Duration in beats (key-press duration for clean visuals) */
  durationBeats: number;
  /** Optional pedal-extended duration in beats for realistic acoustic playback */
  sustainBeats?: number;
  /** Velocity 0-127 */
  velocity: number;
  /** Assigned hand for visual color-coding & LH/RH muting */
  hand: Hand;
  /** Optional explicit piano finger number (1=thumb .. 5=pinky) */
  finger?: FingerNumber;
  /** Optional exact start time in audio seconds for zero-drift MP3 sync */
  startSec?: number;
  /** Optional exact key-press duration in audio seconds */
  durationSec?: number;
  /** Optional exact pedal-extended sustain duration in audio seconds */
  sustainSec?: number;
  /** True when detected as a short ornamental grace note (acciaccatura) */
  isGrace?: boolean;
}

export interface PedalEvent {
  /** Sustain pedal down beat */
  startBeat: number;
  /** Sustain pedal up beat */
  endBeat: number;
}

export interface ChordEvent {
  /** Start time in beats from start of song (0-indexed) */
  startBeat: number;
  /** Duration in beats */
  durationBeats: number;
  /** Root pitch class (0 = C, 1 = C#/Db, ..., 11 = B) */
  rootPc: number;
  /** Chord quality suffix, e.g. '', 'm', 'maj7', 'm7', '7', 'sus4', 'dim7', 'add9' */
  quality: string;
  /** Optional slash bass pitch class (0-11) */
  bassPc?: number;
}

export interface SongStems {
  /** Object URL or relative URL to isolated piano MP3/WAV stem */
  pianoUrl?: string;
  /** Original filename for display */
  pianoName?: string;
  /** Object URL or relative URL to band-minus-piano MP3/WAV backing track */
  bandUrl?: string;
  /** Original filename for display */
  bandName?: string;
}

export interface SongData {
  id: string;
  title: string;
  artist?: string;
  bpm: number;
  timeSignature: [number, number];
  /** Original key tonic pitch class (0 = C .. 11 = B) */
  keyPc: number;
  /** Whether the original key is minor */
  keyMinor?: boolean;
  /** Total length in beats */
  totalBeats: number;
  /** Optional monotonically increasing beat timestamps (seconds) aligned to real audio */
  beatTimes?: number[];
  notes: NoteEvent[];
  chords: ChordEvent[];
  /** Optional CC64 sustain pedal intervals from MIDI transcription */
  pedalEvents?: PedalEvent[];
  /** True when note offsets already include sustain pedal extension (e.g. Transkun V2 Aug) */
  pedalExtended?: boolean;
  /** Optional attached real audio stems */
  stems?: SongStems;
  /** Source metadata (demo, midi, gig-pack) */
  source?: 'demo' | 'midi' | 'gig-pack';
}

export interface StemMix {
  pianoRH: number;
  pianoLH: number;
  band: number;
  metronome: number;
  stemPiano: number;
  stemBand: number;
  muteRH: boolean;
  muteLH: boolean;
  muteBand: boolean;
  muteMetronome: boolean;
  muteStemPiano: boolean;
  muteStemBand: boolean;
}
