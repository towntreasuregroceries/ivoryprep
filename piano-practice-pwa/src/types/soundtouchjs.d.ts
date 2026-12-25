declare module 'soundtouchjs' {
  export class PitchShifter {
    constructor(context: BaseAudioContext, buffer: AudioBuffer, bufferSize?: number, onEnd?: () => void);
    connect(toNode: AudioNode): AudioNode;
    disconnect(): void;
    on(eventName: 'play', cb: (detail: { timePlayed: number; formattedTimePlayed: string; percentagePlayed: number }) => void): void;
    off(eventName?: string): void;
    get pitch(): number;
    set pitch(value: number);
    get pitchSemitones(): number;
    set pitchSemitones(value: number);
    get tempo(): number;
    set tempo(value: number);
    get percentagePlayed(): number;
    set percentagePlayed(value: number);
    get timePlayed(): number;
    get duration(): number;
    get sourcePosition(): number;
    set sourcePosition(value: number);
  }
}
