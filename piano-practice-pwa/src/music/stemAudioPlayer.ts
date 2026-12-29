import { PitchShifter } from 'soundtouchjs';
import { audioEngine } from './audioEngine';

export type StemSlot = 'piano' | 'band';

interface LoadedStem {
  buffer: AudioBuffer;
  url: string;
  name: string;
  sourceNode: AudioBufferSourceNode | null;
  shifter: PitchShifter | null;
  gainNode: GainNode | null;
}

/**
 * Dual-stem MP3/WAV player (`isolated_piano.mp3` + `band_minus_piano.mp3`).
 *
 * - When `semitones === 0` and `tempo === 1.0`, uses a native zero-latency
 *   `AudioBufferSourceNode` locked directly to `AudioContext.currentTime` for
 *   studio audio quality and 0ms drift against MIDI piano notes & chords.
 * - When pitch-shifting or tempo-scaling is active, uses SoundTouchJS `PitchShifter`.
 * - Exposes `getCurrentTimeSec()` so the visual/MIDI playback clock stays locked
 *   to the real audio stem instead of drifting on mobile frames.
 */
class StemAudioPlayer {
  private stems: Record<StemSlot, LoadedStem | null> = {
    piano: null,
    band: null,
  };
  private isPlaying = false;
  private semitones = 0;
  private tempo = 1.0;
  private volumes: Record<StemSlot, number> = { piano: 0.92, band: 0.85 };
  private muted: Record<StemSlot, boolean> = { piano: false, band: false };
  private startOffsetSec = 0;
  private startCtxTime = 0;
  private currentSec = 0;
  private usingNative = false;

  public async loadStemFile(slot: StemSlot, file: File): Promise<{ name: string; duration: number }> {
    const ctx = audioEngine.ensureContext();
    const arrayBuffer = await file.arrayBuffer();
    const audioBuffer = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const url = URL.createObjectURL(file);

    this.unloadStem(slot);
    this.stems[slot] = {
      buffer: audioBuffer,
      url,
      name: file.name,
      sourceNode: null,
      shifter: null,
      gainNode: null,
    };

    if (this.isPlaying) {
      this.startSlot(slot, this.getCurrentTimeSec());
    }

    return { name: file.name, duration: audioBuffer.duration };
  }

  public async loadStemUrl(slot: StemSlot, url: string, name: string): Promise<{ name: string; duration: number }> {
    const ctx = audioEngine.ensureContext();
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Failed to fetch stem: ${res.statusText}`);
    const arrayBuffer = await res.arrayBuffer();
    const audioBuffer = await ctx.decodeAudioData(arrayBuffer);

    this.unloadStem(slot);
    this.stems[slot] = {
      buffer: audioBuffer,
      url,
      name,
      sourceNode: null,
      shifter: null,
      gainNode: null,
    };

    if (this.isPlaying) {
      this.startSlot(slot, this.getCurrentTimeSec());
    }

    return { name, duration: audioBuffer.duration };
  }

  /** Decoded buffer currently loaded in a slot (used to persist per-song audio). */
  public getStemBuffer(slot: StemSlot): AudioBuffer | null {
    return this.stems[slot]?.buffer ?? null;
  }

  public loadStemBuffer(slot: StemSlot, audioBuffer: AudioBuffer, name: string): void {
    this.unloadStem(slot);
    this.stems[slot] = {
      buffer: audioBuffer,
      url: '',
      name,
      sourceNode: null,
      shifter: null,
      gainNode: null,
    };
    if (this.isPlaying) {
      this.startSlot(slot, this.getCurrentTimeSec());
    }
  }

  public unloadStem(slot: StemSlot): void {
    this.stopSlot(slot);
    const existing = this.stems[slot];
    if (existing && existing.url.startsWith('blob:')) {
      URL.revokeObjectURL(existing.url);
    }
    this.stems[slot] = null;
  }

  public unloadAll(): void {
    this.unloadStem('piano');
    this.unloadStem('band');
    this.isPlaying = false;
    this.currentSec = 0;
    this.startOffsetSec = 0;
  }

  public hasAnyStem(): boolean {
    return this.stems.piano !== null || this.stems.band !== null;
  }

  public hasStem(slot: StemSlot): boolean {
    return this.stems[slot] !== null;
  }

  public getStemName(slot: StemSlot): string | null {
    return this.stems[slot]?.name ?? null;
  }

  public getDurationSec(): number {
    const p = this.stems.piano?.buffer.duration ?? 0;
    const b = this.stems.band?.buffer.duration ?? 0;
    return Math.max(p, b);
  }

  /**
   * Returns the exact playback position (in song seconds) anchored to `AudioContext.currentTime`.
   */
  public getCurrentTimeSec(): number {
    if (!this.isPlaying || !this.hasAnyStem()) {
      return this.currentSec;
    }
    const ctx = audioEngine.getContext();
    if (!ctx) return this.currentSec;
    const elapsed = Math.max(0, ctx.currentTime - this.startCtxTime);
    const pos = this.startOffsetSec + elapsed * this.tempo;
    this.currentSec = Math.min(this.getDurationSec(), pos);
    return this.currentSec;
  }

  private shouldUseNative(): boolean {
    return this.semitones === 0 && Math.abs(this.tempo - 1.0) < 0.001;
  }

  public setTranspose(semitones: number): void {
    const changed = this.semitones !== semitones;
    this.semitones = semitones;
    if (!changed) return;

    if (this.isPlaying) {
      const wantNative = this.shouldUseNative();
      if (wantNative !== this.usingNative) {
        this.restartAllAt(this.getCurrentTimeSec());
        return;
      }
    }
    for (const slot of ['piano', 'band'] as const) {
      const s = this.stems[slot]?.shifter;
      if (s) s.pitchSemitones = semitones;
    }
  }

  public setTempo(tempo: number): void {
    const clamped = Math.max(0.25, Math.min(2.0, tempo));
    const cur = this.isPlaying ? this.getCurrentTimeSec() : this.currentSec;
    this.tempo = clamped;

    if (this.isPlaying) {
      const wantNative = this.shouldUseNative();
      if (wantNative !== this.usingNative) {
        this.restartAllAt(cur);
        return;
      }
      // Keep the anchor continuous across tempo changes
      const ctx = audioEngine.getContext();
      if (ctx) {
        this.startOffsetSec = cur;
        this.startCtxTime = ctx.currentTime;
      }
    }
    for (const slot of ['piano', 'band'] as const) {
      const s = this.stems[slot]?.shifter;
      if (s) s.tempo = this.tempo;
    }
  }

  public setMix(pianoVol: number, bandVol: number, mutePiano: boolean, muteBand: boolean): void {
    this.volumes.piano = pianoVol;
    this.volumes.band = bandVol;
    this.muted.piano = mutePiano;
    this.muted.band = muteBand;

    const ctx = audioEngine.getContext();
    const now = ctx?.currentTime ?? 0;

    for (const slot of ['piano', 'band'] as const) {
      const g = this.stems[slot]?.gainNode;
      if (g) {
        const target = this.muted[slot] ? 0 : this.volumes[slot];
        if (ctx) g.gain.setTargetAtTime(target, now, 0.015);
        else g.gain.value = target;
      }
    }
  }

  public play(startSec: number): void {
    this.currentSec = Math.max(0, startSec);
    this.isPlaying = true;
    this.restartAllAt(this.currentSec);
  }

  public pause(): void {
    if (this.isPlaying) {
      this.currentSec = this.getCurrentTimeSec();
    }
    this.isPlaying = false;
    this.stopSlot('piano');
    this.stopSlot('band');
  }

  public seek(targetSec: number): void {
    this.currentSec = Math.max(0, targetSec);
    if (!this.isPlaying) return;
    this.restartAllAt(this.currentSec);
  }

  private restartAllAt(startSec: number): void {
    const ctx = audioEngine.ensureContext();
    this.usingNative = this.shouldUseNative();
    this.startOffsetSec = Math.max(0, startSec);
    this.startCtxTime = ctx.currentTime;
    this.startSlot('piano', this.startOffsetSec);
    this.startSlot('band', this.startOffsetSec);
  }

  private startSlot(slot: StemSlot, startSec: number): void {
    this.stopSlot(slot);
    const stem = this.stems[slot];
    if (!stem) return;

    const ctx = audioEngine.ensureContext();
    const gainNode = ctx.createGain();
    gainNode.gain.value = this.muted[slot] ? 0 : this.volumes[slot];
    gainNode.connect(ctx.destination);

    const dur = stem.buffer.duration;
    if (startSec >= dur) {
      stem.gainNode = gainNode;
      return;
    }

    if (this.usingNative) {
      // Zero-latency, studio-quality native Web Audio playback synced to ctx.currentTime
      const source = ctx.createBufferSource();
      source.buffer = stem.buffer;
      source.connect(gainNode);
      source.start(ctx.currentTime, Math.max(0, startSec));
      stem.sourceNode = source;
      stem.gainNode = gainNode;
      return;
    }

    // Time-stretch / pitch-shift mode via SoundTouchJS
    const shifter = new PitchShifter(ctx, stem.buffer, 2048);
    shifter.pitchSemitones = this.semitones;
    shifter.tempo = this.tempo;

    if (dur > 0 && startSec > 0) {
      const pct = Math.max(0, Math.min(99.9, (startSec / dur) * 100));
      shifter.percentagePlayed = pct;
    }

    shifter.connect(gainNode);
    stem.shifter = shifter;
    stem.gainNode = gainNode;
  }

  private stopSlot(slot: StemSlot): void {
    const stem = this.stems[slot];
    if (!stem) return;
    if (stem.sourceNode) {
      try {
        stem.sourceNode.stop();
        stem.sourceNode.disconnect();
      } catch {
        // Ignore already-stopped nodes
      }
      stem.sourceNode = null;
    }
    if (stem.shifter) {
      try {
        stem.shifter.disconnect();
        stem.shifter.off();
      } catch {
        // Ignore already-disconnected nodes
      }
      stem.shifter = null;
    }
    if (stem.gainNode) {
      try {
        stem.gainNode.disconnect();
      } catch {
        // Ignore already-disconnected nodes
      }
      stem.gainNode = null;
    }
  }
}

export const stemPlayer = new StemAudioPlayer();
