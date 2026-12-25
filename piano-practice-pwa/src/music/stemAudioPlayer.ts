import { PitchShifter } from 'soundtouchjs';
import { audioEngine } from './audioEngine';

export type StemSlot = 'piano' | 'band';

interface LoadedStem {
  buffer: AudioBuffer;
  url: string;
  name: string;
  shifter: PitchShifter | null;
  gainNode: GainNode | null;
}

/**
 * Real-time dual-stem MP3/WAV player (`isolated_piano.mp3` + `band_minus_piano.mp3`)
 * powered by SoundTouchJS PitchShifter for independent tempo & pitch-shift transpose.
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
  private currentSec = 0;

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
      shifter: null,
      gainNode: null,
    };

    if (this.isPlaying) {
      this.startSlot(slot, this.currentSec);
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
      shifter: null,
      gainNode: null,
    };

    if (this.isPlaying) {
      this.startSlot(slot, this.currentSec);
    }

    return { name, duration: audioBuffer.duration };
  }

  public loadStemBuffer(slot: StemSlot, audioBuffer: AudioBuffer, name: string): void {
    this.unloadStem(slot);
    this.stems[slot] = {
      buffer: audioBuffer,
      url: '',
      name,
      shifter: null,
      gainNode: null,
    };
    if (this.isPlaying) {
      this.startSlot(slot, this.currentSec);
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

  public setTranspose(semitones: number): void {
    this.semitones = semitones;
    for (const slot of ['piano', 'band'] as const) {
      const s = this.stems[slot]?.shifter;
      if (s) s.pitchSemitones = semitones;
    }
  }

  public setTempo(tempo: number): void {
    this.tempo = Math.max(0.25, Math.min(2.0, tempo));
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
    this.startSlot('piano', this.currentSec);
    this.startSlot('band', this.currentSec);
  }

  public pause(): void {
    this.isPlaying = false;
    this.stopSlot('piano');
    this.stopSlot('band');
  }

  public seek(targetSec: number): void {
    this.currentSec = Math.max(0, targetSec);
    if (!this.isPlaying) return;

    for (const slot of ['piano', 'band'] as const) {
      const stem = this.stems[slot];
      if (!stem?.shifter) continue;
      const dur = stem.buffer.duration;
      if (dur > 0) {
        const pct = Math.max(0, Math.min(99.9, (this.currentSec / dur) * 100));
        stem.shifter.percentagePlayed = pct;
      }
    }
  }

  private startSlot(slot: StemSlot, startSec: number): void {
    this.stopSlot(slot);
    const stem = this.stems[slot];
    if (!stem) return;

    const ctx = audioEngine.ensureContext();
    const gainNode = ctx.createGain();
    gainNode.gain.value = this.muted[slot] ? 0 : this.volumes[slot];
    gainNode.connect(ctx.destination);

    const shifter = new PitchShifter(ctx, stem.buffer, 4096);
    shifter.pitchSemitones = this.semitones;
    shifter.tempo = this.tempo;

    const dur = stem.buffer.duration;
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
