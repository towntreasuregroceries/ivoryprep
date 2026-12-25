import { midiToFreq } from './theory';

const SALAMANDER_BASE = 'https://tonejs.github.io/audio/salamander/';

/**
 * Standard Tone.js Salamander Grand Piano sample map (every minor 3rd across 88 keys).
 * Every MIDI pitch uses the closest sample shifted by at most ±1.5 semitones for
 * natural acoustic tone without chipmunk/formant artifacts.
 */
const SALAMANDER_SAMPLES: ReadonlyArray<{ midi: number; file: string }> = [
  { midi: 21, file: 'A0.mp3' },
  { midi: 24, file: 'C1.mp3' },
  { midi: 27, file: 'Ds1.mp3' },
  { midi: 30, file: 'Fs1.mp3' },
  { midi: 33, file: 'A1.mp3' },
  { midi: 36, file: 'C2.mp3' },
  { midi: 39, file: 'Ds2.mp3' },
  { midi: 42, file: 'Fs2.mp3' },
  { midi: 45, file: 'A2.mp3' },
  { midi: 48, file: 'C3.mp3' },
  { midi: 51, file: 'Ds3.mp3' },
  { midi: 54, file: 'Fs3.mp3' },
  { midi: 57, file: 'A3.mp3' },
  { midi: 60, file: 'C4.mp3' },
  { midi: 63, file: 'Ds4.mp3' },
  { midi: 66, file: 'Fs4.mp3' },
  { midi: 69, file: 'A4.mp3' },
  { midi: 72, file: 'C5.mp3' },
  { midi: 75, file: 'Ds5.mp3' },
  { midi: 78, file: 'Fs5.mp3' },
  { midi: 81, file: 'A5.mp3' },
  { midi: 84, file: 'C6.mp3' },
  { midi: 87, file: 'Ds6.mp3' },
  { midi: 90, file: 'Fs6.mp3' },
  { midi: 93, file: 'A6.mp3' },
  { midi: 96, file: 'C7.mp3' },
  { midi: 99, file: 'Ds7.mp3' },
  { midi: 102, file: 'Fs7.mp3' },
  { midi: 105, file: 'A7.mp3' },
  { midi: 108, file: 'C8.mp3' },
];

interface ActiveVoice {
  stopAt: (when: number) => void;
  midi: number;
}

/**
 * Sampled Salamander Acoustic Grand Piano engine powered by Web Audio API:
 * - 30 real acoustic grand piano samples (A0–C8) loaded lazily & cached in memory
 * - Gentle stereo concert-hall impulse reverb
 * - Velocity-sensitive gain + dynamic brightness filter
 * - Smooth damper-off release & same-pitch re-articulation (no muddiness)
 * - Automatic warm multi-harmonic fallback if offline or before samples finish loading
 */
class WebAudioEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private dryGain: GainNode | null = null;
  private reverbNode: ConvolverNode | null = null;
  private reverbGain: GainNode | null = null;
  private compressor: DynamicsCompressorNode | null = null;

  private sampleBuffers = new Map<number, AudioBuffer>();
  private loadingStarted = false;
  private loadedCount = 0;
  private activeVoices: ActiveVoice[] = [];
  private onSampleProgress?: (loaded: number, total: number) => void;

  public ensureContext(): AudioContext {
    if (!this.ctx) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.ctx = new AudioCtx();

      // Gentle master dynamics so loud chords never clip on phone speakers
      this.compressor = this.ctx.createDynamicsCompressor();
      this.compressor.threshold.value = -10;
      this.compressor.knee.value = 18;
      this.compressor.ratio.value = 3.5;
      this.compressor.attack.value = 0.004;
      this.compressor.release.value = 0.14;

      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 0.92;

      this.dryGain = this.ctx.createGain();
      this.dryGain.gain.value = 0.88;

      this.reverbGain = this.ctx.createGain();
      this.reverbGain.gain.value = 0.22;

      this.reverbNode = this.ctx.createConvolver();
      this.reverbNode.buffer = this.createHallImpulse(this.ctx, 1.9, 2.6);

      this.dryGain.connect(this.compressor);
      this.reverbNode.connect(this.reverbGain);
      this.reverbGain.connect(this.compressor);
      this.compressor.connect(this.masterGain);
      this.masterGain.connect(this.ctx.destination);
    }
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
    // Kick off Salamander sample loading automatically on first user gesture
    this.preloadPiano();
    return this.ctx;
  }

  public getContext(): AudioContext | null {
    return this.ctx;
  }

  public setSampleProgressListener(cb: (loaded: number, total: number) => void): void {
    this.onSampleProgress = cb;
    if (this.loadedCount > 0) {
      cb(this.loadedCount, SALAMANDER_SAMPLES.length);
    }
  }

  public isGrandPianoReady(): boolean {
    return this.loadedCount >= 6;
  }

  /**
   * Lazily fetches & decodes the Salamander Grand Piano MP3 samples in priority order
   * (middle octaves first so songs sound great within ~1 second).
   */
  public preloadPiano(): void {
    if (this.loadingStarted) return;
    if (!this.ctx) return;
    this.loadingStarted = true;

    const ctx = this.ctx;
    // Prioritize middle register (C3–C6) so the first chord immediately uses real samples
    const ordered = [...SALAMANDER_SAMPLES].sort(
      (a, b) => Math.abs(a.midi - 64) - Math.abs(b.midi - 64)
    );

    void (async () => {
      const concurrency = 4;
      let cursor = 0;
      const worker = async () => {
        while (cursor < ordered.length) {
          const item = ordered[cursor++];
          try {
            const res = await fetch(`${SALAMANDER_BASE}${item.file}`);
            if (!res.ok) continue;
            const arr = await res.arrayBuffer();
            const buf = await ctx.decodeAudioData(arr);
            this.sampleBuffers.set(item.midi, buf);
            this.loadedCount = this.sampleBuffers.size;
            this.onSampleProgress?.(this.loadedCount, SALAMANDER_SAMPLES.length);
          } catch {
            // Silently ignore network errors; fallback voice stays seamless
          }
        }
      };
      await Promise.all(Array.from({ length: concurrency }, worker));
    })();
  }

  /** Generate a smooth stereo acoustic concert-hall impulse response (no external file). */
  private createHallImpulse(ctx: AudioContext, durationSec: number, decay: number): AudioBuffer {
    const length = Math.floor(ctx.sampleRate * durationSec);
    const impulse = ctx.createBuffer(2, length, ctx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const data = impulse.getChannelData(ch);
      for (let i = 0; i < length; i++) {
        const t = i / length;
        const env = Math.pow(1 - t, decay);
        // Subtle early reflection shaping + smooth diffuse tail
        const noise = (Math.random() * 2 - 1) * env;
        data[i] = noise * (i < ctx.sampleRate * 0.025 ? 0.5 : 0.85);
      }
    }
    return impulse;
  }

  private findClosestSample(midi: number): { buffer: AudioBuffer; sampleMidi: number } | null {
    if (this.sampleBuffers.size === 0) return null;
    let bestMidi = -1;
    let bestDist = Infinity;
    for (const sMidi of this.sampleBuffers.keys()) {
      const d = Math.abs(sMidi - midi);
      if (d < bestDist) {
        bestDist = d;
        bestMidi = sMidi;
      }
    }
    if (bestMidi < 0) return null;
    const buffer = this.sampleBuffers.get(bestMidi);
    return buffer ? { buffer, sampleMidi: bestMidi } : null;
  }

  public stopAllVoices(): void {
    const now = this.ctx?.currentTime ?? 0;
    for (const v of this.activeVoices) {
      v.stopAt(now);
    }
    this.activeVoices = [];
  }

  /**
   * Play a grand piano note with realistic velocity, sustain-pedal duration, and damper release.
   */
  public playPianoNote(midi: number, durationSec: number, velocity = 90, gainScale = 0.85): void {
    if (gainScale <= 0.001) return;
    const ctx = this.ensureContext();
    const now = ctx.currentTime;
    const vel = Math.max(0.12, Math.min(1, velocity / 127));
    // Natural acoustic decay curve + sustain duration
    const dur = Math.max(0.14, Math.min(8.5, durationSec));
    const releaseSec = Math.min(0.45, Math.max(0.18, 0.16 + (midi < 52 ? 0.18 : 0.06)));

    // Slightly re-articulate if the exact same pitch is already ringing
    for (let i = this.activeVoices.length - 1; i >= 0; i--) {
      if (this.activeVoices[i].midi === midi) {
        this.activeVoices[i].stopAt(now);
        this.activeVoices.splice(i, 1);
      }
    }
    // Keep voice count safe on mobile browsers
    if (this.activeVoices.length > 48) {
      const oldest = this.activeVoices.shift();
      oldest?.stopAt(now);
    }

    const closest = this.findClosestSample(midi);
    if (closest) {
      const src = ctx.createBufferSource();
      src.buffer = closest.buffer;
      src.playbackRate.value = Math.pow(2, (midi - closest.sampleMidi) / 12);

      // Gentle velocity-dependent tone warmth
      const filter = ctx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.frequency.value = Math.min(16000, 1400 + Math.pow(vel, 1.4) * 11500);

      const env = ctx.createGain();
      const peak = Math.pow(vel, 1.15) * gainScale * 0.92;
      env.gain.setValueAtTime(peak, now);
      // Hold at natural sample decay during note/pedal sustain, then smoothly damp on release
      env.gain.setValueAtTime(peak, now + dur);
      env.gain.exponentialRampToValueAtTime(0.0001, now + dur + releaseSec);

      src.connect(filter);
      filter.connect(env);
      env.connect(this.dryGain!);
      env.connect(this.reverbNode!);

      src.start(now);
      src.stop(now + dur + releaseSec + 0.05);

      const voice: ActiveVoice = {
        midi,
        stopAt: (when: number) => {
          try {
            env.gain.cancelScheduledValues(when);
            env.gain.setTargetAtTime(0.0001, when, 0.045);
            src.stop(when + 0.16);
          } catch {
            // Already stopped
          }
        },
      };
      this.activeVoices.push(voice);
      src.onended = () => {
        const idx = this.activeVoices.indexOf(voice);
        if (idx >= 0) this.activeVoices.splice(idx, 1);
      };
      return;
    }

    // Fallback: warmer multi-partial acoustic-style voice while samples finish loading
    this.playWarmFallbackNote(midi, dur, vel, gainScale, releaseSec);
  }

  private playWarmFallbackNote(
    midi: number,
    dur: number,
    vel: number,
    gainScale: number,
    releaseSec: number
  ): void {
    const ctx = this.ctx!;
    const now = ctx.currentTime;
    const freq = midiToFreq(midi);

    const osc1 = ctx.createOscillator();
    const osc2 = ctx.createOscillator();
    const osc3 = ctx.createOscillator();
    osc1.type = 'triangle';
    osc2.type = 'sine';
    osc3.type = 'sine';
    osc1.frequency.setValueAtTime(freq, now);
    osc2.frequency.setValueAtTime(freq * 2, now);
    osc3.frequency.setValueAtTime(freq * 3, now);
    osc2.detune.value = 1.8;

    const g2 = ctx.createGain();
    g2.gain.value = 0.28 * vel;
    const g3 = ctx.createGain();
    g3.gain.value = 0.12 * vel;

    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(Math.min(4800, freq * (3.2 + vel * 3.5)), now);
    filter.frequency.exponentialRampToValueAtTime(Math.max(320, freq * 1.6), now + Math.min(dur, 1.4));

    const env = ctx.createGain();
    const peak = 0.24 * vel * gainScale;
    env.gain.setValueAtTime(0.0001, now);
    env.gain.linearRampToValueAtTime(peak, now + 0.008);
    env.gain.exponentialRampToValueAtTime(peak * 0.45, now + 0.16);
    env.gain.setValueAtTime(Math.max(0.0002, peak * 0.25), now + Math.min(dur, 2.5));
    env.gain.exponentialRampToValueAtTime(0.0001, now + dur + releaseSec);

    osc1.connect(filter);
    osc2.connect(g2);
    g2.connect(filter);
    osc3.connect(g3);
    g3.connect(filter);
    filter.connect(env);
    env.connect(this.dryGain!);
    env.connect(this.reverbNode!);

    osc1.start(now);
    osc2.start(now);
    osc3.start(now);
    osc1.stop(now + dur + releaseSec + 0.05);
    osc2.stop(now + dur + releaseSec + 0.05);
    osc3.stop(now + dur + releaseSec + 0.05);
  }

  public playBandPad(rootMidi: number, chordPcs: number[], durationSec: number, gainScale = 0.5): void {
    if (gainScale <= 0.001) return;
    const ctx = this.ensureContext();
    const now = ctx.currentTime;
    const dur = Math.max(0.25, Math.min(6, durationSec));

    // Soft bass + warm pad chord
    const bassOsc = ctx.createOscillator();
    const bassEnv = ctx.createGain();
    bassOsc.type = 'sine';
    bassOsc.frequency.setValueAtTime(midiToFreq(rootMidi), now);
    bassEnv.gain.setValueAtTime(0.0001, now);
    bassEnv.gain.linearRampToValueAtTime(0.16 * gainScale, now + 0.03);
    bassEnv.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.14);
    bassOsc.connect(bassEnv);
    bassEnv.connect(this.dryGain!);
    bassOsc.start(now);
    bassOsc.stop(now + dur + 0.18);

    const padFilter = ctx.createBiquadFilter();
    padFilter.type = 'lowpass';
    padFilter.frequency.value = 950;
    const padEnv = ctx.createGain();
    padEnv.gain.setValueAtTime(0.0001, now);
    padEnv.gain.linearRampToValueAtTime(0.04 * gainScale, now + 0.14);
    padEnv.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.22);
    padFilter.connect(padEnv);
    padEnv.connect(this.reverbNode!);

    for (const pc of chordPcs.slice(0, 4)) {
      const osc = ctx.createOscillator();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(midiToFreq(48 + pc), now);
      osc.connect(padFilter);
      osc.start(now);
      osc.stop(now + dur + 0.26);
    }
  }

  public playMetronomeClick(isDownbeat: boolean, gainScale = 0.45): void {
    if (gainScale <= 0.001) return;
    const ctx = this.ensureContext();
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const env = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(isDownbeat ? 1180 : 840, now);
    env.gain.setValueAtTime(0.0001, now);
    env.gain.linearRampToValueAtTime((isDownbeat ? 0.26 : 0.16) * gainScale, now + 0.003);
    env.gain.exponentialRampToValueAtTime(0.0001, now + 0.05);
    osc.connect(env);
    env.connect(this.dryGain!);
    osc.start(now);
    osc.stop(now + 0.06);
  }
}

export const audioEngine = new WebAudioEngine();
