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
  stopAt: (when: number, timeConst?: number) => void;
  midi: number;
  startAt: number;
  endAt: number;
  peak: number;
}

/**
 * Sampled Salamander Acoustic Grand Piano engine powered by Web Audio API:
 * - 30 real acoustic grand piano samples (A0–C8) loaded lazily & cached in memory
 * - Gentle stereo concert-hall impulse reverb
 * - Velocity-sensitive gain + dynamic brightness filter
 * - Hardware-clock (`startAtSec`) scheduling for jitter-free chord & rhythm timing
 * - Smart voice stealing that protects sustained bass/chord tones
 * - Smooth damper-off release & same-pitch re-articulation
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

      // Gentle master dynamics so loud chords never clip without pumping piano dynamics
      this.compressor = this.ctx.createDynamicsCompressor();
      this.compressor.threshold.value = -6;
      this.compressor.knee.value = 24;
      this.compressor.ratio.value = 2.5;
      this.compressor.attack.value = 0.008;
      this.compressor.release.value = 0.18;

      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 0.92;

      this.dryGain = this.ctx.createGain();
      this.dryGain.gain.value = 0.88;

      this.reverbGain = this.ctx.createGain();
      this.reverbGain.gain.value = 0.24;

      this.reverbNode = this.ctx.createConvolver();
      this.reverbNode.buffer = this.createHallImpulse(this.ctx, 2.1, 2.5);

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
      v.stopAt(now, 0.03);
    }
    this.activeVoices = [];
  }

  /**
   * Steal the least musically important voice when polyphony reaches cap:
   * protect sustained bass/chord roots and prefer voices nearest completion.
   */
  private stealOneVoice(when: number): void {
    if (this.activeVoices.length === 0) return;
    let victimIdx = 0;
    let bestVictimScore = -Infinity;
    for (let i = 0; i < this.activeVoices.length; i++) {
      const v = this.activeVoices[i];
      const remaining = Math.max(0, v.endAt - when);
      const age = Math.max(0, when - v.startAt);
      // Prefer voices that are nearly finished, quiet, high-register, and old
      const bassProtection = v.midi < 55 && remaining > 0.35 ? -8.0 : 0.0;
      const score = age * 0.5 - remaining * 2.2 - v.peak * 1.5 + (v.midi >= 72 ? 0.6 : 0) + bassProtection;
      if (score > bestVictimScore) {
        bestVictimScore = score;
        victimIdx = i;
      }
    }
    const [victim] = this.activeVoices.splice(victimIdx, 1);
    victim?.stopAt(when, 0.06);
  }

  /**
   * Play a grand piano note with realistic velocity, sustain-pedal duration,
   * damper release, and optional sample-accurate `startAtSec` on AudioContext time.
   */
  public playPianoNote(
    midi: number,
    durationSec: number,
    velocity = 90,
    gainScale = 0.85,
    startAtSec?: number,
    pedalHeld = false
  ): void {
    if (gainScale <= 0.001) return;
    const ctx = this.ensureContext();
    const now = ctx.currentTime;
    const start = startAtSec !== undefined ? Math.max(now, startAtSec) : now;
    // Preserve real expressive pp-to-ff playing dynamics without flattening quiet vs loud notes
    const rawVel = Math.max(0.04, Math.min(1, velocity / 127));
    const vel = Math.pow(rawVel, 1.25);
    // Natural acoustic decay curve + sustain duration (up to 12s for pedaled chords)
    const dur = Math.max(0.06, Math.min(12.0, durationSec));
    const releaseSec = Math.min(
      0.7,
      Math.max(0.24, (midi < 48 ? 0.52 : midi < 64 ? 0.38 : 0.26) + (pedalHeld ? 0.14 : 0))
    );

    // Smoothly re-articulate if the exact same pitch is already ringing
    for (let i = this.activeVoices.length - 1; i >= 0; i--) {
      const existing = this.activeVoices[i];
      if (existing.midi === midi && existing.startAt <= start + 0.005) {
        existing.stopAt(start, pedalHeld ? 0.055 : 0.03);
        this.activeVoices.splice(i, 1);
      }
    }
    // High polyphony budget so pedaled chords + arpeggios never choke chord roots
    if (this.activeVoices.length >= 96) {
      this.stealOneVoice(start);
    }

    const closest = this.findClosestSample(midi);
    if (closest) {
      const src = ctx.createBufferSource();
      src.buffer = closest.buffer;
      src.playbackRate.value = Math.pow(2, (midi - closest.sampleMidi) / 12);

      // Wide velocity-dependent hammer brightness (soft notes stay warm, ff notes sparkle)
      const filter = ctx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.frequency.value = Math.min(16500, 900 + Math.pow(vel, 1.1) * 14500);

      const env = ctx.createGain();
      const peak = vel * gainScale * 0.9;
      env.gain.setValueAtTime(peak, start);
      // Let the acoustic Salamander sample decay naturally during key/pedal sustain, then smoothly damp
      env.gain.setValueAtTime(peak, start + dur);
      env.gain.exponentialRampToValueAtTime(0.0001, start + dur + releaseSec);

      src.connect(filter);
      filter.connect(env);
      env.connect(this.dryGain!);
      env.connect(this.reverbNode!);

      src.start(start);
      src.stop(start + dur + releaseSec + 0.08);

      const voice: ActiveVoice = {
        midi,
        startAt: start,
        endAt: start + dur,
        peak,
        stopAt: (when: number, timeConst = 0.04) => {
          try {
            const safeWhen = Math.max(ctx.currentTime, when);
            env.gain.cancelScheduledValues(safeWhen);
            env.gain.setValueAtTime(Math.max(0.0001, Math.min(peak, env.gain.value || peak)), safeWhen);
            env.gain.exponentialRampToValueAtTime(0.0001, safeWhen + Math.max(0.02, timeConst * 2.5));
            src.stop(safeWhen + Math.max(0.03, timeConst * 2.8) + 0.02);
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
    this.playWarmFallbackNote(midi, dur, vel, gainScale, releaseSec, start);
  }

  private playWarmFallbackNote(
    midi: number,
    dur: number,
    vel: number,
    gainScale: number,
    releaseSec: number,
    startAtSec?: number
  ): void {
    const ctx = this.ctx!;
    const now = ctx.currentTime;
    const start = startAtSec !== undefined ? Math.max(now, startAtSec) : now;
    const freq = midiToFreq(midi);

    const osc1 = ctx.createOscillator();
    const osc2 = ctx.createOscillator();
    const osc3 = ctx.createOscillator();
    osc1.type = 'triangle';
    osc2.type = 'sine';
    osc3.type = 'sine';
    osc1.frequency.setValueAtTime(freq, start);
    osc2.frequency.setValueAtTime(freq * 2, start);
    osc3.frequency.setValueAtTime(freq * 3, start);
    osc2.detune.value = 1.8;

    const g2 = ctx.createGain();
    g2.gain.value = 0.28 * vel;
    const g3 = ctx.createGain();
    g3.gain.value = 0.12 * vel;

    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(Math.min(5200, freq * (3.2 + vel * 3.5)), start);
    filter.frequency.exponentialRampToValueAtTime(Math.max(360, freq * 1.6), start + Math.min(dur, 1.8));

    const env = ctx.createGain();
    const peak = 0.24 * vel * gainScale;
    env.gain.setValueAtTime(0.0001, start);
    env.gain.linearRampToValueAtTime(peak, start + 0.008);
    env.gain.exponentialRampToValueAtTime(peak * 0.45, start + 0.16);
    env.gain.setValueAtTime(Math.max(0.0002, peak * 0.25), start + Math.min(dur, 3.0));
    env.gain.exponentialRampToValueAtTime(0.0001, start + dur + releaseSec);

    osc1.connect(filter);
    osc2.connect(g2);
    g2.connect(filter);
    osc3.connect(g3);
    g3.connect(filter);
    filter.connect(env);
    env.connect(this.dryGain!);
    env.connect(this.reverbNode!);

    osc1.start(start);
    osc2.start(start);
    osc3.start(start);
    osc1.stop(start + dur + releaseSec + 0.06);
    osc2.stop(start + dur + releaseSec + 0.06);
    osc3.stop(start + dur + releaseSec + 0.06);
  }

  public playBandPad(
    rootMidi: number,
    chordPcs: number[],
    durationSec: number,
    gainScale = 0.5,
    startAtSec?: number
  ): void {
    if (gainScale <= 0.001) return;
    const ctx = this.ensureContext();
    const now = ctx.currentTime;
    const start = startAtSec !== undefined ? Math.max(now, startAtSec) : now;
    const dur = Math.max(0.25, Math.min(8, durationSec));

    // Soft bass + warm pad chord
    const bassOsc = ctx.createOscillator();
    const bassEnv = ctx.createGain();
    bassOsc.type = 'sine';
    bassOsc.frequency.setValueAtTime(midiToFreq(rootMidi), start);
    bassEnv.gain.setValueAtTime(0.0001, start);
    bassEnv.gain.linearRampToValueAtTime(0.16 * gainScale, start + 0.03);
    bassEnv.gain.exponentialRampToValueAtTime(0.0001, start + dur + 0.16);
    bassOsc.connect(bassEnv);
    bassEnv.connect(this.dryGain!);
    bassOsc.start(start);
    bassOsc.stop(start + dur + 0.2);

    const padFilter = ctx.createBiquadFilter();
    padFilter.type = 'lowpass';
    padFilter.frequency.value = 950;
    const padEnv = ctx.createGain();
    padEnv.gain.setValueAtTime(0.0001, start);
    padEnv.gain.linearRampToValueAtTime(0.04 * gainScale, start + 0.14);
    padEnv.gain.exponentialRampToValueAtTime(0.0001, start + dur + 0.22);
    padFilter.connect(padEnv);
    padEnv.connect(this.reverbNode!);

    for (const pc of chordPcs.slice(0, 4)) {
      const osc = ctx.createOscillator();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(midiToFreq(48 + pc), start);
      osc.connect(padFilter);
      osc.start(start);
      osc.stop(start + dur + 0.26);
    }
  }

  public playMetronomeClick(isDownbeat: boolean, gainScale = 0.45, startAtSec?: number): void {
    if (gainScale <= 0.001) return;
    const ctx = this.ensureContext();
    const now = ctx.currentTime;
    const start = startAtSec !== undefined ? Math.max(now, startAtSec) : now;
    const osc = ctx.createOscillator();
    const env = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(isDownbeat ? 1180 : 840, start);
    env.gain.setValueAtTime(0.0001, start);
    env.gain.linearRampToValueAtTime((isDownbeat ? 0.26 : 0.16) * gainScale, start + 0.003);
    env.gain.exponentialRampToValueAtTime(0.0001, start + 0.05);
    osc.connect(env);
    env.connect(this.dryGain!);
    osc.start(start);
    osc.stop(start + 0.06);
  }
}

export const audioEngine = new WebAudioEngine();
