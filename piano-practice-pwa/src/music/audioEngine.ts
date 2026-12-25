import { midiToFreq } from './theory';

/**
 * Lightweight Web Audio synthesizer for piano (RH/LH), subtle bass/pad band backing,
 * and metronome clicks — zero external samples required.
 */
class WebAudioEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;

  public ensureContext(): AudioContext {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.ctx = new AudioCtx();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 0.82;
      this.masterGain.connect(this.ctx.destination);
    }
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
    return this.ctx;
  }

  public getContext(): AudioContext | null {
    return this.ctx;
  }

  public playPianoNote(midi: number, durationSec: number, velocity = 90, gainScale = 0.7): void {
    if (gainScale <= 0.001) return;
    const ctx = this.ensureContext();
    const now = ctx.currentTime;
    const freq = midiToFreq(midi);
    const vel = Math.max(0.15, Math.min(1, velocity / 127));
    const dur = Math.max(0.12, Math.min(4.5, durationSec));

    // Warm electric-acoustic piano voice (fundamental + 2nd harmonic + soft tine attack)
    const osc1 = ctx.createOscillator();
    const osc2 = ctx.createOscillator();
    const filter = ctx.createBiquadFilter();
    const env = ctx.createGain();

    osc1.type = 'triangle';
    osc1.frequency.setValueAtTime(freq, now);

    osc2.type = 'sine';
    osc2.frequency.setValueAtTime(freq * 2, now);

    const osc2Gain = ctx.createGain();
    osc2Gain.gain.value = 0.22 * vel;

    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(Math.min(5200, freq * (4 + vel * 3)), now);
    filter.frequency.exponentialRampToValueAtTime(Math.max(420, freq * 2.1), now + dur * 0.8);

    const peak = 0.24 * vel * gainScale;
    env.gain.setValueAtTime(0.0001, now);
    env.gain.linearRampToValueAtTime(peak, now + 0.012);
    env.gain.exponentialRampToValueAtTime(peak * 0.42, now + 0.14);
    env.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.18);

    osc1.connect(filter);
    osc2.connect(osc2Gain);
    osc2Gain.connect(filter);
    filter.connect(env);
    env.connect(this.masterGain!);

    osc1.start(now);
    osc2.start(now);
    osc1.stop(now + dur + 0.22);
    osc2.stop(now + dur + 0.22);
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
    bassEnv.gain.linearRampToValueAtTime(0.18 * gainScale, now + 0.03);
    bassEnv.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.12);
    bassOsc.connect(bassEnv);
    bassEnv.connect(this.masterGain!);
    bassOsc.start(now);
    bassOsc.stop(now + dur + 0.15);

    const padFilter = ctx.createBiquadFilter();
    padFilter.type = 'lowpass';
    padFilter.frequency.value = 1100;
    const padEnv = ctx.createGain();
    padEnv.gain.setValueAtTime(0.0001, now);
    padEnv.gain.linearRampToValueAtTime(0.045 * gainScale, now + 0.12);
    padEnv.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.2);
    padFilter.connect(padEnv);
    padEnv.connect(this.masterGain!);

    for (const pc of chordPcs.slice(0, 4)) {
      const osc = ctx.createOscillator();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(midiToFreq(48 + pc), now);
      osc.connect(padFilter);
      osc.start(now);
      osc.stop(now + dur + 0.24);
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
    env.gain.linearRampToValueAtTime((isDownbeat ? 0.28 : 0.18) * gainScale, now + 0.003);
    env.gain.exponentialRampToValueAtTime(0.0001, now + 0.055);
    osc.connect(env);
    env.connect(this.masterGain!);
    osc.start(now);
    osc.stop(now + 0.065);
  }
}

export const audioEngine = new WebAudioEngine();
