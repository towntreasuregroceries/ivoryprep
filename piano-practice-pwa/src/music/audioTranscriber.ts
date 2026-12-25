import type { ChordEvent, Hand, NoteEvent, SongData } from '../types/music';
import { mod12 } from './theory';

export interface TranscribeProgress {
  stage: string;
  pct: number; // 0..100
}

// Krumhansl-Schmuckler key profiles for major & minor key detection
const MAJOR_PROFILE = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const MINOR_PROFILE = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

/** In-place iterative Cooley-Tukey radix-2 FFT */
function fft(re: Float32Array, im: Float32Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      const half = len >> 1;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextWRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextWRe;
      }
    }
  }
}

function mixdownAndResample(buffer: AudioBuffer, targetSr: number): Float32Array {
  const chCount = buffer.numberOfChannels;
  const srcLen = buffer.length;
  const ratio = buffer.sampleRate / targetSr;
  const outLen = Math.max(1, Math.floor(srcLen / ratio));
  const out = new Float32Array(outLen);

  // Cap at 6 minutes to keep mobile browser memory safe
  const maxSamples = Math.min(outLen, targetSr * 360);
  const channels: Float32Array[] = [];
  for (let c = 0; c < chCount; c++) channels.push(buffer.getChannelData(c));

  for (let i = 0; i < maxSamples; i++) {
    const srcIdx = Math.min(srcLen - 1, Math.floor(i * ratio));
    let sum = 0;
    for (let c = 0; c < chCount; c++) sum += channels[c][srcIdx];
    out[i] = sum / chCount;
  }
  return maxSamples < outLen ? out.subarray(0, maxSamples) : out;
}

function detectKey(notes: NoteEvent[]): { keyPc: number; keyMinor: boolean } {
  const chroma = new Float64Array(12);
  for (const n of notes) {
    chroma[mod12(n.pitch)] += n.durationBeats * (0.5 + n.velocity / 254);
  }
  let bestScore = -Infinity;
  let bestPc = 0;
  let bestMinor = false;

  const corr = (a: Float64Array, profile: number[], shift: number) => {
    let meanA = 0;
    let meanP = 0;
    for (let i = 0; i < 12; i++) {
      meanA += a[i];
      meanP += profile[i];
    }
    meanA /= 12;
    meanP /= 12;
    let num = 0;
    let dA = 0;
    let dP = 0;
    for (let i = 0; i < 12; i++) {
      const x = a[(i + shift) % 12] - meanA;
      const y = profile[i] - meanP;
      num += x * y;
      dA += x * x;
      dP += y * y;
    }
    return dA > 0 && dP > 0 ? num / Math.sqrt(dA * dP) : 0;
  };

  for (let pc = 0; pc < 12; pc++) {
    const maj = corr(chroma, MAJOR_PROFILE, pc);
    if (maj > bestScore) {
      bestScore = maj;
      bestPc = pc;
      bestMinor = false;
    }
    const min = corr(chroma, MINOR_PROFILE, pc);
    if (min > bestScore) {
      bestScore = min;
      bestPc = pc;
      bestMinor = true;
    }
  }
  return { keyPc: bestPc, keyMinor: bestMinor };
}

function estimateBpm(flux: Float32Array, hopSec: number): number {
  const minBpm = 62;
  const maxBpm = 168;
  const minLag = Math.max(1, Math.floor(60 / (maxBpm * hopSec)));
  const maxLag = Math.min(flux.length - 1, Math.ceil(60 / (minBpm * hopSec)));

  let bestLag = Math.round(60 / (100 * hopSec));
  let bestVal = -Infinity;

  for (let lag = minLag; lag <= maxLag; lag++) {
    let sum = 0;
    const n = Math.min(flux.length - lag, 900);
    for (let i = 0; i < n; i++) sum += flux[i] * flux[i + lag];
    // Mild prior toward 90-125 BPM to prevent octave halving/doubling
    const bpm = 60 / (lag * hopSec);
    const weight = 1 - 0.18 * Math.pow((bpm - 108) / 70, 2);
    const score = sum * weight;
    if (score > bestVal) {
      bestVal = score;
      bestLag = lag;
    }
  }
  const bpm = Math.round(60 / (bestLag * hopSec));
  return Math.max(60, Math.min(180, bpm));
}

function inferChords(notes: NoteEvent[], totalBeats: number, beatsPerBar: number): ChordEvent[] {
  const chords: ChordEvent[] = [];
  for (let b = 0; b < totalBeats; b += beatsPerBar) {
    const barNotes = notes.filter((n) => n.startBeat >= b && n.startBeat < b + beatsPerBar);
    if (barNotes.length === 0) continue;

    const weights = new Float64Array(12);
    for (const n of barNotes) weights[mod12(n.pitch)] += n.durationBeats;
    const low = barNotes.reduce((a, c) => (a.pitch <= c.pitch ? a : c));
    const bassPc = mod12(low.pitch);

    // Pick root with strongest triad support
    let bestRoot = bassPc;
    let bestScore = -1;
    let bestQuality = '';
    for (let r = 0; r < 12; r++) {
      const majScore = weights[r] * 1.4 + weights[(r + 4) % 12] + weights[(r + 7) % 12] * 0.9;
      const minScore = weights[r] * 1.4 + weights[(r + 3) % 12] + weights[(r + 7) % 12] * 0.9;
      if (majScore > bestScore) {
        bestScore = majScore;
        bestRoot = r;
        bestQuality = weights[(r + 11) % 12] > 0.35 ? 'maj7' : weights[(r + 10) % 12] > 0.35 ? '7' : '';
      }
      if (minScore > bestScore) {
        bestScore = minScore;
        bestRoot = r;
        bestQuality = weights[(r + 10) % 12] > 0.35 ? 'm7' : 'm';
      }
    }
    chords.push({
      startBeat: b,
      durationBeats: beatsPerBar,
      rootPc: bestRoot,
      quality: bestQuality,
      bassPc: bassPc !== bestRoot ? bassPc : undefined,
    });
  }
  return chords;
}

/**
 * Fast client-side polyphonic audio-to-piano transcription (zero external model download).
 * Works offline on MP3, WAV, M4A, OGG, and FLAC files directly in the browser.
 */
export async function transcribeAudioFileInBrowser(
  file: File,
  audioCtx: AudioContext,
  onProgress?: (p: TranscribeProgress) => void
): Promise<{ song: SongData; audioBuffer: AudioBuffer }> {
  onProgress?.({ stage: 'Decoding audio file…', pct: 10 });
  const rawBytes = await file.arrayBuffer();
  const audioBuffer = await audioCtx.decodeAudioData(rawBytes.slice(0));

  onProgress?.({ stage: 'Analyzing frequency spectrum…', pct: 28 });
  const targetSr = 11025;
  const mono = mixdownAndResample(audioBuffer, targetSr);

  const fftSize = 2048;
  const hopSize = 512; // ~46.4 ms
  const hopSec = hopSize / targetSr;
  const numFrames = Math.max(1, Math.floor((mono.length - fftSize) / hopSize));

  // Hann window
  const win = new Float32Array(fftSize);
  for (let i = 0; i < fftSize; i++) win[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (fftSize - 1)));

  const minMidi = 36; // C2
  const maxMidi = 84; // C6
  const numPitches = maxMidi - minMidi + 1;

  // Map each MIDI pitch to nearest FFT bin range
  const binCenters = new Int32Array(numPitches);
  for (let p = 0; p < numPitches; p++) {
    const freq = 440 * Math.pow(2, (minMidi + p - 69) / 12);
    binCenters[p] = Math.round((freq * fftSize) / targetSr);
  }

  const pitchMag = new Float32Array(numFrames * numPitches);
  const flux = new Float32Array(numFrames);
  const re = new Float32Array(fftSize);
  const im = new Float32Array(fftSize);
  const prevMag = new Float32Array(numPitches);

  let globalMax = 1e-6;

  for (let f = 0; f < numFrames; f++) {
    const offset = f * hopSize;
    for (let i = 0; i < fftSize; i++) {
      re[i] = mono[offset + i] * win[i];
      im[i] = 0;
    }
    fft(re, im);

    let frameFlux = 0;
    for (let p = 0; p < numPitches; p++) {
      const k = binCenters[p];
      let best = 0;
      for (let dk = -1; dk <= 1; dk++) {
        const idx = Math.max(1, Math.min(fftSize / 2 - 1, k + dk));
        const m = Math.hypot(re[idx], im[idx]);
        if (m > best) best = m;
      }
      pitchMag[f * numPitches + p] = best;
      if (best > globalMax) globalMax = best;
      const diff = best - prevMag[p];
      if (diff > 0) frameFlux += diff;
      prevMag[p] = best;
    }
    flux[f] = frameFlux;

    if (f % 80 === 0) {
      const pct = 28 + Math.round((f / numFrames) * 44);
      onProgress?.({ stage: `Scanning notes (${Math.round((f / numFrames) * 100)}%)…`, pct });
      // Yield briefly to keep mobile UI responsive
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  onProgress?.({ stage: 'Detecting BPM & splitting LH/RH…', pct: 78 });
  const bpm = estimateBpm(flux, hopSec);

  // Normalize magnitudes & lightly suppress 2nd harmonic (octave above) to reduce phantom notes
  for (let f = 0; f < numFrames; f++) {
    const base = f * numPitches;
    for (let p = 0; p < numPitches; p++) {
      pitchMag[base + p] /= globalMax;
    }
    for (let p = 0; p + 12 < numPitches; p++) {
      const fund = pitchMag[base + p];
      if (fund > 0.14) {
        pitchMag[base + p + 12] = Math.max(0, pitchMag[base + p + 12] - fund * 0.42);
      }
    }
  }

  // Extract polyphonic notes (top simultaneous peaks per onset frame)
  interface RawNote {
    pitch: number;
    startSec: number;
    endSec: number;
    velocity: number;
  }
  const rawNotes: RawNote[] = [];
  const activeStart = new Int32Array(numPitches).fill(-1);
  const activePeak = new Float32Array(numPitches);

  const onsetThresh = 0.18;
  const sustainThresh = 0.095;
  const maxPoly = 6;

  for (let f = 1; f < numFrames; f++) {
    const base = f * numPitches;
    const prevBase = (f - 1) * numPitches;

    // Close decayed active notes
    for (let p = 0; p < numPitches; p++) {
      if (activeStart[p] !== -1) {
        const cur = pitchMag[base + p];
        if (cur < sustainThresh || (f - activeStart[p]) * hopSec > 2.4) {
          const dur = (f - activeStart[p]) * hopSec;
          if (dur >= 0.09) {
            rawNotes.push({
              pitch: minMidi + p,
              startSec: activeStart[p] * hopSec,
              endSec: f * hopSec,
              velocity: Math.max(48, Math.min(122, Math.round(55 + activePeak[p] * 70))),
            });
          }
          activeStart[p] = -1;
          activePeak[p] = 0;
        } else if (cur > activePeak[p]) {
          activePeak[p] = cur;
        }
      }
    }

    // Find new note candidates on rising energy
    const cands: Array<{ p: number; score: number }> = [];
    for (let p = 1; p < numPitches - 1; p++) {
      const cur = pitchMag[base + p];
      const prev = pitchMag[prevBase + p];
      const isLocalPeak = cur >= pitchMag[base + p - 1] && cur >= pitchMag[base + p + 1];
      if (isLocalPeak && cur > onsetThresh && cur > prev * 1.25 && activeStart[p] === -1) {
        cands.push({ p, score: cur });
      }
    }
    cands.sort((a, b) => b.score - a.score);
    for (const c of cands.slice(0, maxPoly)) {
      activeStart[c.p] = f;
      activePeak[c.p] = c.score;
    }
  }

  // Close any trailing notes
  for (let p = 0; p < numPitches; p++) {
    if (activeStart[p] !== -1) {
      const dur = (numFrames - activeStart[p]) * hopSec;
      if (dur >= 0.09) {
        rawNotes.push({
          pitch: minMidi + p,
          startSec: activeStart[p] * hopSec,
          endSec: numFrames * hopSec,
          velocity: Math.max(48, Math.min(122, Math.round(55 + activePeak[p] * 70))),
        });
      }
    }
  }

  // Quantize gently to 1/4 beat grid & apply dynamic LH/RH split
  rawNotes.sort((a, b) => a.startSec - b.startSec || a.pitch - b.pitch);
  let rollingCenter = 60;
  const notes: NoteEvent[] = rawNotes.map((rn, idx) => {
    const startBeat = Math.round(((rn.startSec * bpm) / 60) * 4) / 4;
    const durBeats = Math.max(0.25, Math.round((((rn.endSec - rn.startSec) * bpm) / 60) * 4) / 4);
    let hand: Hand = rn.pitch < rollingCenter ? 'L' : 'R';
    if (rn.pitch <= 52) hand = 'L';
    else if (rn.pitch >= 67) hand = 'R';
    rollingCenter = rollingCenter * 0.96 + Math.min(66, Math.max(54, rn.pitch)) * 0.04;
    return {
      id: `tx-${idx}`,
      pitch: rn.pitch,
      startBeat,
      durationBeats: durBeats,
      velocity: rn.velocity,
      hand,
    };
  });

  // De-duplicate overlapping identical (pitch, startBeat)
  const seen = new Set<string>();
  const dedupedNotes = notes.filter((n) => {
    const k = `${n.pitch}:${n.startBeat}`;
    if (seen.has(k)) return false;
    seen.add(k);
    return true;
  });

  onProgress?.({ stage: 'Detecting key & chord symbols…', pct: 92 });
  const totalBeatsRaw = Math.max(
    (audioBuffer.duration * bpm) / 60,
    dedupedNotes.reduce((acc, n) => Math.max(acc, n.startBeat + n.durationBeats), 16)
  );
  const totalBeats = Math.ceil(totalBeatsRaw / 4) * 4;
  const { keyPc, keyMinor } = detectKey(dedupedNotes);
  const chords = inferChords(dedupedNotes, totalBeats, 4);

  const song: SongData = {
    id: `tx-${Date.now()}`,
    title: file.name.replace(/\.(mp3|wav|m4a|ogg|flac|aac|webm)$/i, ''),
    artist: 'Transcribed in browser',
    bpm,
    timeSignature: [4, 4],
    keyPc,
    keyMinor,
    totalBeats,
    notes: dedupedNotes,
    chords,
    source: 'gig-pack',
  };

  onProgress?.({ stage: 'Ready to practice!', pct: 100 });
  return { song, audioBuffer };
}
