/**
 * Zero-dependency ZIP reading + Colab-bundle classification.
 *
 * The Colab notebook exports `<song>.json`, `<song>.mid`, `original.mp3`,
 * `isolated_piano.mp3` and `band_minus_piano.mp3`. Downloading the Colab output
 * folder gives you a ZIP — this module unpacks it in the browser with the
 * built-in `DecompressionStream('deflate-raw')` (no JSZip, no network, no
 * backend), then groups the entries so one drop can load score + audio + stems.
 */

const EOCD_SIG = 0x06054b50;
const CEN_SIG = 0x02014b50;
const LOC_SIG = 0x04034b50;

function mimeFor(name: string): string {
  const ext = name.toLowerCase().split('.').pop() ?? '';
  switch (ext) {
    case 'json':
      return 'application/json';
    case 'mid':
    case 'midi':
      return 'audio/midi';
    case 'mp3':
      return 'audio/mpeg';
    case 'wav':
      return 'audio/wav';
    case 'm4a':
      return 'audio/mp4';
    case 'ogg':
      return 'audio/ogg';
    case 'flac':
      return 'audio/flac';
    default:
      return 'application/octet-stream';
  }
}

function basename(path: string): string {
  const idx = path.lastIndexOf('/');
  return idx >= 0 ? path.slice(idx + 1) : path;
}

async function inflateRaw(bytes: Uint8Array): Promise<Uint8Array> {
  const stream = new Blob([bytes as unknown as BlobPart])
    .stream()
    .pipeThrough(new DecompressionStream('deflate-raw'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/** Extract every file from a ZIP `File` (stored or deflated entries). */
export async function readZipFiles(zip: File): Promise<File[]> {
  if (typeof DecompressionStream === 'undefined') {
    throw new Error(
      'This browser cannot unpack ZIP files. Unzip it first, then pick the .json/.mid and audio files directly.'
    );
  }

  const buffer = await zip.arrayBuffer();
  const view = new DataView(buffer);
  const bytes = new Uint8Array(buffer);

  // Locate the End Of Central Directory record (scan back past the comment)
  let eocd = -1;
  const minEocd = Math.max(0, buffer.byteLength - 0xffff - 22);
  for (let i = buffer.byteLength - 22; i >= minEocd; i--) {
    if (view.getUint32(i, true) === EOCD_SIG) {
      eocd = i;
      break;
    }
  }
  if (eocd < 0) throw new Error('That file is not a readable ZIP archive.');

  const entryCount = view.getUint16(eocd + 10, true);
  const cenOffset = view.getUint32(eocd + 16, true);

  const out: File[] = [];
  let ptr = cenOffset;

  for (let n = 0; n < entryCount; n++) {
    if (ptr + 46 > buffer.byteLength || view.getUint32(ptr, true) !== CEN_SIG) break;

    const method = view.getUint16(ptr + 10, true);
    const compressedSize = view.getUint32(ptr + 20, true);
    const nameLen = view.getUint16(ptr + 28, true);
    const extraLen = view.getUint16(ptr + 30, true);
    const commentLen = view.getUint16(ptr + 32, true);
    const localOffset = view.getUint32(ptr + 42, true);
    const name = new TextDecoder().decode(bytes.subarray(ptr + 46, ptr + 46 + nameLen));

    ptr += 46 + nameLen + extraLen + commentLen;

    // Directory entry
    if (name.endsWith('/') || compressedSize === 0) continue;

    if (localOffset + 30 > buffer.byteLength || view.getUint32(localOffset, true) !== LOC_SIG) {
      continue;
    }
    const locNameLen = view.getUint16(localOffset + 26, true);
    const locExtraLen = view.getUint16(localOffset + 28, true);
    const dataStart = localOffset + 30 + locNameLen + locExtraLen;
    const dataEnd = Math.min(buffer.byteLength, dataStart + compressedSize);
    const raw = bytes.subarray(dataStart, dataEnd);

    let data: Uint8Array;
    if (method === 0) {
      data = raw;
    } else if (method === 8) {
      try {
        data = await inflateRaw(raw);
      } catch {
        continue; // skip entries we cannot inflate (e.g. encrypted)
      }
    } else {
      continue;
    }

    const fileName = basename(name);
    if (!fileName || fileName.startsWith('.')) continue;
    out.push(new File([data as unknown as BlobPart], fileName, { type: mimeFor(fileName) }));
  }

  if (out.length === 0) throw new Error('The ZIP contained no readable files.');
  return out;
}

export interface ColabBundle {
  /** Song score file (.json preferred, else .mid/.midi) */
  score: File | null;
  /** Backing/original audio */
  band: File | null;
  /** Isolated piano stem */
  piano: File | null;
  /** Anything else (ignored by the importer, listed in the toast) */
  other: File[];
}

const AUDIO_RE = /\.(mp3|wav|m4a|flac|ogg|aac)$/i;
const MIDI_RE = /\.(mid|midi)$/i;
const JSON_RE = /\.json$/i;

/**
 * Group a dropped file list into score / band audio / piano stem.
 * Handles the notebook's own names (`original.mp3`, `isolated_piano.mp3`,
 * `band_minus_piano.mp3`) and generic names from a re-zipped folder.
 */
export function classifyBundle(files: File[]): ColabBundle {
  const jsonFiles = files.filter((f) => JSON_RE.test(f.name));
  const midiFiles = files.filter((f) => MIDI_RE.test(f.name));
  const audioFiles = files.filter((f) => AUDIO_RE.test(f.name));

  const score =
    jsonFiles.find((f) => !/chord|meta|summary/i.test(f.name)) ??
    jsonFiles[0] ??
    midiFiles.find((f) => !/cover|arranged/i.test(f.name)) ??
    midiFiles[0] ??
    null;

  const isPiano = (f: File) => /piano/i.test(f.name) && !/band|minus|backing/i.test(f.name);
  const isBand = (f: File) =>
    /original|band|minus|backing|song|mix/i.test(f.name) || f.name === 'original.mp3';

  const piano = audioFiles.find(isPiano) ?? audioFiles.find((f) => !isBand(f)) ?? null;
  const band =
    audioFiles.find(isBand) ??
    audioFiles.find((f) => f !== piano) ??
    null;

  const used = new Set<string>([score?.name ?? '', band?.name ?? '', piano?.name ?? '']);
  const other = files.filter((f) => !used.has(f.name));

  return { score, band, piano, other };
}
