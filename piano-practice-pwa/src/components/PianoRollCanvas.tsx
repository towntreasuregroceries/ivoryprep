import React, { useEffect, useRef, useState } from 'react';
import type { KeyLayout } from '../music/pianoLayout';
import type { FingerNumber, SongData } from '../types/music';
import { formatChordSymbol, getBeatsPerBar, keyPreferFlats, midiToNoteName, transposePc } from '../music/theory';

interface PianoRollCanvasProps {
  song: SongData;
  currentBeat: number;
  transposeSemitones: number;
  keyLayouts: KeyLayout[];
  muteLH: boolean;
  muteRH: boolean;
  fingerByNoteId: Map<string, FingerNumber>;
  showFingerings: boolean;
  onScrubBeat: (nextBeat: number) => void;
  /** Score editing (Songscription-style): drag notes to fix pitch/timing */
  editMode?: boolean;
  selectedNoteIds?: Set<string>;
  onSelectNotes?: (ids: string[], additive: boolean) => void;
  onNudgeSelection?: (dSemitones: number, dBeats: number) => void;
}

const VISIBLE_BEATS = 6.5;

function visTopOf(a: number, b: number): number {
  return Math.min(a, b);
}

export const PianoRollCanvas: React.FC<PianoRollCanvasProps> = ({
  song,
  currentBeat,
  transposeSemitones,
  keyLayouts,
  muteLH,
  muteRH,
  fingerByNoteId,
  showFingerings,
  onScrubBeat,
  editMode = false,
  selectedNoteIds,
  onSelectNotes,
  onNudgeSelection,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragStateRef = useRef<{ active: boolean; lastY: number; beat: number }>({
    active: false,
    lastY: 0,
    beat: currentBeat,
  });
  const currentBeatRef = useRef(currentBeat);
  currentBeatRef.current = currentBeat;

  const [isDragging, setIsDragging] = useState(false);
  const [showHint, setShowHint] = useState(true);
  const [canvasSize, setCanvasSize] = useState({ width: 0, height: 0 });

  // --- Note editing (click to select, drag to re-pitch/re-time) ---------------
  const noteRectsRef = useRef<Array<{ id: string; x: number; y: number; w: number; h: number }>>([]);
  const editDragRef = useRef<{
    active: boolean;
    startX: number;
    startY: number;
    pickIdx: number;
    height: number;
  }>({ active: false, startX: 0, startY: 0, pickIdx: 0, height: 1 });
  const [dragPreview, setDragPreview] = useState<{ dSemitones: number; dBeats: number } | null>(null);
  const selectedKey = selectedNoteIds ? Array.from(selectedNoteIds).join(',') : '';
  const sortedKeyMidisRef = useRef<number[]>([]);
  sortedKeyMidisRef.current = [...keyLayouts].map((k) => k.midi).sort((a, b) => a - b);

  const hitTest = (px: number, py: number): number => {
    const rects = noteRectsRef.current;
    // Topmost (visually nearest the hit line) wins on overlap.
    for (let i = rects.length - 1; i >= 0; i--) {
      const r = rects[i];
      if (px >= r.x && px <= r.x + r.w && py >= r.y && py <= r.y + r.h) return i;
    }
    return -1;
  };

  const keyIndexAtX = (x: number, width: number): number => {
    const midis = sortedKeyMidisRef.current;
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < midis.length; i++) {
      const layout = layoutByMidi.current.get(midis[i]);
      if (!layout) continue;
      const cx = (layout.x + layout.width / 2) * width;
      const d = Math.abs(cx - x);
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
    return best;
  };

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const updateSize = () => {
      const nextW = Math.round(el.clientWidth);
      const nextH = Math.round(el.clientHeight);
      setCanvasSize((prev) =>
        prev.width === nextW && prev.height === nextH ? prev : { width: nextW, height: nextH }
      );
    };
    updateSize();
    const ro = new ResizeObserver(updateSize);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const layoutByMidi = useRef<Map<number, KeyLayout>>(new Map());
  layoutByMidi.current = new Map(keyLayouts.map((k) => [k.midi, k]));

  // Non-passive wheel listener for smooth beat-by-beat scrub without page jump
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      setShowHint(false);
      // Scroll down = pull upcoming notes down toward keyboard (advance beat)
      const deltaBeats = e.deltaY * 0.008;
      const next = Math.max(0, Math.min(song.totalBeats, currentBeatRef.current + deltaBeats));
      onScrubBeat(next);
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [song.totalBeats, onScrubBeat]);

  // Pointer drag scrub (touch + mouse) — or note editing when a note is grabbed
  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    setShowHint(false);
    const rect = e.currentTarget.getBoundingClientRect();

    if (editMode) {
      const px = e.clientX - rect.left;
      const py = e.clientY - rect.top;
      const idx = hitTest(px, py);
      if (idx >= 0) {
        const picked = noteRectsRef.current[idx];
        const already = selectedNoteIds?.has(picked.id) ?? false;
        if (!already) {
          onSelectNotes?.([picked.id], e.shiftKey);
        } else if (e.shiftKey) {
          onSelectNotes?.([picked.id], true);
        }
        editDragRef.current = {
          active: true,
          startX: px,
          startY: py,
          pickIdx: keyIndexAtX(px, rect.width),
          height: Math.max(120, rect.height),
        };
        setDragPreview({ dSemitones: 0, dBeats: 0 });
        e.currentTarget.setPointerCapture(e.pointerId);
        return;
      }
      // Empty staff -> clear selection, then fall through to scrubbing
      if (!e.shiftKey) onSelectNotes?.([], false);
    }

    setIsDragging(true);
    dragStateRef.current = {
      active: true,
      lastY: e.clientY,
      beat: currentBeatRef.current,
    };
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (editDragRef.current.active) {
      const rect = e.currentTarget.getBoundingClientRect();
      const px = e.clientX - rect.left;
      const py = e.clientY - rect.top;
      const dSemis = keyIndexAtX(px, rect.width) - editDragRef.current.pickIdx;
      const rawBeats = ((py - editDragRef.current.startY) / editDragRef.current.height) * VISIBLE_BEATS;
      const dBeats = Math.round(rawBeats / 0.25) * 0.25;
      setDragPreview({ dSemitones: dSemis, dBeats });
      return;
    }
    if (!dragStateRef.current.active) return;
    const dy = e.clientY - dragStateRef.current.lastY;
    dragStateRef.current.lastY = e.clientY;
    const height = Math.max(120, e.currentTarget.clientHeight);
    // Pull down on roll (dy > 0) brings upcoming notes down (advances beat); drag up rewinds
    const deltaBeats = (dy / height) * VISIBLE_BEATS;
    const next = Math.max(0, Math.min(song.totalBeats, dragStateRef.current.beat + deltaBeats));
    dragStateRef.current.beat = next;
    onScrubBeat(next);
  };

  const handlePointerUp = () => {
    if (editDragRef.current.active) {
      const preview = dragPreview;
      editDragRef.current.active = false;
      setDragPreview(null);
      if (preview && (preview.dSemitones !== 0 || preview.dBeats !== 0)) {
        onNudgeSelection?.(preview.dSemitones, preview.dBeats);
      }
      return;
    }
    dragStateRef.current.active = false;
    setIsDragging(false);
  };

  // Render falling notes at 60fps
  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = container.clientWidth;
    const height = container.clientHeight;
    if (width <= 0 || height <= 0) return;

    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);

    // Background gradient
    const bg = ctx.createLinearGradient(0, 0, 0, height);
    bg.addColorStop(0, '#141411');
    bg.addColorStop(1, '#1d1c17');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, width, height);

    const hitY = height - 8;
    const pxPerBeat = (hitY - 12) / VISIBLE_BEATS;

    // Vertical guide lines aligned with white keys
    for (const k of keyLayouts) {
      if (!k.isBlack) {
        const x = k.x * width;
        ctx.strokeStyle = k.midi % 12 === 0 ? 'rgba(255,255,255,0.12)' : 'rgba(255,255,255,0.035)';
        ctx.lineWidth = k.midi % 12 === 0 ? 1 : 0.7;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
        ctx.stroke();
      }
    }

    // Horizontal beat & bar lines
    const beatsPerBar = getBeatsPerBar(song.timeSignature);
    const targetKeyPc = transposePc(song.keyPc, transposeSemitones);
    const startBeatInt = Math.max(0, Math.floor(currentBeat));
    const endBeatInt = Math.min(song.totalBeats, Math.ceil(currentBeat + VISIBLE_BEATS + 1));
    for (let b = startBeatInt; b <= endBeatInt; b++) {
      const y = hitY - (b - currentBeat) * pxPerBeat;
      if (y < 0 || y > hitY) continue;
      const isBar = b % beatsPerBar === 0;
      ctx.strokeStyle = isBar ? 'rgba(247,242,231,0.22)' : 'rgba(247,242,231,0.06)';
      ctx.lineWidth = isBar ? 1.2 : 0.7;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();

      if (isBar) {
        ctx.fillStyle = 'rgba(247,242,231,0.42)';
        ctx.font = '10px system-ui, sans-serif';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'alphabetic';
        ctx.fillText(`${Math.floor(b / beatsPerBar) + 1}`, 8, y - 4);
      }
    }

    // Subtle chord symbol badges along left edge (matching Songscription.ai readability)
    let lastChordLabelY = 9999;
    for (const ch of song.chords) {
      if (ch.startBeat < currentBeat - 0.5 || ch.startBeat > currentBeat + VISIBLE_BEATS + 0.5) continue;
      const cy = hitY - (ch.startBeat - currentBeat) * pxPerBeat - 8;
      if (cy < 12 || cy > hitY - 12 || Math.abs(lastChordLabelY - cy) < 20) continue;
      const sym = formatChordSymbol(ch, transposeSemitones, targetKeyPc, song.keyMinor);
      ctx.font = 'bold 10.5px system-ui, -apple-system, sans-serif';
      const tw = ctx.measureText(sym).width;
      ctx.fillStyle = 'rgba(20, 20, 17, 0.78)';
      ctx.beginPath();
      ctx.roundRect(6, cy - 10, tw + 10, 15, 4);
      ctx.fill();
      ctx.fillStyle = 'rgba(247, 242, 231, 0.88)';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(sym, 11, cy - 2.5);
      lastChordLabelY = cy;
    }

    const preferFlats = keyPreferFlats(targetKeyPc, song.keyMinor);
    noteRectsRef.current = [];
    const selected = selectedNoteIds;

    // Falling note blocks
    for (const note of song.notes) {
      const isSelected = selected ? selected.has(note.id) : false;
      const previewForNote = dragPreview && isSelected ? dragPreview : null;
      const effStart = note.startBeat + (previewForNote?.dBeats ?? 0);
      const noteEnd = effStart + note.durationBeats;
      if (noteEnd < currentBeat - 0.1 || effStart > currentBeat + VISIBLE_BEATS + 0.5) continue;

      const midi = note.pitch + (previewForNote?.dSemitones ?? 0) + transposeSemitones;
      const layout = layoutByMidi.current.get(midi);
      if (!layout) continue;

      const x = layout.x * width + 1;
      const w = Math.max(6, layout.width * width - 2);
      const bottomY = hitY - (effStart - currentBeat) * pxPerBeat;
      const topY = hitY - (noteEnd - currentBeat) * pxPerBeat;
      const rawH = bottomY - topY;
      const h = rawH > 7 ? rawH - 1.5 : Math.max(4.5, rawH);

      const isActive = currentBeat >= effStart && currentBeat < noteEnd;
      const isMuted = note.hand === 'L' ? muteLH : muteRH;
      const isGhostFragment = note.durationBeats < 0.08 && note.velocity < 26;

      let fill = note.hand === 'R' ? '#14b8a6' : '#f59e0b';
      if (isActive) fill = note.hand === 'R' ? '#5eead4' : '#fcd34d';
      if (isMuted) fill = '#4b4840';

      ctx.save();
      if (isGhostFragment && !isActive) {
        ctx.globalAlpha = 0.45;
      }

      // Rounded rect
      const r = Math.min(5, w / 3, h / 3);
      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.roundRect(x, bottomY - h, w, h, r);
      ctx.fill();

      // Active highlight border / selection ring
      if (isSelected) {
        ctx.strokeStyle = '#f7f2e7';
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.strokeStyle = 'rgba(45, 212, 191, 0.9)';
        ctx.lineWidth = 1;
        ctx.strokeRect(x - 1.5, bottomY - h - 1.5, w + 3, h + 3);
      } else if (isActive && !isMuted) {
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.6;
        ctx.stroke();
      } else {
        ctx.strokeStyle = 'rgba(0,0,0,0.32)';
        ctx.lineWidth = 1;
        ctx.stroke();
      }
      ctx.restore();

      // Record a generous hit box for click/drag editing
      noteRectsRef.current.push({
        id: note.id,
        x,
        y: Math.min(visTopOf(topY, bottomY), topY) - 2,
        w,
        h: Math.max(8, Math.abs(bottomY - topY) + 4),
      });

      const cx = x + w / 2;
      const visTop = Math.max(topY, 0);
      const visBottom = Math.min(bottomY, hitY);
      const visH = Math.max(0, visBottom - visTop);
      const finger = showFingerings ? fingerByNoteId.get(note.id) : undefined;
      const noteName = midiToNoteName(midi, preferFlats).replace(/\d+$/, '');

      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';

      if (finger && visH >= 12 && w >= 9) {
        const badgeRadius = Math.min(9, Math.max(5.5, w * 0.42));
        // Anchor finger badge near the keyboard hit edge so sustained chords stay readable
        const canStackName = visH >= 34 && w >= 15;
        const badgeY = canStackName
          ? visBottom - badgeRadius - 3.5
          : Math.max(visTop + badgeRadius + 1, Math.min(visBottom - badgeRadius - 1, (visTop + visBottom) / 2));

        if (canStackName) {
          ctx.fillStyle = isMuted ? 'rgba(255,255,255,0.45)' : '#11110e';
          ctx.font = `bold ${w >= 20 ? 10.5 : 8.5}px system-ui, sans-serif`;
          ctx.fillText(noteName, cx, badgeY - badgeRadius - 8.5);
        }

        if (visH >= 15 && w >= 10) {
          // Crisp dark circular badge for unmistakable 1-5 finger numbering
          ctx.fillStyle = isMuted ? 'rgba(20, 20, 17, 0.55)' : 'rgba(17, 17, 14, 0.88)';
          ctx.beginPath();
          ctx.arc(cx, badgeY, badgeRadius, 0, Math.PI * 2);
          ctx.fill();
          if (isActive && !isMuted) {
            ctx.strokeStyle = 'rgba(255,255,255,0.85)';
            ctx.lineWidth = 1;
            ctx.stroke();
          }
          ctx.fillStyle = isMuted ? 'rgba(255,255,255,0.5)' : '#f7f2e7';
          ctx.font = `800 ${Math.max(8, Math.min(11, badgeRadius * 1.4))}px system-ui, sans-serif`;
          ctx.fillText(String(finger), cx, badgeY + 0.4);
        } else {
          ctx.fillStyle = isMuted ? 'rgba(255,255,255,0.45)' : '#11110e';
          ctx.font = '800 9px system-ui, sans-serif';
          ctx.fillText(String(finger), cx, (visTop + visBottom) / 2 + 0.3);
        }
      } else if (visH >= 18 && w >= 16) {
        // Note label inside taller bars when fingerings are hidden
        ctx.fillStyle = isMuted ? 'rgba(255,255,255,0.45)' : '#11110e';
        ctx.font = 'bold 10px system-ui, sans-serif';
        ctx.fillText(noteName, cx, (visTop + visBottom) / 2);
      }
    }

    // Glowing hit line at keyboard top
    ctx.shadowColor = '#2dd4bf';
    ctx.shadowBlur = 10;
    ctx.fillStyle = '#2dd4bf';
    ctx.fillRect(0, hitY, width, 3);
    ctx.shadowBlur = 0;

    ctx.restore();
  }, [song, currentBeat, transposeSemitones, keyLayouts, muteLH, muteRH, fingerByNoteId, showFingerings, canvasSize, dragPreview, selectedKey]);

  return (
    <div
      ref={containerRef}
      className={`roll-container ${isDragging ? 'dragging' : ''} ${editMode ? 'editing' : ''}`}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
    >
      <canvas ref={canvasRef} className="roll-canvas" />
      {showHint && (
        <div className="roll-hint-pill">
          {editMode ? 'Click a note to select · drag to re-pitch/re-time · Del removes' : 'Drag or scroll roll to scrub'}
        </div>
      )}
    </div>
  );
};
