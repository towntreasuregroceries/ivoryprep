import { useCallback, useMemo, useRef, useState } from 'react';
import type { SongData } from '../types/music';

/**
 * Undo/redo history for the song library.
 *
 * Songscription lets you "change any note" — so every mutation here goes through
 * `commit`, which snapshots the previous library state. Snapshots are structural
 * (the notes arrays are replaced immutably by editOps), so this stays cheap for
 * realistic scores.
 */
export interface SongHistory {
  songs: SongData[];
  /** Replace the whole library and push an undo step. */
  commit: (next: SongData[]) => void;
  /** Replace one song's notes (the common edit path). */
  commitSong: (songId: string, updater: (song: SongData) => SongData) => void;
  /** Library change that should NOT be undoable (e.g. first load). */
  reset: (next: SongData[]) => void;
  undo: () => void;
  redo: () => void;
  canUndo: boolean;
  canRedo: boolean;
  /** Number of steps currently on the undo stack (used for subtle UI labels). */
  depth: number;
}

const MAX_HISTORY = 80;

export function useSongHistory(initial: SongData[]): SongHistory {
  const [present, setPresent] = useState<SongData[]>(initial);
  const pastRef = useRef<SongData[][]>([]);
  const futureRef = useRef<SongData[][]>([]);
  const [version, setVersion] = useState(0);

  const commit = useCallback(
    (next: SongData[]) => {
      setPresent((prev) => {
        pastRef.current.push(prev);
        if (pastRef.current.length > MAX_HISTORY) pastRef.current.shift();
        futureRef.current = [];
        return next;
      });
      setVersion((v) => v + 1);
    },
    []
  );

  const commitSong = useCallback(
    (songId: string, updater: (song: SongData) => SongData) => {
      setPresent((prev) => {
        const next = prev.map((s) => (s.id === songId ? updater(s) : s));
        if (next.every((s, i) => s === prev[i])) return prev; // no-op edit
        pastRef.current.push(prev);
        if (pastRef.current.length > MAX_HISTORY) pastRef.current.shift();
        futureRef.current = [];
        return next;
      });
      setVersion((v) => v + 1);
    },
    []
  );

  const reset = useCallback((next: SongData[]) => {
    pastRef.current = [];
    futureRef.current = [];
    setPresent(next);
    setVersion((v) => v + 1);
  }, []);

  const undo = useCallback(() => {
    const prev = pastRef.current.pop();
    if (!prev) return;
    setPresent((cur) => {
      futureRef.current.push(cur);
      return prev;
    });
    setVersion((v) => v + 1);
  }, []);

  const redo = useCallback(() => {
    const next = futureRef.current.pop();
    if (!next) return;
    setPresent((cur) => {
      pastRef.current.push(cur);
      return next;
    });
    setVersion((v) => v + 1);
  }, []);

  return useMemo(
    () => ({
      songs: present,
      commit,
      commitSong,
      reset,
      undo,
      redo,
      canUndo: pastRef.current.length > 0,
      canRedo: futureRef.current.length > 0,
      depth: pastRef.current.length,
    }),
    [present, commit, commitSong, reset, undo, redo, version]
  );
}
