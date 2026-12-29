import React from 'react';
import { FileAudio, ListMusic, Music2, Plus, Trash2 } from 'lucide-react';
import type { SongData } from '../types/music';
import { formatKeyName, getBeatsPerBar } from '../music/theory';

interface SongLibraryRailProps {
  songs: SongData[];
  activeSongId: string;
  onSelect: (id: string) => void;
  onNewImport: () => void;
  onRemove: (id: string) => void;
  hasAudio: (id: string) => boolean;
  hasEdit: (id: string) => boolean;
}

/**
 * Left library rail — the Songscription-style "your songs" column. Compact rows
 * with key / tempo / bar count so a set list is readable at a glance on stage.
 */
export const SongLibraryRail: React.FC<SongLibraryRailProps> = ({
  songs,
  activeSongId,
  onSelect,
  onNewImport,
  onRemove,
  hasAudio,
  hasEdit,
}) => (
  <aside className="library-rail" aria-label="Song library">
    <div className="rail-head">
      <span className="rail-title">
        <Music2 size={14} /> Library
      </span>
      <span className="rail-count">{songs.length}</span>
    </div>

    <div className="rail-list">
      {songs.map((s) => {
        const bars = Math.max(1, Math.ceil(s.totalBeats / getBeatsPerBar(s.timeSignature)));
        const active = s.id === activeSongId;
        return (
          <div key={s.id} className={`rail-item ${active ? 'active' : ''}`}>
            <button type="button" className="rail-item-main" onClick={() => onSelect(s.id)}>
              <span className="rail-item-title" title={s.title}>
                {s.title}
              </span>
              <span className="rail-item-meta">
                {formatKeyName(s.keyPc, s.keyMinor)} · {Math.round(s.bpm)} BPM · {bars} bars
              </span>
              <span className="rail-item-flags">
                {hasAudio(s.id) && (
                  <span className="rail-flag" title="Original audio attached">
                    <FileAudio size={11} />
                  </span>
                )}
                {hasEdit(s.id) && (
                  <span className="rail-flag edited" title="Has manual edits">
                    <ListMusic size={11} /> edited
                  </span>
                )}
              </span>
            </button>
            {songs.length > 1 && (
              <button
                type="button"
                className="rail-remove"
                title={`Remove ${s.title} from the library`}
                onClick={() => onRemove(s.id)}
              >
                <Trash2 size={12} />
              </button>
            )}
          </div>
        );
      })}
    </div>

    <button type="button" className="rail-add" onClick={onNewImport}>
      <Plus size={14} /> Transcribe / import
    </button>
  </aside>
);
