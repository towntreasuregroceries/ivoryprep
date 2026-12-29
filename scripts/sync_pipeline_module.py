#!/usr/bin/env python3
"""Regenerate backend/ivoryprep_pipeline.py from the notebook's helper cell.

The module is the source of truth: the Colab notebook loads it from GitHub and
backend/serve.py imports it, so both always run the same code. Use this script
only if you edited the helper cell inside the notebook and want that change to
become the shared version.

    python3 scripts/sync_pipeline_module.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / 'IvoryPrep_0Bob_Pipeline.ipynb'
MODULE = ROOT / 'backend' / 'ivoryprep_pipeline.py'

HEADER_END = '"""\n'
DEFAULTS_START = '# Defaults for the values'
DEFAULTS_END = '# Optional upgrades (all guarded'


MIN_BODY_CHARS = 20_000  # the real pipeline is ~56k; anything smaller is a mistake
LOADER_MARKERS = ('IVORYPREP_PIPELINE_URL', 'pipeline_src', 'exec(compile(')


def find_helper_cell(cells):
    """Locate the notebook cell that holds the pipeline itself.

    The section-5 *loader* cell also mentions transcribe_to_song_json (inside an
    `if 'def transcribe_to_song_json(' not in pipeline_src` guard), so exclude
    anything that looks like a loader and require a plausible size.
    """
    for cell in cells:
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        if 'def transcribe_to_song_json(' not in source:
            continue
        if any(marker in source for marker in LOADER_MARKERS):
            continue
        if len(source) < MIN_BODY_CHARS:
            continue
        return source
    raise SystemExit(
        'No pipeline cell found in the notebook. The helper cell is probably now a '
        'loader (section 5 downloads the module), which means backend/ivoryprep_pipeline.py '
        'is already the source of truth - edit it directly instead of running this script.'
    )


def _reuse_defaults(existing: str) -> str:
    """Keep the notebook-cell-2/8 defaults (slugify, STEM_BITRATE, ...) verbatim.

    They are not part of the helper cell, so a naive regeneration would drop them
    again and every local transcription would fail on transcribe_to_song_json's
    first line. Reusing the block from the current module keeps one source.
    """
    if DEFAULTS_START in existing and DEFAULTS_END in existing:
        return existing[existing.index(DEFAULTS_START):existing.index(DEFAULTS_END)]
    return ''


def main():
    notebook = json.loads(NOTEBOOK.read_text())
    body = find_helper_cell(notebook['cells'])

    if 'MODEL_ROOT = Path(os.getenv' not in body:
        body = body.replace(
            "TRANSKUN_V2_AUG_DIR = Path('/content/ivoryprep/models/transkun_v2_aug')",
            "MODEL_ROOT = Path(os.getenv('IVORYPREP_MODEL_DIR', '/content/ivoryprep/models'))\n"
            "WORK_ROOT = Path(os.getenv('IVORYPREP_WORK_DIR', '/content/ivoryprep/work'))\n\n"
            "TRANSKUN_V2_AUG_DIR = Path(os.getenv('IVORYPREP_TRANSKUN_DIR', str(MODEL_ROOT / 'transkun_v2_aug')))",
            1,
        )
        body = body.replace(
            "YOURMT3_DIR = Path('/content/ivoryprep/models/YourMT3')",
            "YOURMT3_DIR = Path(os.getenv('IVORYPREP_YOURMT3_DIR', str(MODEL_ROOT / 'YourMT3')))",
            1,
        )

    existing = MODULE.read_text() if MODULE.exists() else ''

    # `re` is needed by slugify(), which lives in the defaults block above
    body = body.replace(
        'import hashlib, json, math, os, shutil, subprocess, sys, urllib.request',
        'import hashlib, json, math, os, re, shutil, subprocess, sys, urllib.request',
        1,
    )

    defaults = _reuse_defaults(existing)
    if defaults and 'def slugify(' not in body and DEFAULTS_END in body:
        body = body.replace(DEFAULTS_END, defaults + DEFAULTS_END, 1)

    header = ''
    if existing.startswith('"""') and HEADER_END in existing:
        header = existing[: existing.index(HEADER_END) + len(HEADER_END)]

    if len(body) < MIN_BODY_CHARS:
        raise SystemExit(f'Refusing to write {len(body)} chars — that is not the pipeline.')

    MODULE.write_text(header + body.rstrip() + '\n')
    print(f'Wrote {MODULE.relative_to(ROOT)} ({len(body)} chars of pipeline code)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
