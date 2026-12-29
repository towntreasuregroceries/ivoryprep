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


def find_helper_cell(cells):
    for cell in cells:
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        if 'def transcribe_to_song_json(' in source:
            return source
    raise SystemExit('No helper cell found in the notebook.')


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
    header = ''
    if existing.startswith('"""') and HEADER_END in existing:
        header = existing[: existing.index(HEADER_END) + len(HEADER_END)]

    MODULE.write_text(header + body.rstrip() + '\n')
    print(f'Wrote {MODULE.relative_to(ROOT)} ({len(body)} chars of pipeline code)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
