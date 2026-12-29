#!/usr/bin/env python3
"""Exit 0 when a runnable Transkun V2 console script exists, 1 otherwise.

Transkun's `ncls` dependency has Windows wheels only up to CPython 3.11, so it
cannot be installed into the main (3.12/3.13) venv. The launcher builds a small
dedicated environment instead and this script tells both the launcher and CI
whether that engine is present, without importing torch.

Mirrors `transkun_exe()` in backend/ivoryprep_pipeline.py — keep them in sync.
"""

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IS_WIN = os.name == 'nt'


def candidates():
    explicit = os.getenv('IVORYPREP_TRANSKUN_EXE', '').strip()
    if explicit:
        yield Path(explicit)
    names = [os.getenv('IVORYPREP_ENGINE_VENV', '').strip(), '.venv311', '.venv312']
    for name in names:
        if not name:
            continue
        scripts = ROOT / name / ('Scripts' if IS_WIN else 'bin')
        yield scripts / ('transkun.exe' if IS_WIN else 'transkun')
    found = shutil.which('transkun')
    if found:
        yield Path(found)


def main() -> int:
    for cand in candidates():
        try:
            if cand.exists():
                print(cand)
                return 0
        except OSError:
            continue
    return 1


if __name__ == '__main__':
    sys.exit(main())
