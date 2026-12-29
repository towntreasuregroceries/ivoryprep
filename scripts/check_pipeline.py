#!/usr/bin/env python3
"""Fail fast when backend/ivoryprep_pipeline.py references a name it never defines.

The pipeline was extracted from a notebook, where helpers were scattered across
several cells. That extraction silently dropped `slugify()`, and every local
transcription died on the *first line* of transcribe_to_song_json — after stem
separation and the neural model had already done minutes of work.

This check uses only the standard library: `symtable` tells us which names each
scope loads as globals, and we compare that against what the module defines.

    python3 scripts/check_pipeline.py [path]

Exit code 1 with the offending names listed, 0 when clean. Cheap enough to run in
CI on every push.
"""

import builtins
import sys
import symtable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TARGET = ROOT / 'backend' / 'ivoryprep_pipeline.py'


def defined_at_module_level(table: symtable.SymbolTable) -> set:
    names = set()
    for symbol in table.get_symbols():
        if symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace():
            names.add(symbol.get_name())
    return names


def is_module_dunder(name: str) -> bool:
    """__file__, __name__, __doc__ ... are provided by the import system, not the file."""
    return name.startswith('__') and name.endswith('__')


def scan(table: symtable.SymbolTable, defined: set, missing: dict) -> None:
    for symbol in table.get_symbols():
        name = symbol.get_name()
        if (
            symbol.is_global()
            and not symbol.is_assigned()
            and name not in defined
            and not hasattr(builtins, name)
            and not is_module_dunder(name)
        ):
            missing.setdefault(name, set()).add(table.get_name())
    for child in table.get_children():
        scan(child, defined, missing)


def check(path: Path) -> dict:
    source = path.read_text(encoding='utf-8')
    table = symtable.symtable(source, str(path), 'exec')
    missing: dict = {}
    scan(table, defined_at_module_level(table), missing)
    return missing


def main(argv: list) -> int:
    target = Path(argv[1]) if len(argv) > 1 else DEFAULT_TARGET
    if not target.exists():
        print(f'[x] {target} not found')
        return 2

    missing = check(target)
    if not missing:
        print(f'OK  {target.name}: every global it references is defined')
        return 0

    print(f'[x] {target.name} uses undefined names:')
    for name in sorted(missing):
        print(f'      {name:24s} referenced from: {", ".join(sorted(missing[name]))}')
    print('\nAdd the definition to the module (and to scripts/sync_pipeline_module.py')
    print('if it comes from the notebook), then re-run this check.')
    return 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
