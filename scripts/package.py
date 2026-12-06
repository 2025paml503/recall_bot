"""Build the submission zip ``<BITS_ID>_V11_MP1.zip``.

    python scripts/package.py 2023AB12345

The zip contains the project under a top-level folder named
``<BITS_ID>_V11_MP1/`` with the required layout, excluding the LLM cache and
Python byte-code.
"""
from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXCLUDE_DIRS = {".git", ".cache", "__pycache__", ".pytest_cache", ".vscode", "memory/_snapshot/", "_snapshot"}
EXCLUDE_FILES = {".DS_Store"}


def main():
    bits_id = sys.argv[1] if len(sys.argv) > 1 else "BITS_ID"
    top = f"{bits_id}_V11_MP1"
    stage = ROOT.parent / top
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    for p in ROOT.rglob("*"):
        if any(part in EXCLUDE_DIRS for part in p.parts):
            continue
        if p.name in EXCLUDE_FILES or p.name.startswith("_"):
            continue
        rel = p.relative_to(ROOT)
        dst = stage / rel
        if p.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)

    zip_path = ROOT.parent / f"{top}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in stage.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(stage.parent))
    print(f"wrote {zip_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
