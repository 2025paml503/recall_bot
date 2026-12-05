"""Shared helpers for the run scripts (adds the project root to ``sys.path``)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def kb_index_dir(chunk_size: int) -> Path:
    d = config.INDEX_DIR / f"kb_{chunk_size}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------- #
# Memory / database lifecycle helpers (used by the run scripts).
# --------------------------------------------------------------------------- #
import shutil  # noqa: E402

_SNAP = config.MEMORY_DIR / "_snapshot"


def reset_memory():
    for f in config.MEMORY_DIR.glob("*.jsonl"):
        f.unlink()
    if _SNAP.exists():
        shutil.rmtree(_SNAP)


def reset_db():
    for f in [config.DB_PATH, config.DB_PATH.with_suffix(".db-journal")]:
        if f.exists():
            f.unlink()
    from src import db  
    db.init_db()


def snapshot_memory():
    if _SNAP.exists():
        shutil.rmtree(_SNAP)
    _SNAP.mkdir(parents=True, exist_ok=True)
    for f in config.MEMORY_DIR.glob("*.jsonl"):
        shutil.copy2(f, _SNAP / f.name)


def restore_memory():
    for f in config.MEMORY_DIR.glob("*.jsonl"):
        f.unlink()
    if _SNAP.exists():
        for f in _SNAP.glob("*.jsonl"):
            shutil.copy2(f, config.MEMORY_DIR / f.name)
