"""Embedding client + vector maths.

Uses the Ollama ``/api/embed`` endpoint with a single embedding model for
indexing and for queries (``embeddinggemma``, 768-d, mean-pooled by the
server).  Results are cached on disk so re-indexing and repeated runs are
cheap; every cache-miss embedding call is logged with ``call_type="embed"``.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request

import numpy as np

from . import config, logger

NO_CACHE = bool(os.environ.get("RECALLBOT_NO_CACHE"))

_CACHE_DIR = config.CACHE_DIR / "embed"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _key(text: str, model: str) -> str:
    return hashlib.sha1(f"{model}\x00{text}".encode("utf-8")).hexdigest()


def _post(payload: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(
        config.OLLAMA_HOST + "/api/embed",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def embed_texts(texts, *, model: str | None = None, use_cache: bool = True,
                log: bool = True, call_type: str = "embed",
                config_name: str = "-", user: str = "-", session: str = "-",
                turn: int = 0) -> np.ndarray:
    """Embed a list of texts; returns a float32 array ``(n, dim)``."""
    model = model or config.EMBED_MODEL
    use_cache = use_cache and not NO_CACHE
    if isinstance(texts, str):
        texts = [texts]
    out: list[np.ndarray | None] = [None] * len(texts)
    todo: list[tuple[int, str]] = []
    for i, t in enumerate(texts):
        cf = _CACHE_DIR / (_key(t, model) + ".npy")
        if use_cache and cf.exists():
            out[i] = np.load(cf)
        else:
            todo.append((i, t))

    if todo:
        BATCH = 32
        for b in range(0, len(todo), BATCH):
            batch = todo[b:b + BATCH]
            start = time.time()
            payload = {"model": model, "input": [t for _, t in batch]}
            resp = _post(payload)
            vecs = resp.get("embeddings")
            if vecs is None:  # pragma: no cover - older API
                vecs = [resp["embedding"]]
            for (i, t), v in zip(batch, vecs):
                arr = np.asarray(v, dtype=np.float32)
                out[i] = arr
                if use_cache:
                    np.save(_CACHE_DIR / (_key(t, model) + ".npy"), arr)
            if log:
                in_tok = sum(len(t.split()) for _, t in batch)
                logger.log_call(config_name, user, session, turn, call_type,
                                model, in_tok, 0, 0, start)
    return np.vstack([np.asarray(v, dtype=np.float32) for v in out])


def embed_one(text: str, **kwargs) -> np.ndarray:
    return embed_texts([text], **kwargs)[0]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def cosine_matrix(query: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """Cosine similarity of ``query`` (d,) against every row of ``mat`` (n,d)."""
    if mat.size == 0:
        return np.zeros(0, dtype=np.float32)
    q = np.asarray(query, dtype=np.float32)
    qn = np.linalg.norm(q) or 1.0
    norms = np.linalg.norm(mat, axis=1)
    norms[norms == 0] = 1.0
    return (mat @ q) / (norms * qn)
