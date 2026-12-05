"""Chat LLM client (Ollama native HTTP API).

* One model for every configuration (see :mod:`src.config`).
* Token counts come from the model's own ``prompt_eval_count`` /
  ``eval_count`` fields; the tokenizer estimate is only a fallback.
* Every call is cached on disk (content-addressed) so that repeated runs are
  reproducible and cheap; the cache key covers model, messages and options.
* Every real (cache-miss) call is written to ``logs/calls.jsonl``.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request

from . import config, logger
from .tokenize import count_messages

# A disk cache keeps development runs cheap.  It is disabled for the canonical
# run (RECALLBOT_NO_CACHE=1) so that every call is really made and logged.
NO_CACHE = bool(os.environ.get("RECALLBOT_NO_CACHE"))

_CACHE_DIR = config.CACHE_DIR / "llm"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _cache_path(key: str):
    return _CACHE_DIR / (key + ".json")


def _key(model: str, messages, options: dict, fmt: str | None) -> str:
    blob = json.dumps(
        {"model": model, "messages": messages, "options": options, "fmt": fmt},
        sort_keys=True, ensure_ascii=False,
    )
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


def _post(path: str, payload: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(
        config.OLLAMA_HOST + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _estimate_input_tokens(messages) -> int:
    return count_messages(messages)


def chat(messages, *, model: str | None = None, temperature: float = 0.0,
         top_p: float | None = None, max_tokens: int | None = None,
         json_format: bool = False, call_type: str = "chat",
         config_name: str = "-", user: str = "-", session: str = "-",
         turn: int = 0, retrieved_tokens: int = 0, use_cache: bool = True,
         log: bool = True) -> str:
    """Call the chat model and return the assistant text.

    Parameters mirror the columns of ``logs/calls.jsonl``.
    """
    model = model or config.CHAT_MODEL
    use_cache = use_cache and not NO_CACHE
    options = {
        "temperature": temperature,
        "top_p": config.TOP_P if top_p is None else top_p,
        "num_predict": config.MAX_NEW_TOKENS if max_tokens is None else max_tokens,
    }
    fmt = "json" if json_format else None
    key = _key(model, messages, options, fmt)
    cache_file = _cache_path(key)

    if use_cache and cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return data["content"]

    start = time.time()
    payload = {"model": model, "messages": messages, "stream": False,
               "options": options}
    if json_format:
        payload["format"] = "json"
    # Turn off extended "thinking" when the model supports the flag so that
    # small models answer faster and deterministically.
    payload["think"] = False

    last_err = None
    resp = None
    for attempt in range(3):
        try:
            resp = _post("/api/chat", payload)
            break
        except (urllib.error.URLError, TimeoutError, OSError) as e:  # pragma: no cover
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    if resp is None:  # pragma: no cover
        raise RuntimeError(f"Ollama chat failed: {last_err}")

    content = resp.get("message", {}).get("content", "")
    in_tok = resp.get("prompt_eval_count") or _estimate_input_tokens(messages)
    out_tok = resp.get("eval_count") or 0

    if use_cache:
        cache_file.write_text(
            json.dumps({"content": content, "input_tokens": in_tok,
                        "output_tokens": out_tok}, ensure_ascii=False),
            encoding="utf-8",
        )
    if log:
        logger.log_call(config_name, user, session, turn, call_type, model,
                        in_tok, out_tok, retrieved_tokens, start)
    return content


def chat_json(messages, **kwargs) -> dict:
    """Call the model with ``format=json`` and parse the result robustly."""
    raw = chat(messages, json_format=True, **kwargs)
    return parse_json(raw)


def parse_json(raw: str) -> dict:
    """Parse a JSON object out of a model reply, tolerating prose fences."""
    if not raw:
        return {}
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        # Grab the outermost {...} block.
        s, e = raw.find("{"), raw.rfind("}")
        if s != -1 and e != -1 and e > s:
            try:
                obj = json.loads(raw[s:e + 1])
            except json.JSONDecodeError:
                obj = {}
        else:
            obj = {}
    # callers always expect a dict
    return obj if isinstance(obj, dict) else {}
