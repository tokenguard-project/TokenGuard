"""DeepSeek provider for the pilot E run.

Uses the r3 (mprompt final, commit 9747194f) product code for prompts and parsing,
but posts to the same DeepSeek endpoint/model as the bench1123 ds-claude lane
(https://api.deepseek.com/anthropic, deepseek-flash).  The key is read at run
time from lanes._ds_key() and never printed or written.

Every POST is cached in a sqlite DB keyed by (model, thinking, max_tokens, messages),
so a rerun only fills missing answers.  Cache hits are identical answers, not
re-sends.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path

ANTHROPIC_BASE = os.environ.get("PILOT_ANTHROPIC_BASE", "https://api.deepseek.com/anthropic")
MODEL = os.environ.get("PILOT_MODEL", "deepseek-flash")
JUDGE_EXTRA = int(os.environ.get("PILOT_JUDGE_EXTRA", "0") or 0)
BYPASS_INVALID = os.environ.get("PILOT_BYPASS_INVALID_CACHE") == "1"
CACHE_SALT = os.environ.get("PILOT_CACHE_SALT", "")
CACHE_DB = os.environ.get("PILOT_CACHE_DB", "")
CALL_LOG = os.environ.get("PILOT_CALL_LOG", "")

_local = threading.local()
_write_lock = threading.Lock()


def _db():
    if not CACHE_DB:
        return None
    conn = getattr(_local, "conn", None)
    if conn is None:
        conn = sqlite3.connect(CACHE_DB, timeout=120)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS answers ("
            "key TEXT PRIMARY KEY, model TEXT, thinking TEXT, max_tokens INTEGER,"
            "content TEXT, error TEXT, http_status INTEGER, created REAL)"
        )
        conn.commit()
        _local.conn = conn
    return conn


def cache_get(key):
    conn = _db()
    if conn is None:
        return None
    for attempt in range(5):
        try:
            row = conn.execute(
                "SELECT content, error, http_status FROM answers WHERE key=?", (key,)
            ).fetchone()
            return row
        except sqlite3.OperationalError:
            time.sleep(1 + attempt)
    return None


def cache_put(key, thinking, max_tokens, content, error, http_status):
    conn = _db()
    if conn is None:
        return
    for attempt in range(8):
        try:
            with _write_lock:
                conn.execute(
                    "INSERT OR REPLACE INTO answers VALUES (?,?,?,?,?,?,?,?)",
                    (key, MODEL, thinking or "", int(max_tokens), content, error,
                     http_status, time.time()),
                )
                conn.commit()
            return
        except sqlite3.OperationalError:
            time.sleep(1 + attempt)


def _log(record):
    if not CALL_LOG:
        return
    record.setdefault("ts", time.strftime("%H:%M:%S"))
    record.setdefault("pid", os.getpid())
    # Per-process file: concurrent appends from several processes can interleave.
    path = f"{CALL_LOG}.{os.getpid()}"
    with _write_lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _anthropic_payload(messages, max_tokens, thinking):
    system = "\n\n".join(
        str(m.get("content") or "") for m in messages if m.get("role") == "system"
    )
    conv = [
        {"role": m.get("role"), "content": m.get("content")}
        for m in messages
        if m.get("role") in ("user", "assistant")
    ]
    payload = {"model": MODEL, "max_tokens": int(max_tokens), "messages": conv}
    if system:
        payload["system"] = system
    if thinking == "enabled":
        budget = min(8192, max(1024, int(max_tokens) - 1024))
        payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
        payload["max_tokens"] = max(int(max_tokens), budget + 1024)
    elif thinking == "disabled":
        payload["thinking"] = {"type": "disabled"}
    return payload


def install(provider_cls):
    """Return a subclass of the product provider that posts to DeepSeek's Anthropic endpoint."""

    class PilotProvider(provider_cls):
        def _post_once(self, messages, *, max_tokens=500, response_format=None,
                       timeout_seconds=None, thinking=None):
            import httpx

            timeout = (
                self._timeout_ms / 1000.0
                if timeout_seconds is None
                else timeout_seconds
            )
            if timeout <= 0:
                return _result(None, "timeout", True)
            eff_thinking = thinking or getattr(self, "_thinking", None)
            if JUDGE_EXTRA and int(max_tokens) >= 18000:
                max_tokens = int(max_tokens) + JUDGE_EXTRA
            key = hashlib.sha256(
                json.dumps(
                    {"model": MODEL, "thinking": eff_thinking or "",
                     "max_tokens": int(max_tokens), "messages": messages,
                     "salt": CACHE_SALT},
                    ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            cached = cache_get(key)
            if cached is not None and BYPASS_INVALID and cached[1] == "invalid_response":
                cached = None
            if cached is not None:
                content, error, status = cached
                if error is None and content:
                    _log({"key": key, "cache": True, "chars": len(content)})
                    return _result(content, None, False, status or 200)
                if error not in (None, "empty_response", "invalid_response"):
                    # A cached hard failure (rate limit etc.) is retried, not replayed.
                    pass
                elif error is not None:
                    _log({"key": key, "cache": True, "error": error})
                    return _result(content, error, error in ("rate_limited", "server_error", "connection_error"), status)
            payload = _anthropic_payload(messages, max_tokens, eff_thinking)
            if not os.environ.get("DEEPSEEK_API_KEY"):
                raise SystemExit("No cached response for this request. Set DEEPSEEK_API_KEY to run a new model call.")
            _dump = os.environ.get("PILOT_DUMP_MESSAGES")
            if _dump:
                with _write_lock, open(_dump, "a", encoding="utf-8") as df:
                    df.write(json.dumps({"key": key, "max_tokens": int(max_tokens),
                                         "thinking": eff_thinking, "salt": CACHE_SALT,
                                         "messages": messages}, ensure_ascii=False) + "\n")
            t0 = time.time()
            usage = {}
            try:
                client = getattr(_local, "client", None)
                if client is None:
                    client = httpx.Client()
                    _local.client = client
                resp = client.post(
                    ANTHROPIC_BASE + "/v1/messages",
                    headers={
                        "x-api-key": self._api_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                        "user-agent": "rq1-pilot-e/1.0",
                    },
                    json=payload,
                    timeout=timeout,
                )
                status = resp.status_code
                if status == 429:
                    result = _result(None, "rate_limited", True, status)
                elif status >= 500:
                    result = _result(None, "server_error", True, status)
                elif status >= 400:
                    result = _result(None, "http_error", False, status)
                else:
                    data = resp.json()
                    usage = data.get("usage") or {}
                    blocks = data.get("content") or []
                    text = "".join(
                        b.get("text") or "" for b in blocks if b.get("type") == "text"
                    )
                    if not text:
                        result = _result(None, "empty_response", True)
                    else:
                        result = _result(text, None, False, status)
            except httpx.TimeoutException:
                result = _result(None, "timeout", True)
            except httpx.RequestError:
                result = _result(None, "connection_error", True)
            except (KeyError, IndexError, TypeError, ValueError):
                result = _result(None, "invalid_response", False)
            except Exception:
                result = _result(None, "unexpected_error", False)
            _log({
                "key": key, "cache": False, "secs": round(time.time() - t0, 1),
                "chars": len(json.dumps(messages, ensure_ascii=False)),
                "max_tokens": int(max_tokens),
                "status": getattr(result, "http_status", None),
                "error": result.error_kind, "content_chars": len(result.content or ""),
                "usage": usage,
            })
            if result.error_kind in (None, "empty_response", "invalid_response"):
                cache_put(key, eff_thinking, max_tokens,
                          result.content, result.error_kind,
                          getattr(result, "http_status", None))
            return result

    return PilotProvider


def _result(content, error, retryable, status=None):
    from src.engine.mining.causal.analysis_provider import ProviderCallResult

    return ProviderCallResult(content, error, retryable, status)
