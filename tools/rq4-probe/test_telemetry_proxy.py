"""Unit tests for hardened tools/rq4-probe/telemetry_proxy.py (P0-20 / P0-21)."""

from __future__ import annotations

import http.server
import json
import socketserver
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

PROBE_DIR = Path(__file__).resolve().parent
if str(PROBE_DIR) not in sys.path:
    sys.path.insert(0, str(PROBE_DIR))

import telemetry_proxy  # noqa: E402


class _MockUpstreamServer:
    """Controllable local OpenAI-compatible mock upstream."""

    def __init__(self, *, delay_s: float = 0.0, resolved_model: str = "deepseek-v3.2") -> None:
        self.delay_s = delay_s
        self.resolved_model = resolved_model
        self.received_bodies: list[dict[str, Any]] = []
        self.request_started = threading.Event()
        self.allow_finish = threading.Event()
        self.allow_finish.set()

        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8"))
                parent.received_bodies.append(body)
                parent.request_started.set()
                parent.allow_finish.wait(timeout=10.0)
                if parent.delay_s > 0:
                    time.sleep(parent.delay_s)
                resp = {
                    "id": "chatcmpl-test-1",
                    "model": parent.resolved_model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 25,
                        "prompt_cache_hit_tokens": 40,
                        "prompt_cache_miss_tokens": 60,
                    },
                }
                payload = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        class _Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self._srv = _Server(("127.0.0.1", 0), Handler)
        self.port = int(self._srv.server_address[1])
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self) -> None:
        self.allow_finish.set()
        self._srv.shutdown()
        self._srv.server_close()
        self._thread.join(timeout=5.0)


def _post_chat(base_url: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> tuple[int, dict[str, Any]]:
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=req_headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


def test_pending_persisted_before_upstream_and_terminal_written_after(tmp_path: Path) -> None:
    upstream = _MockUpstreamServer(resolved_model="deepseek-chat-2026")
    upstream.allow_finish.clear()
    log_path = tmp_path / "physical_requests.jsonl"
    proxy = telemetry_proxy.start_telemetry_proxy(
        upstream_base_url=upstream.base_url,
        log_path=log_path,
        usage_role="main_agent",
    )
    result_box: list[tuple[int, dict[str, Any]]] = []
    try:
        t = threading.Thread(
            target=lambda: result_box.append(
                _post_chat(proxy.base_url, {"model": "deepseek-chat", "messages": [{"role": "user", "content": "hi"}]})
            )
        )
        t.start()
        assert upstream.request_started.wait(timeout=5.0)
        # Before upstream responds, pending revision=0 row MUST already be on disk.
        rows_mid = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows_mid) == 1
        assert rows_mid[0]["status"] == "pending"
        assert rows_mid[0]["revision"] == 0
        assert rows_mid[0]["lifecycle"] == "pending"
        assert rows_mid[0]["configured_model_id"] == "deepseek-chat"
        assert rows_mid[0]["attempt_id"] == rows_mid[0]["request_id"]

        upstream.allow_finish.set()
        t.join(timeout=5.0)
        assert result_box and result_box[0][0] == 200

        rows_end = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows_end) == 2
        assert rows_end[1]["request_id"] == rows_end[0]["request_id"]
        assert rows_end[1]["attempt_id"] == rows_end[0]["attempt_id"]
        assert rows_end[1]["status"] == "completed"
        assert rows_end[1]["revision"] == 1
        assert rows_end[1]["lifecycle"] == "terminal"
        assert rows_end[1]["configured_model_id"] == "deepseek-chat"
        assert rows_end[1]["resolved_model_id"] == "deepseek-chat-2026"
        assert rows_end[1]["billing_available"] is True
        assert rows_end[1]["cache_read_tokens"] == 40
        assert rows_end[1]["cache_miss_tokens"] == 60
        assert rows_end[1]["completion_tokens"] == 25
    finally:
        proxy.close()
        upstream.close()


def test_usage_role_cannot_be_overridden_by_client_header(tmp_path: Path) -> None:
    upstream = _MockUpstreamServer()
    log_path = tmp_path / "physical_requests.jsonl"
    proxy = telemetry_proxy.start_telemetry_proxy(
        upstream_base_url=upstream.base_url,
        log_path=log_path,
        usage_role="baseline_coact",
    )
    try:
        status, _ = _post_chat(
            proxy.base_url,
            {"model": "openai/Qwen3.5-4B-sft-merged-dsv4pro", "messages": []},
            headers={"X-RQ4-Usage-Role": "main_agent"},
        )
        assert status == 200
        rows = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 2
        assert all(r["usage_role"] == "baseline_coact" for r in rows)
    finally:
        proxy.close()
        upstream.close()


def test_coact_model_mapping_preserves_configured_qwen_name_and_bills_canonical(tmp_path: Path) -> None:
    upstream = _MockUpstreamServer(resolved_model="Qwen3.5-4B-sft-merged-dsv4pro")
    log_path = tmp_path / "physical_requests.jsonl"
    proxy = telemetry_proxy.start_telemetry_proxy(
        upstream_base_url=upstream.base_url,
        log_path=log_path,
        usage_role="baseline_coact",
        canonical_model_id="Kndy666/CoACT",
    )
    try:
        status, _ = _post_chat(
            proxy.base_url,
            {"model": "openai/Qwen3.5-4B-sft-merged-dsv4pro", "messages": []},
        )
        assert status == 200
        # Upstream still receives the exact configured model containing qwen3.5 (thinking disabled).
        assert upstream.received_bodies[0]["model"] == "openai/Qwen3.5-4B-sft-merged-dsv4pro"
        rows = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        term = rows[-1]
        assert term["configured_model_id"] == "openai/Qwen3.5-4B-sft-merged-dsv4pro"
        assert term["resolved_model_id"] == "Qwen3.5-4B-sft-merged-dsv4pro"
        assert term["model"] == "Kndy666/CoACT"
        assert term["model_id"] == "Kndy666/CoACT"

        pricing = telemetry_proxy.load_pricing_table()
        cost = telemetry_proxy.compute_request_cost_usd(term, pricing)
        assert cost is not None and cost > 0.0
    finally:
        proxy.close()
        upstream.close()


def test_proxy_close_drains_inflight_request_before_returning(tmp_path: Path) -> None:
    upstream = _MockUpstreamServer(delay_s=0.35)
    log_path = tmp_path / "physical_requests.jsonl"
    proxy = telemetry_proxy.start_telemetry_proxy(
        upstream_base_url=upstream.base_url,
        log_path=log_path,
        usage_role="main_agent",
    )
    try:
        req_done = threading.Event()

        def _worker() -> None:
            _post_chat(proxy.base_url, {"model": "deepseek-chat", "messages": []})
            req_done.set()

        t = threading.Thread(target=_worker)
        t.start()
        assert upstream.request_started.wait(timeout=5.0)
        # Calling close while request is in flight must drain it so terminal row is written.
        proxy.close(drain_timeout=5.0)
        t.join(timeout=5.0)
        assert req_done.is_set()
        rows = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 2
        assert rows[0]["status"] == "pending"
        assert rows[1]["status"] == "completed"
    finally:
        upstream.close()
