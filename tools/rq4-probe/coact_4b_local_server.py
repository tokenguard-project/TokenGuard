"""Local 4-bit NF4 OpenAI-compatible inference server for Kndy666/CoACT (4B).

Designed for RTX 4060 Laptop 8GB VRAM:
- Loads ``Kndy666/CoACT`` via 4-bit NF4 quantization (``bitsandbytes``) keeping peak VRAM < 4.5 GiB.
- Forces ``HF_HOME=E:\\rq4-experiments\\caches\\huggingface`` (zero C/D drive weight writes).
- Honors ``chat_template_kwargs.enable_thinking=False`` (and auto-disables thinking for ``qwen3.5``).
- Reports exact OpenAI ``usage`` counts for downstream billing via ``telemetry_proxy.py``.
- Includes a deterministic 3-sample stress & quality gate (compression ratio < 0.75,
  single-call latency < 30s, peak VRAM < 4.5 GiB, zero gibberish/repetition loops).
"""

from __future__ import annotations

import argparse
import http.server
import importlib
import json
import os
import re
import socketserver
import sys
import threading
import time
import types
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

DEFAULT_COACT_MODEL: Final[str] = "Kndy666/CoACT"
DEFAULT_HF_HOME: Final[Path] = Path(r"E:\rq4-experiments\caches\huggingface")
DEFAULT_MAX_NEW_TOKENS_CAP: Final[int] = 2048
DEFAULT_COACT_SRC_ROOT: Final[Path] = Path(r"E:\rq4-experiments\external-baselines\miniswe-coact\CoACT")
COACT_DEV_TEMPERATURE: Final[float] = 0.0
COACT_DEV_MAX_NEW_TOKENS: Final[int] = 1024
COACT_UPSTREAM_EVAL_CONFIG_SOURCE: Final[str] = "config/config.yaml:evaluation.coact"
COACT_UPSTREAM_EVAL_TEMPERATURE: Final[float] = 0.6
COACT_UPSTREAM_EVAL_MAX_TOKENS: Final[int] = 81920


def _generation_config_record() -> dict[str, Any]:
    """Record agreed development overrides and their divergence from upstream config."""
    return {
        "temperature": COACT_DEV_TEMPERATURE,
        "max_new_tokens": COACT_DEV_MAX_NEW_TOKENS,
        "upstream_eval_config_source": COACT_UPSTREAM_EVAL_CONFIG_SOURCE,
        "upstream_eval": {
            "temperature": COACT_UPSTREAM_EVAL_TEMPERATURE,
            "max_tokens": COACT_UPSTREAM_EVAL_MAX_TOKENS,
        },
        "divergence": (
            f"development override: temperature={COACT_DEV_TEMPERATURE} vs upstream "
            f"{COACT_UPSTREAM_EVAL_TEMPERATURE}; max_new_tokens={COACT_DEV_MAX_NEW_TOKENS} vs upstream "
            f"{COACT_UPSTREAM_EVAL_MAX_TOKENS}"
        ),
        "manual_audit_required": True,
    }
_COACT_PACKAGE_DIRS: Final[tuple[tuple[str, str], ...]] = (
    ("src", "src"),
    ("src.config", "src/config"),
    ("src.compression", "src/compression"),
    ("src.agent", "src/agent"),
    ("src.reward", "src/reward"),
    ("src.utils", "src/utils"),
)


def _isolated_import_upstream(coact_root: Path | str, module_names: Sequence[str]) -> dict[str, Any]:
    """Import upstream ``src.*`` modules without clobbering a project package named ``src``."""
    root = Path(coact_root).resolve()
    stashed = {
        name: module
        for name, module in list(sys.modules.items())
        if name == "src" or name.startswith("src.")
    }
    for name in list(stashed):
        sys.modules.pop(name, None)
    added = False
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
        added = True
    try:
        for package, relative in _COACT_PACKAGE_DIRS:
            package_dir = root / relative
            if package_dir.is_dir() and package not in sys.modules:
                shell = types.ModuleType(package)
                shell.__path__ = [str(package_dir)]
                shell.__package__ = package
                sys.modules[package] = shell
        imported = {name: importlib.import_module(name) for name in module_names}
    finally:
        for name in [key for key in list(sys.modules) if key == "src" or key.startswith("src.")]:
            sys.modules.pop(name, None)
        sys.modules.update(stashed)
        if added and str(root) in sys.path:
            sys.path.remove(str(root))
    return imported


def _load_coact_protocol(coact_root: Path | str = DEFAULT_COACT_SRC_ROOT) -> dict[str, Any]:
    """Load the upstream CoACT prompt/line-numbering/response-protocol helpers."""
    modules = _isolated_import_upstream(
        coact_root,
        [
            "src.config.prompts",
            "src.compression.prompt_context",
            "src.compression.output_parser",
        ],
    )
    prompts = modules["src.config.prompts"]
    prompt_context = modules["src.compression.prompt_context"]
    output_parser = modules["src.compression.output_parser"]
    return {
        "COMPRESSION_PROMPT": prompts.COMPRESSION_PROMPT,
        "render_compression_prompt": prompts.render_compression_prompt,
        "number_prompt_lines": prompt_context.number_prompt_lines,
        "interpret_compression_response": output_parser.interpret_compression_response,
    }

QUALITY_GATE_SAMPLES: Final[tuple[dict[str, str], ...]] = (
    {
        "name": "pytest_verbose_failure",
        "goal": "Fix the failing unit test in src/calculator.py without weakening assertions.",
        "focus_question": "Which exact test failed, what is the traceback, and which file/line caused it?",
        "tool_call": "pytest -vv",
        "tool_output": (
            "============================= test session starts ==============================\n"
            "platform win32 -- Python 3.13.5, pytest-9.0.3, pluggy-1.6.0\n"
            "cachedir: .pytest_cache\n"
            "rootdir: E:\\workspace\\demo_repo\n"
            "collected 24 items\n\n"
            + "".join(
                f"tests/test_suite_{i:02d}.py::test_case_{j:02d} PASSED [{(i * 4 + j) * 4:3d}%]\n"
                for i in range(1, 6)
                for j in range(1, 5)
            )
            + "tests/test_calculator.py::test_divide_by_zero FAILED [ 95%]\n"
            "tests/test_calculator.py::test_multiply PASSED [100%]\n\n"
            "=================================== FAILURES ===================================\n"
            "_____________________________ test_divide_by_zero ______________________________\n\n"
            "    def test_divide_by_zero():\n"
            ">       with pytest.raises(ZeroDivisionError):\n"
            "            divide(10, 0)\n"
            "E       Failed: DID NOT RAISE <class 'ZeroDivisionError'>\n\n"
            "tests/test_calculator.py:42: Failed\n"
            "=========================== short test summary info ============================\n"
            "FAILED tests/test_calculator.py::test_divide_by_zero - Failed: DID NOT RAISE\n"
            "========================= 1 failed, 23 passed in 1.42s =========================\n"
        ),
    },
    {
        "name": "grep_large_repo_listing",
        "goal": "Locate where HTTP timeout is configured for the API client.",
        "focus_question": "Which file and line defines DEFAULT_HTTP_TIMEOUT?",
        "tool_call": "git grep -n timeout src/",
        "tool_output": (
            "".join(
                f"src/utils/module_{i:02d}.py:{i * 10 + 3}: # helper comment mentioning timeout handling for worker {i}\n"
                f"src/utils/module_{i:02d}.py:{i * 10 + 7}: logger.debug('timeout metric bucket=%s', {i})\n"
                for i in range(1, 25)
            )
            + "src/client/http_transport.py:18: DEFAULT_HTTP_TIMEOUT = 30.0\n"
            + "src/client/http_transport.py:54:     timeout: float = DEFAULT_HTTP_TIMEOUT,\n"
            + "".join(
                f"src/tests_legacy/old_{i:02d}.py:{i + 5}: assert timeout_s > 0\n"
                for i in range(1, 15)
            )
        ),
    },
    {
        "name": "crap_coverage_report",
        "goal": "Reduce CRAP score below 6 for src/pricing.py functions.",
        "focus_question": "Which functions in src/pricing.py exceed CRAP score 6 and what is their complexity/coverage?",
        "tool_call": "python .github/scripts/crap_check.py --max-score 6 src/pricing.py",
        "tool_output": (
            "Loading coverage report build/slow-lane/coverage.json...\n"
            + "".join(
                f"[OK]   src/helpers_{i:02d}.py::fn_{i:02d}  CC=2  cov=100.0%  CRAP=2.00 <= 6.0\n"
                for i in range(1, 30)
            )
            + "[FAIL] src/pricing.py::compute_tiered_discount  CC=7  cov=42.8%  CRAP=15.32 > 6.0\n"
            + "[FAIL] src/pricing.py::validate_coupon_rules    CC=5  cov=50.0%  CRAP=8.12 > 6.0\n"
            + "[OK]   src/pricing.py::format_currency          CC=1  cov=100.0%  CRAP=1.00 <= 6.0\n"
            + "Summary: 2 functions exceeded --max-score 6.0.\n"
        ),
    },
)


class CoactBackend(Protocol):
    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        enable_thinking: bool = False,
    ) -> dict[str, Any]: ...

    def peak_vram_gib(self) -> float: ...


def detect_repetition_or_gibberish(text: str) -> tuple[bool, str | None]:
    """Detect degenerate repetition loops, empty output, or Unicode replacement gibberish."""
    cleaned = (text or "").strip()
    if not cleaned:
        return True, "empty_output"
    bad_chars = cleaned.count("\ufffd")
    if bad_chars >= 3 or (len(cleaned) > 0 and bad_chars / len(cleaned) > 0.02):
        return True, f"replacement_char_gibberish:{bad_chars}"

    # Check consecutive repeated n-grams (e.g., 10..40 char loop repeated >= 8 times).
    if re.search(r"(.{6,60}?)\1{7,}", cleaned, re.DOTALL):
        return True, "consecutive_substring_repetition_loop"

    # Check line-level repetition collapse.
    lines = [ln.strip() for ln in cleaned.splitlines() if len(ln.strip()) >= 8]
    if len(lines) >= 10:
        most_common_line, count = Counter(lines).most_common(1)[0]
        if count >= 8 and count / len(lines) >= 0.5:
            return True, f"repeated_line_collapse:{count}/{len(lines)}:{most_common_line[:40]}"

    return False, None


def evaluate_quality_gate(
    samples: Sequence[Mapping[str, Any]],
    *,
    peak_vram_gib: float,
    max_compression_ratio: float = 0.75,
    max_latency_s: float = 30.0,
    max_peak_vram_gib: float = 4.5,
) -> dict[str, Any]:
    """Evaluate 3-sample stress test results against Stage 2 CoACT 4B gate thresholds."""
    reasons: list[str] = []
    if len(samples) < 3:
        reasons.append(f"insufficient_samples:{len(samples)}<3")
    if peak_vram_gib >= max_peak_vram_gib:
        reasons.append(f"peak_vram_exceeded:{peak_vram_gib:.3f}>={max_peak_vram_gib}")

    for item in samples:
        name = str(item.get("name") or "unknown")
        ratio = float(item.get("compression_ratio", 1.0))
        latency = float(item.get("latency_s", 999.0))
        has_deg = bool(item.get("degenerate", False))
        if not bool(item.get("protocol_valid", True)):
            reasons.append(f"{name}:protocol_invalid:{item.get('parse_status')}")
        if ratio >= max_compression_ratio:
            reasons.append(f"{name}:compression_ratio={ratio:.3f}>={max_compression_ratio}")
        if latency >= max_latency_s:
            reasons.append(f"{name}:latency_s={latency:.2f}>={max_latency_s}")
        if has_deg:
            reasons.append(f"{name}:degenerate={item.get('degenerate_reason')}")

    return {
        "passed": len(reasons) == 0,
        "peak_vram_gib": round(float(peak_vram_gib), 4),
        "thresholds": {
            "max_compression_ratio": max_compression_ratio,
            "max_latency_s": max_latency_s,
            "max_peak_vram_gib": max_peak_vram_gib,
        },
        "failure_reasons": reasons,
        "samples": [dict(s) for s in samples],
    }


def run_3_sample_quality_gate(
    *,
    backend: CoactBackend,
    output_path: Path | None = None,
    max_compression_ratio: float = 0.75,
    max_latency_s: float = 30.0,
    max_peak_vram_gib: float = 4.5,
    coact_src_root: Path | str = DEFAULT_COACT_SRC_ROOT,
) -> dict[str, Any]:
    """Run the 3-sample real CoACT JSON compression-protocol gate and persist report."""
    protocol = _load_coact_protocol(coact_src_root)
    sample_results: list[dict[str, Any]] = []
    for sample in QUALITY_GATE_SAMPLES:
        raw_out = sample["tool_output"]
        numbered_output = protocol["number_prompt_lines"](raw_out)
        prompt = protocol["render_compression_prompt"](
            goal=sample["goal"],
            context_focus_question=sample["focus_question"],
            tool_output=numbered_output,
            tool_call=(sample["tool_call"],),
        )
        t0 = time.perf_counter()
        gen = backend.generate(
            [{"role": "user", "content": prompt}],
            max_new_tokens=COACT_DEV_MAX_NEW_TOKENS,
            temperature=COACT_DEV_TEMPERATURE,
            enable_thinking=False,
        )
        latency_s = time.perf_counter() - t0
        raw_reply = str(gen.get("text") or "")
        resolution = protocol["interpret_compression_response"](
            raw_reply,
            original_output=raw_out,
            numbered_output=numbered_output,
        )
        protocol_valid = bool(resolution.valid_response)
        effective_output = resolution.effective_output if protocol_valid else raw_out
        if not protocol_valid:
            parse_status = "invalid_response_fallback"
        elif resolution.keep_original:
            parse_status = "unchanged"
        elif resolution.used_line_references:
            parse_status = "code"
        else:
            parse_status = "plain"
        ratio = len(effective_output) / max(1, len(raw_out))
        is_deg, deg_reason = detect_repetition_or_gibberish(raw_reply)
        sample_results.append(
            {
                "name": sample["name"],
                "raw_chars": len(raw_out),
                "compressed_chars": len(effective_output),
                "compression_ratio": round(ratio, 4),
                "latency_s": round(latency_s, 3),
                "prompt_tokens": int(gen.get("prompt_tokens") or 0),
                "completion_tokens": int(gen.get("completion_tokens") or 0),
                "protocol_valid": protocol_valid,
                "used_line_references": bool(resolution.used_line_references),
                "parse_status": parse_status,
                "degenerate": is_deg,
                "degenerate_reason": deg_reason,
                "preview": effective_output[:300],
            }
        )

    report = evaluate_quality_gate(
        sample_results,
        peak_vram_gib=backend.peak_vram_gib(),
        max_compression_ratio=max_compression_ratio,
        max_latency_s=max_latency_s,
        max_peak_vram_gib=max_peak_vram_gib,
    )
    report["generation_config"] = _generation_config_record()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return report


class Transformers4BitBackend:
    """Real CUDA 4-bit NF4 inference backend for Kndy666/CoACT on 8GB RTX 4060 Laptop."""

    def __init__(
        self,
        model_id: str = DEFAULT_COACT_MODEL,
        *,
        hf_home: Path = DEFAULT_HF_HOME,
        hf_endpoint: str | None = None,
        max_new_tokens_cap: int = DEFAULT_MAX_NEW_TOKENS_CAP,
    ) -> None:
        os.environ["HF_HOME"] = str(hf_home)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_home / "hub")
        if hf_endpoint:
            os.environ["HF_ENDPOINT"] = hf_endpoint
        self.model_id = model_id
        self.max_new_tokens_cap = max_new_tokens_cap
        self._lock = threading.Lock()

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for 4-bit NF4 CoACT inference")

        self._torch = torch
        torch.cuda.reset_peak_memory_stats()

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=True,
        )
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=bnb_cfg,
                device_map={"": 0},
                trust_remote_code=True,
                use_kernels=False,
            )
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=bnb_cfg,
                device_map={"": 0},
                trust_remote_code=True,
            )
        self.model.eval()

    def peak_vram_gib(self) -> float:
        return float(self._torch.cuda.max_memory_allocated()) / (1024.0**3)

    def _format_prompt(self, messages: list[dict[str, Any]], *, enable_thinking: bool) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return str(
                    self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                    )
                )
            except TypeError:
                return str(
                    self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
        return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        enable_thinking: bool = False,
    ) -> dict[str, Any]:
        capped = max(1, min(int(max_new_tokens), self.max_new_tokens_cap))
        prompt_text = self._format_prompt(messages, enable_thinking=enable_thinking)
        with self._lock:
            inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
            prompt_tokens = int(inputs["input_ids"].shape[1])
            do_sample = temperature is not None and float(temperature) > 1e-4
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": capped,
                "do_sample": do_sample,
                "pad_token_id": self.tokenizer.eos_token_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = float(temperature)
            with self._torch.inference_mode():
                out_ids = self.model.generate(**inputs, **gen_kwargs)
            new_ids = out_ids[0][prompt_tokens:]
            completion_tokens = int(new_ids.shape[0])
            text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
            peak_gib = self.peak_vram_gib()
            del inputs, out_ids, new_ids
            self._torch.cuda.empty_cache()
        return {
            "text": text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "peak_vram_gib": round(peak_gib, 4),
        }


@dataclass
class CoactServerHandle:
    server: socketserver.TCPServer
    thread: threading.Thread
    port: int
    model_name: str

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5.0)


class _ReusableServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def start_coact_server(
    *,
    backend: CoactBackend,
    model_name: str = DEFAULT_COACT_MODEL,
    host: str = "127.0.0.1",
    port: int = 18084,
    max_new_tokens_cap: int = DEFAULT_MAX_NEW_TOKENS_CAP,
) -> CoactServerHandle:
    """Start local OpenAI-compatible HTTP server backed by ``backend``."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
            raw = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/health", "/v1/health"):
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": model_name,
                        "peak_vram_gib": round(backend.peak_vram_gib(), 4),
                    },
                )
                return
            if self.path in ("/v1/models", "/models"):
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": model_name, "object": "model"}],
                    },
                )
                return
            self._send_json(404, {"error": {"message": f"unknown path: {self.path}"}})

        def do_POST(self) -> None:  # noqa: N802
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": {"message": f"unknown path: {self.path}"}})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": {"message": f"invalid json: {exc}"}})
                return

            req_model = str(body.get("model") or model_name)
            messages = body.get("messages") or []
            raw_max = int(body.get("max_tokens") or 1024)
            capped_max = max(1, min(raw_max, max_new_tokens_cap))
            temperature = float(body.get("temperature") or 0.0)
            ct_kwargs = body.get("chat_template_kwargs")
            if isinstance(ct_kwargs, Mapping) and "enable_thinking" in ct_kwargs:
                enable_thinking = bool(ct_kwargs["enable_thinking"])
            elif "qwen3.5" in req_model.lower() or "coact" in req_model.lower():
                enable_thinking = False
            else:
                enable_thinking = False

            try:
                gen = backend.generate(
                    messages,
                    max_new_tokens=capped_max,
                    temperature=temperature,
                    enable_thinking=enable_thinking,
                )
            except Exception as exc:
                self._send_json(500, {"error": {"message": str(exc)}})
                return

            p_tok = int(gen.get("prompt_tokens") or 0)
            c_tok = int(gen.get("completion_tokens") or 0)
            resp = {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": req_model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": str(gen.get("text") or "")},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "total_tokens": p_tok + c_tok,
                    "prompt_cache_hit_tokens": 0,
                    "prompt_cache_miss_tokens": p_tok,
                },
            }
            self._send_json(200, resp)

    srv = _ReusableServer((host, port), Handler)
    actual_port = int(srv.server_address[1])
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return CoactServerHandle(server=srv, thread=thread, port=actual_port, model_name=model_name)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local 4-bit NF4 CoACT 4B server & quality gate")
    parser.add_argument("--model", default=DEFAULT_COACT_MODEL)
    parser.add_argument("--hf-home", default=str(DEFAULT_HF_HOME))
    parser.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT", ""))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18084)
    parser.add_argument("--max-new-tokens-cap", type=int, default=DEFAULT_MAX_NEW_TOKENS_CAP)
    parser.add_argument("--run-quality-gate", action="store_true")
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument(
        "--gate-out",
        default=r"E:\rq4-experiments\probe\external_baselines\coact_4b_quality_gate.json",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    backend = Transformers4BitBackend(
        model_id=args.model,
        hf_home=Path(args.hf_home),
        hf_endpoint=args.hf_endpoint or None,
        max_new_tokens_cap=args.max_new_tokens_cap,
    )
    if args.run_quality_gate or args.gate_only:
        report = run_3_sample_quality_gate(
            backend=backend,
            output_path=Path(args.gate_out),
        )
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        if not report["passed"]:
            return 2
        if args.gate_only:
            return 0

    handle = start_coact_server(
        backend=backend,
        model_name=args.model,
        host=args.host,
        port=args.port,
        max_new_tokens_cap=args.max_new_tokens_cap,
    )
    print(
        json.dumps(
            {
                "status": "serving",
                "base_url": handle.base_url,
                "model": args.model,
                "peak_vram_gib": round(backend.peak_vram_gib(), 4),
            }
        ),
        flush=True,
    )
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        handle.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
