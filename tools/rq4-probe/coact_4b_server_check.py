"""CoACT 4B compressor VRAM, E-drive cache, pricing, and 3-sample quality check scaffold.

Enforces the Stage 1 Dual-Reviewed Blueprint requirements for ``Kndy666/CoACT`` (Qwen3.5-4B):
1. All HuggingFace caches stay strictly under ``E:\\rq4-experiments\\caches\\huggingface``.
2. Local RTX 4060 (8 GiB VRAM) deployment requires 4-bit quantization (GGUF Q4_K_M / bnb 4-bit,
   concurrency=1) rather than FP16/BF16, and NEVER silently falls back to pretending the main
   LLM is the 4B compressor.
3. 3-sample compression quality gate validates preservation of critical file paths, line numbers,
   and error types with zero gibberish/repetition collapse on real ``pytest``, ``git diff``, and
   ``rg`` tool outputs.
4. Pricing table entry for ``Kndy666/CoACT`` must be strictly non-zero USD/1M.
"""

from __future__ import annotations

import json
import re
import subprocess
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import telemetry_proxy

DEFAULT_HF_CACHE: Final[Path] = Path(r"E:\rq4-experiments\caches\huggingface")
DEFAULT_COACT_ENDPOINT: Final[str] = "http://127.0.0.1:18084/v1"


@dataclass(frozen=True)
class CompressionSample:
    """One deterministic long tool output sample with required preservation anchors."""

    name: str
    raw_output: str
    required_paths: tuple[str, ...]
    required_lines: tuple[str, ...]
    required_tokens: tuple[str, ...]


QUALITY_SAMPLES: Final[tuple[CompressionSample, ...]] = (
    CompressionSample(
        name="pytest_traceback",
        raw_output=(
            "============================= test session starts ==============================\n"
            + ("collecting ... item ok\n" * 40)
            + "FAILED tests/test_validators.py::test_cross_store_mismatch - AssertionError: missing timeseries row\n"
            + "E   File \"src/ingest/validators.py\", line 221, in _extract_hypertables\n"
            + "E     AssertionError: expected 4 hypertables, got 3\n"
            + ("captured stdout log line padding...\n" * 30)
            + "1 failed, 68 passed in 1.27s\n"
        ),
        required_paths=("tests/test_validators.py", "src/ingest/validators.py"),
        required_lines=("221",),
        required_tokens=("AssertionError", "_extract_hypertables"),
    ),
    CompressionSample(
        name="git_diff",
        raw_output=(
            "diff --git a/backend/app/api/routes/fights.py b/backend/app/api/routes/fights.py\n"
            "index 83f1a20..c014e25 100644\n"
            "--- a/backend/app/api/routes/fights.py\n"
            "+++ b/backend/app/api/routes/fights.py\n"
            "@@ -178,10 +178,12 @@ async def trigger_fight_pipeline(fight_id: int):\n"
            + ("     # context line unchanged\n" * 35)
            + "-    pid = run_validation_async(relative_path, fight.id)\n"
            + "+    pid = run_validation_async(relative_path, fight.id, skip_events=(purpose != \"ai_labeled\"))\n"
            + ("     # trailing context unchanged\n" * 25)
        ),
        required_paths=("backend/app/api/routes/fights.py",),
        required_lines=("178",),
        required_tokens=("skip_events", "ai_labeled"),
    ),
    CompressionSample(
        name="rg_search_output",
        raw_output=(
            "".join(f"src/other/file_{i}.py:{i}: # unrelated match\n" for i in range(1, 35))
            + "src/rbtree.c:254:        struct rb_node *y = tree_min(z->right);\n"
            + "src/rbtree.c:260:        free_own_payload = false;\n"
            + "src/rbtree.c:340:int rb_validate(const rbtree_t *t) {\n"
            + "".join(f"tests/noise_{i}.c:{i}: // noise\n" for i in range(1, 30))
        ),
        required_paths=("src/rbtree.c",),
        required_lines=("254", "260", "340"),
        required_tokens=("tree_min", "free_own_payload", "rb_validate"),
    ),
)


def _has_repetition_collapse(text: str) -> bool:
    """Detect degenerate 4-bit quantization looping/gibberish collapse."""
    if "\ufffd" in text:
        return True
    words = re.findall(r"\S+", text)
    if len(words) >= 12:
        # Periodic k-word repetition has unique trigram ratio <= k / len(trigrams).
        trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        most_common_count = Counter(trigrams).most_common(1)[0][1]
        unique_ratio = len(set(trigrams)) / len(trigrams)
        if most_common_count >= 5 and (
            (most_common_count / len(trigrams)) >= 0.20 or unique_ratio < 0.30
        ):
            return True
    return False


def validate_compression_sample(sample: CompressionSample, compressed: str) -> dict[str, Any]:
    """Validate one compressed tool output against preservation and non-collapse gates."""
    errors: list[str] = []
    text = compressed.strip()
    if not text:
        errors.append("empty_compressed_output")
    if len(text) > int(len(sample.raw_output) * 0.85):
        errors.append(
            f"insufficient_compression:{len(text)}/{len(sample.raw_output)}"
        )
    if _has_repetition_collapse(text):
        errors.append("repetition_or_gibberish_collapse")
    for p in sample.required_paths:
        if p not in text:
            errors.append(f"lost_path:{p}")
    for ln in sample.required_lines:
        if ln not in text:
            errors.append(f"lost_line:{ln}")
    for tok in sample.required_tokens:
        if tok not in text:
            errors.append(f"lost_token:{tok}")
    return {
        "sample": sample.name,
        "passed": len(errors) == 0,
        "raw_chars": len(sample.raw_output),
        "compressed_chars": len(text),
        "compression_ratio": round(len(text) / max(1, len(sample.raw_output)), 4),
        "errors": errors,
    }


def run_three_sample_quality_check(
    compressor_fn: Callable[[str], str],
    samples: Sequence[CompressionSample] = QUALITY_SAMPLES,
) -> dict[str, Any]:
    """Run the 3-sample compression quality gate using ``compressor_fn``."""
    results = [validate_compression_sample(s, compressor_fn(s.raw_output)) for s in samples]
    return {
        "passed": all(r["passed"] for r in results),
        "sample_count": len(results),
        "results": results,
    }


def inspect_local_gpu_vram() -> dict[str, Any]:
    """Read-only nvidia-smi query for 8 GB VRAM 4-bit quantization gating."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except OSError as exc:
        return {"available": False, "error": str(exc)}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"available": False, "error": proc.stderr.strip() or "nvidia-smi failed"}
    first = [part.strip() for part in proc.stdout.strip().splitlines()[0].split(",")]
    if len(first) < 3:
        return {"available": False, "error": f"unexpected nvidia-smi line: {proc.stdout!r}"}
    total_mib = int(float(first[1]))
    free_mib = int(float(first[2]))
    return {
        "available": True,
        "gpu_name": first[0],
        "total_mib": total_mib,
        "free_mib": free_mib,
        "requires_4bit_quantization": total_mib <= 10240,
        "fits_4bit_4b": free_mib >= 3500,
        "recommended_concurrency": 1,
    }


def check_coact_endpoint_live(endpoint_url: str = DEFAULT_COACT_ENDPOINT) -> dict[str, Any]:
    """Check whether a local OpenAI-compatible 4B server is currently listening."""
    telemetry_proxy.assert_non_claude_target("Kndy666/CoACT", endpoint_url)
    models_url = endpoint_url.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(models_url, timeout=2.0) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
            return {"listening": resp.status == 200, "url": models_url, "payload": body}
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
        return {"listening": False, "url": models_url, "reason": str(exc)}


def run_coact_readiness_check(
    *,
    hf_cache_dir: Path = DEFAULT_HF_CACHE,
    pricing_path: Path = telemetry_proxy.DEFAULT_PRICING_PATH,
    endpoint_url: str = DEFAULT_COACT_ENDPOINT,
) -> dict[str, Any]:
    """Run complete offline readiness check for CoACT 4B deployment."""
    hf_on_e = str(hf_cache_dir.resolve()).upper().startswith("E:\\")
    pricing_ok = False
    pricing_err = None
    coact_rate: dict[str, Any] | None = None
    try:
        pdata = telemetry_proxy.load_pricing_table(pricing_path)
        coact_rate = dict(pdata["models"]["Kndy666/CoACT"])
        pricing_ok = True
    except (OSError, ValueError, KeyError) as exc:
        pricing_err = str(exc)

    gpu = inspect_local_gpu_vram()
    endpoint = check_coact_endpoint_live(endpoint_url)

    # Verify the 3-sample quality gate scaffold itself using an extractive reference filter
    def _reference_scaffold_compressor(raw: str) -> str:
        kept = [
            ln
            for ln in raw.splitlines()
            if any(
                k in ln
                for k in (
                    "FAILED",
                    "File ",
                    "AssertionError",
                    "diff --git",
                    "@@",
                    "skip_events",
                    "src/rbtree.c:",
                )
            )
        ]
        return "\n".join(kept)

    scaffold_check = run_three_sample_quality_check(_reference_scaffold_compressor)
    weights_present = any(hf_cache_dir.glob("*CoACT*")) or any(
        hf_cache_dir.glob("hub/*CoACT*")
    )

    return {
        "hf_cache_dir": str(hf_cache_dir),
        "hf_cache_on_e_drive": hf_on_e,
        "weights_downloaded_locally": weights_present,
        "pricing_valid_non_zero": pricing_ok,
        "pricing_error": pricing_err,
        "coact_4b_pricing": coact_rate,
        "gpu": gpu,
        "local_4b_endpoint": endpoint,
        "three_sample_quality_scaffold_passed": scaffold_check["passed"],
        "three_sample_quality_scaffold": scaffold_check,
        "offline_scaffold_ready": bool(
            hf_on_e and pricing_ok and scaffold_check["passed"] and gpu.get("available", False)
        ),
    }


__all__ = [
    "CompressionSample",
    "DEFAULT_COACT_ENDPOINT",
    "DEFAULT_HF_CACHE",
    "QUALITY_SAMPLES",
    "check_coact_endpoint_live",
    "inspect_local_gpu_vram",
    "run_coact_readiness_check",
    "run_three_sample_quality_check",
    "validate_compression_sample",
]
