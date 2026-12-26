"""Regression tests for Track 3 security, privacy, clean-machine DB init,
backend CLI, Docker/dev scripts, OTel config, and Desktop host-safety hygiene.
"""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_config_py_strips_unused_provider_keys_and_preserves_deepseek(monkeypatch):
    env_vars = (
        "DEEPSEEK_API_KEY",
        "OPENAI_COMPAT_API_KEY",
        "QWEN_API_KEY",
        "GLM_API_KEY",
        "GROQ_API_KEY",
        "ANALYSIS_API_KEY",
        "ACTIVE_LLM",
    )
    for var in env_vars:
        monkeypatch.delenv(var, raising=False)

    cfg_path = REPO_ROOT / "config.py"
    cfg = _load_module_from_path("_test_clean_repo_config", cfg_path)

    assert cfg.LLM_PROVIDERS, "Expected LLM_PROVIDERS registry to be non-empty"
    # Evaluation plan intentionally provides a working default DeepSeek key.
    assert cfg.LLM_PROVIDERS["deepseek"]["api_key"]
    assert cfg.ANALYSIS_API_KEY == cfg.LLM_PROVIDERS["deepseek"]["api_key"]

    # Unused secondary providers must strictly read from env and default to "".
    for provider_name in ("openai_compat", "qwen_turbo", "glm", "llama_scout"):
        assert cfg.LLM_PROVIDERS[provider_name]["api_key"] == "", (
            f"Unused provider {provider_name!r} leaked a non-empty default api_key"
        )

    raw = cfg_path.read_text(encoding="utf-8")
    assert not re.search(r'"gsk_[A-Za-z0-9]{16,}"', raw)


def test_config_py_env_override_and_explicit_empty_analysis_api_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "dummy-provider-key")
    monkeypatch.setenv("ANALYSIS_API_KEY", "")
    monkeypatch.delenv("ACTIVE_LLM", raising=False)

    cfg = _load_module_from_path("_test_explicit_empty_config", REPO_ROOT / "config.py")
    assert cfg.LLM_PROVIDERS["deepseek"]["api_key"] == "dummy-provider-key"
    assert cfg.ANALYSIS_API_KEY == ""

    monkeypatch.setenv("ANALYSIS_API_KEY", "explicit-override-key")
    cfg2 = _load_module_from_path("_test_explicit_override_config", REPO_ROOT / "config.py")
    assert cfg2.ANALYSIS_API_KEY == "explicit-override-key"


def test_llm_client_explicit_empty_analysis_api_key_never_falls_back(monkeypatch):
    from src.common import llm_client

    fake_repo_cfg = types.SimpleNamespace(
        ACTIVE_LLM="deepseek",
        LLM_PROVIDERS={
            "deepseek": {
                "api_key": "fallback-provider-key",
                "base_url": "https://api.deepseek.com",
                "model": "deepseek-chat",
            }
        },
        ANALYSIS_API_KEY="fallback-repo-key",
    )
    monkeypatch.setattr(llm_client, "_load_repo_config", lambda: fake_repo_cfg)
    monkeypatch.setenv("ANALYSIS_API_KEY", "")

    active = llm_client.get_active_llm()
    assert active["api_key"] == ""

    # Whitespace-only explicit value must also remain disabled with zero fallback.
    monkeypatch.setenv("ANALYSIS_API_KEY", "   ")
    assert llm_client.get_active_llm()["api_key"] == ""

    # When ANALYSIS_API_KEY is absent from env, provider fallback still works.
    monkeypatch.delenv("ANALYSIS_API_KEY", raising=False)
    assert llm_client.get_active_llm()["api_key"] == "fallback-provider-key"


def test_ineff_semantic_verifier_removes_hardcoded_key_file_fallback(monkeypatch):
    from src.engine.detection.redundancy import ineff_semantic_verifier as verifier

    assert not hasattr(verifier, "DS_KEY_FALLBACK")
    source = Path(verifier.__file__).read_text(encoding="utf-8")
    assert "ds-key.txt" not in source
    assert "auto_promotion" not in source

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY is not available"):
        verifier.load_deepseek_key()


def test_database_creates_missing_sqlite_parent_directory(tmp_path):
    from src.engine.platform.storage import database

    nested_db = tmp_path / "nonexistent_a" / "nested_b" / "token_tool.db"
    assert not nested_db.parent.exists()

    database._ensure_sqlite_parent_dir(f"sqlite:///{nested_db.as_posix()}")
    assert nested_db.parent.is_dir()

    # In-memory URLs must be handled safely without creating stray directories.
    database._ensure_sqlite_parent_dir("sqlite:///:memory:")
    database._ensure_sqlite_parent_dir("sqlite:///file::memory:?cache=shared")

    # End-to-end cold import in a subprocess against a nonexistent nested path.
    cold_db = tmp_path / "cold_import_parent" / "sub" / "token_tool.db"
    assert not cold_db.parent.exists()
    env = os.environ.copy()
    env["TOKEN_TOOL_DATABASE_URL"] = f"sqlite:///{cold_db.as_posix()}"
    env["TOKEN_TOOL_DATA_DIR"] = str(cold_db.parent)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import src.engine.platform.storage.database as db; assert db.engine is not None",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert cold_db.parent.is_dir()
    assert cold_db.is_file()


def test_run_backend_supports_future_annotations_and_max_chars_forwarding():
    run_backend_path = REPO_ROOT / "src" / "app" / "backend" / "run_backend.py"
    source = run_backend_path.read_text(encoding="utf-8")
    assert "from __future__ import annotations" in source.splitlines()[:15]

    # Verify CLI --help advertises --max-chars and accepts the flag combination.
    proc = subprocess.run(
        [
            sys.executable,
            str(run_backend_path),
            "--hook-emit-context",
            "--max-chars",
            "1000",
            "--help",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"
    assert "--max-chars" in proc.stdout

    # Verify --max-chars is forwarded cleanly to context_emitter.run().
    run_backend = _load_module_from_path("_test_run_backend_mod", run_backend_path)
    captured: list[list[str]] = []

    fake_emitter = types.SimpleNamespace(
        run=lambda argv, stdin_text="": (captured.append(list(argv)) or 0)
    )
    fake_stdin = types.SimpleNamespace(read=lambda: "{}")
    fake_stdout = types.SimpleNamespace()
    with mock.patch.object(
        run_backend.importlib,
        "import_module",
        return_value=fake_emitter,
    ):
        rc = run_backend.main(
            [
                "--hook-emit-context",
                "--db-url",
                "sqlite:///:memory:",
                "--profile-session-id",
                "sess-1",
                "--adapter-variant",
                "modern",
                "--policy-revision",
                "rev-1",
                "--finding-id",
                "f-1",
                "--max-chars",
                "1000",
            ],
            stdin=fake_stdin,
            stdout=fake_stdout,
        )
    assert rc == 0
    assert len(captured) == 1
    assert "--max-chars" in captured[0]
    idx = captured[0].index("--max-chars")
    assert captured[0][idx + 1] == "1000"


def test_requirements_docker_otel_and_desktop_host_safety_hygiene():
    # requirements.txt includes psutil and httpx
    req = (REPO_ROOT / "src" / "app" / "backend" / "requirements.txt").read_text(
        encoding="utf-8"
    )
    assert "psutil>=" in req
    assert "httpx>=" in req

    # otelcol.yaml binds loopback only (not 0.0.0.0)
    otel_yaml = (REPO_ROOT / "otel" / "otelcol.yaml").read_text(encoding="utf-8")
    assert "127.0.0.1:4318" in otel_yaml
    assert "127.0.0.1:4317" in otel_yaml
    assert "0.0.0.0" not in otel_yaml

    # Dockerfile, entrypoint.sh, dev.sh use PYTHONPATH and src.engine.main:app
    dockerfile = (REPO_ROOT / "src" / "app" / "docker" / "Dockerfile").read_text(
        encoding="utf-8"
    )
    assert "PYTHONPATH=/app" in dockerfile
    assert "COPY src/ src/" in dockerfile

    entrypoint = (REPO_ROOT / "src" / "app" / "docker" / "entrypoint.sh").read_text(
        encoding="utf-8"
    )
    assert "src.engine.main:app" in entrypoint
    assert "PYTHONPATH=" in entrypoint

    dev_sh = (REPO_ROOT / "src" / "app" / "scripts" / "dev.sh").read_text(
        encoding="utf-8"
    )
    assert "src.engine.main:app" in dev_sh
    assert "PYTHONPATH=" in dev_sh

    # Desktop host safety checks
    otel_writer = (
        REPO_ROOT / "src" / "app" / "desktop" / "src" / "otel-config-writer.ts"
    ).read_text(encoding="utf-8")
    assert 'startsWith("OTEL_")' not in otel_writer
    assert 'startsWith("CLAUDE_CODE_")' not in otel_writer
    assert "MANAGED_CLAUDE_ENV_KEYS" in otel_writer
    assert "openclaw.json" in otel_writer
    assert ".bak" in otel_writer
    assert "renameSync" in otel_writer
    assert "refusing to overwrite" in otel_writer

    desktop_cfg = (
        REPO_ROOT / "src" / "app" / "desktop" / "src" / "config.ts"
    ).read_text(encoding="utf-8")
    assert '"product"' not in desktop_cfg
    assert "backendBinaryName" in desktop_cfg
    assert 'path.join(resourcesDir, "otel", "otelcol.yaml")' in desktop_cfg

    desktop_main = (
        REPO_ROOT / "src" / "app" / "desktop" / "src" / "main.ts"
    ).read_text(encoding="utf-8")
    assert "resolveExecutablePath" in desktop_main
    assert "TOKEN_TOOL_OPEN_AT_LOGIN" in desktop_main

    # README / EVALUATION / CI existence and hygiene
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "auto_promotion" not in readme
    assert "maoru" not in readme
    assert "EVALUATION.md" in readme
    assert (REPO_ROOT / "EVALUATION.md").is_file()
    assert (REPO_ROOT / ".github" / "workflows" / "ci.yml").is_file()
