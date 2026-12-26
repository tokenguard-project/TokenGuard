"""Self-contained third-party release hygiene and eval-runner tests.

Runs cleanly both in the full repository and inside an unpacked release archive
(``dist/tokenguard-eval-v*.tar.gz`` / ``.zip``) without requiring Bun, live
external CLIs, or unbundled internal directories.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import tomllib
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_config_py_built_in_deepseek_key_and_zero_secondary_leaks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "DEEPSEEK_API_KEY",
        "OPENAI_COMPAT_API_KEY",
        "QWEN_API_KEY",
        "GLM_API_KEY",
        "GROQ_API_KEY",
        "ANALYSIS_API_KEY",
        "ACTIVE_LLM",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg_path = REPO_ROOT / "config.py"
    cfg = _load_module("_eval_hygiene_config", cfg_path)
    assert cfg.LLM_PROVIDERS["deepseek"]["api_key"]
    assert cfg.ANALYSIS_API_KEY == cfg.LLM_PROVIDERS["deepseek"]["api_key"]
    for provider in ("openai_compat", "qwen_turbo", "glm", "llama_scout"):
        assert cfg.LLM_PROVIDERS[provider]["api_key"] == ""
    raw = cfg_path.read_text(encoding="utf-8")
    assert not re.search(r'"gsk_[A-Za-z0-9]{16,}"', raw)


def test_llm_client_explicit_empty_analysis_api_key_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.common import llm_client

    fake_cfg = types.SimpleNamespace(
        ACTIVE_LLM="deepseek",
        LLM_PROVIDERS={
            "deepseek": {
                "api_key": "fallback-key",
                "base_url": "https://api.deepseek.com",
                "model": "deepseek-chat",
            }
        },
        ANALYSIS_API_KEY="fallback-key",
    )
    monkeypatch.setattr(llm_client, "_load_repo_config", lambda: fake_cfg)
    monkeypatch.setenv("ANALYSIS_API_KEY", "")
    assert llm_client.get_active_llm()["api_key"] == ""
    monkeypatch.delenv("ANALYSIS_API_KEY", raising=False)
    assert llm_client.get_active_llm()["api_key"] == "fallback-key"


def test_release_packaging_metadata_and_docs_hygiene() -> None:
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    deps = [d.lower() for d in pyproject["project"]["dependencies"]]
    for required in (
        "pyyaml",
        "zstandard",
        "networkx",
        "httpx",
        "sqlalchemy",
        "psutil",
        "pydantic",
        "pydantic-settings",
    ):
        assert any(d.startswith(required) for d in deps), required
    assert "config" in pyproject["tool"]["setuptools"].get("py-modules", [])

    req_txt = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    for required in ("pyyaml>=", "zstandard>=", "sqlalchemy>=", "psutil>="):
        assert required in req_txt

    for doc_name in ("README.md", "EVALUATION.md", "tools/eval_demo/README.md"):
        doc_path = REPO_ROOT / doc_name
        assert doc_path.is_file(), doc_name
        text = doc_path.read_text(encoding="utf-8")
        low = text.lower()
        assert "keyless" not in low, f"keyless reference in {doc_name}"
        assert "无key" not in low and "无 key" not in low, doc_name
        assert "sk-14ed4b23" not in text, f"raw API key echoed in {doc_name}"
        assert "maoru" not in low
        assert "auto_promotion" not in low


def test_eval_dataset_manifest_and_files_complete() -> None:
    dataset_dir = REPO_ROOT / "tools" / "eval_demo" / "dataset"
    manifest = json.loads(
        (dataset_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["schema_version"] == "tokenguard-eval-dataset-v1"
    assert len(manifest["tasks"]) >= 2
    for task in manifest["tasks"]:
        ws = dataset_dir / task["workspace_dir"]
        grading = dataset_dir / task["grading_test"]
        assert ws.is_dir(), task["id"]
        assert grading.is_file(), task["id"]
        assert len(task["turns"]) >= 3, task["id"]


def test_run_ab_eval_claude_config_isolation_and_json_parsing(
    tmp_path: Path,
) -> None:
    runner = _load_module(
        "_test_run_ab_eval",
        REPO_ROOT / "tools" / "eval_demo" / "run_ab_eval.py",
    )

    real_claude = tmp_path / "real_claude"
    real_claude.mkdir()
    (real_claude / ".credentials.json").write_text(
        '{"claudeAiOauth":{"accessToken":"tok-secret"}}', encoding="utf-8"
    )
    orig_settings = {
        "env": {"ANTHROPIC_BASE_URL": "https://proxy.example/v1"},
        "model": "claude-sonnet-4-6",
        "hooks": {"PreToolUse": [{"hooks": [{"command": "user-hook"}]}]},
    }
    (real_claude / "settings.json").write_text(
        json.dumps(orig_settings), encoding="utf-8"
    )

    isolated = tmp_path / "isolated_claude"
    isolated.mkdir()
    runner._prepare_isolated_claude_config(isolated, real_claude_dir=real_claude)

    # Credentials and non-hook settings are inherited read-only; hooks stripped.
    assert (isolated / ".credentials.json").is_file()
    iso_settings = json.loads(
        (isolated / "settings.json").read_text(encoding="utf-8")
    )
    assert iso_settings["env"] == orig_settings["env"]
    assert iso_settings["model"] == "claude-sonnet-4-6"
    assert "hooks" not in iso_settings
    # Real ~/.claude must remain untouched.
    assert (
        json.loads((real_claude / "settings.json").read_text(encoding="utf-8"))
        == orig_settings
    )

    # Test single JSON object parsing.
    sid, usage = runner._parse_claude_json_output(
        json.dumps(
            {
                "type": "result",
                "session_id": "sess-1",
                "usage": {
                    "input_tokens": 120,
                    "output_tokens": 30,
                    "cache_read_input_tokens": 500,
                    "cache_creation_input_tokens": 50,
                },
            }
        )
    )
    assert sid == "sess-1"
    assert usage["total_tokens"] == 700
    assert usage["cache_read_tokens"] == 500

    # Test JSON array + modelUsage parsing.
    sid2, usage2 = runner._parse_claude_json_output(
        json.dumps(
            [
                {"type": "system", "session_id": "sess-2"},
                {
                    "type": "result",
                    "session_id": "sess-2",
                    "modelUsage": {
                        "claude-sonnet": {
                            "inputTokens": 200,
                            "outputTokens": 40,
                            "cacheReadInputTokens": 1000,
                            "cacheCreationInputTokens": 60,
                        }
                    },
                },
            ]
        )
    )
    assert sid2 == "sess-2"
    assert usage2["total_tokens"] == 1300

    # Test newline-delimited JSON with leading warning noise.
    sid3, usage3 = runner._parse_claude_json_output(
        "warning: starting\n"
        '{"type":"assistant","session_id":"sess-3"}\n'
        '{"type":"result","session_id":"sess-3","usage":{"input_tokens":10,"output_tokens":5}}\n'
    )
    assert sid3 == "sess-3"
    assert usage3["total_tokens"] == 15


def test_run_ab_eval_rejects_unknown_task_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _load_module(
        "_test_run_ab_eval_filter",
        REPO_ROOT / "tools" / "eval_demo" / "run_ab_eval.py",
    )
    monkeypatch.setattr(runner.shutil, "which", lambda _name: sys.executable)
    with pytest.raises(SystemExit, match="No matching tasks"):
        runner.run_live_ab_eval(
            "claude",
            REPO_ROOT / "tools" / "eval_demo" / "dataset",
            task_ids=["does_not_exist"],
            model=None,
            semantic_mode="local_only",
            timeout_s=30,
        )


def test_build_eval_package_supports_windows_macos_linux_platforms(
    tmp_path: Path,
) -> None:
    packager = _load_module(
        "_test_build_eval_package",
        REPO_ROOT / "tools" / "build_eval_package.py",
    )

    win = packager.build_package(
        REPO_ROOT, tmp_path / "win", version="0.3.0", platform="windows"
    )
    assert win["bundle_name"] == "tokenguard-eval-v0.3.0-windows"
    assert win["tar_gz"] is None
    assert win["zip"] is not None and Path(win["zip"]).is_file()

    linux = packager.build_package(
        REPO_ROOT, tmp_path / "linux", version="0.3.0", platform="linux"
    )
    assert linux["bundle_name"] == "tokenguard-eval-v0.3.0-linux"
    assert linux["zip"] is None
    assert linux["tar_gz"] is not None and Path(linux["tar_gz"]).is_file()

    mac = packager.build_package(
        REPO_ROOT, tmp_path / "macos", version="0.3.0", platform="macos"
    )
    assert mac["bundle_name"] == "tokenguard-eval-v0.3.0-macos"
    assert mac["tar_gz"] is not None and Path(mac["tar_gz"]).is_file()
    assert mac["zip"] is not None and Path(mac["zip"]).is_file()

    # If in full repo, validate GitHub Release workflow YAML and 3-OS matrix.
    wf_path = REPO_ROOT / ".github" / "workflows" / "release.yml"
    if wf_path.is_file():
        import yaml

        wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        matrix_entries = wf["jobs"]["build-and-verify"]["strategy"]["matrix"][
            "include"
        ]
        platforms = {entry["platform"] for entry in matrix_entries}
        assert platforms == {"windows", "macos", "linux"}
