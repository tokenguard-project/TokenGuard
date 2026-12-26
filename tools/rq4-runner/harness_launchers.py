"""Four-harness isolated launch specs, SHA/version guards, cleanup, and follow-up loop (S1-08).

Builds strictly isolated subprocess invocations matching verified ``--help`` flag
orders for pinned Claude Code ``2.1.335.0``, Codex ``0.160.0``, OpenCode
``2.1.2``, and DSH ``0.2.3-alpha.3`` without polluting user profiles or ``W1``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Mapping
import urllib.parse
import uuid

from src.engine.agent_adapters.harness_identity import (
    EXPERIMENT_LOCKED_BINARY_SHA256,
    canonical_harness_name,
)
from src.harness.harness_version_probe import probe_harness_version

FOLLOWUP_AUTO_REPLY = "请按初始需求自行决定并给出完整分析与方案"
FOLLOWUP_AUTO_REPLY_EN = (
    "Please proceed autonomously based on the initial request and implement the complete "
    "deliverable directly in the current workspace without waiting for plan approval or git setup."
)
MAX_FOLLOWUP_ROUNDS = 3

TURN_PROTOCOL_SINGLE = "single_turn"
TURN_PROTOCOL_SCRIPTED = "multi_turn_scripted"
TURN_PROTOCOL_CLARIFICATION = "allow_clarification_followup"
VALID_TURN_PROTOCOLS = (
    TURN_PROTOCOL_SINGLE,
    TURN_PROTOCOL_SCRIPTED,
    TURN_PROTOCOL_CLARIFICATION,
)

_DEFAULT_PINNED_DIR = Path(r"E:\rq4-experiments\pinned-harnesses")
_DEFAULT_PYTHON_EXE = (
    Path(
        r"D:\work\auto_promotion\token_reduce\product\backend\.venv\Scripts\python.exe"
    )
    if os.name == "nt"
    else Path(sys.executable)
)
_DEFAULT_NODE_EXE = Path(r"D:\node.exe")
_CACHE_BIN_DIR = Path(r"E:\rq4-experiments\caches\bin")
_ZIG_BIN_DIR = Path(r"E:\rq4-experiments\tools\zig")

_LOCAL_GATEWAY_DUMMY_KEY = "rq4-local-deepseek-gateway"
_EXTERNAL_PROXY_ENV_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)
_GATEWAY_ALLOWED_DEEPSEEK_MODELS: frozenset[str] = frozenset(
    {"deepseek-chat", "deepseek-reasoner", "deepseek-flash", "deepseek-coder"}
)
_GATEWAY_MODEL_PREFIXES = ("deepseek-official/", "deepseek/")
_GATEWAY_MODEL_TAG_RE = re.compile(r"\[[^\[\]]*\]$")
_SENSITIVE_CREDENTIAL_ENV_KEYS: frozenset[str] = frozenset(
    {
        "ANALYSIS_API_KEY",
        "DEEPSEEK_API_KEY",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "OPENAI_API_KEY",
        "OPENAI_AUTH_TOKEN",
        "CODEX_API_KEY",
        "OPENCODE_API_KEY",
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "HF_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
        "GITHUB_TOKEN",
        "GH_TOKEN",
    }
)
_SENSITIVE_CREDENTIAL_ENV_SUFFIXES = ("_API_KEY", "_AUTH_TOKEN")

_QUESTION_CUES = (
    "请确认",
    "请问",
    "是否需要",
    "would you like",
    "which option",
    "should i",
    "do you want",
    "please clarify",
    "please confirm",
    "approve this plan",
    "godkjenner du",
    "waiting for approval",
    "before making changes",
)
_BLOCKING_APPROVAL_CUES = (
    "approve this plan",
    "godkjenner du",
    "før jeg går videre",
    "avklaring før",
    "før kodeendringer",
    "soll ich fortfahren",
    "bitte bestätigen",
    "waiting for approval",
    "before making changes",
    "which option",
    "请确认后",
    "是否继续",
    "请确认是否",
    "waiting for your confirmation",
    "awaiting approval",
    "before i proceed",
)
_EXPLICIT_CLARIFICATION_CUES = (
    "\u8bf7\u786e\u8ba4",
    "\u8bf7\u95ee",
    "which option",
    "please clarify",
    "please confirm",
    "approve this plan",
    "before making changes",
)
_OFFER_CHOICE_OR_EDIT_CUES = (
    "\u8fd8\u662f",
    " or ",
    "\u4fee\u6539",
    "\u7f16\u8f91",
    "\u5220\u9664",
    "\u6539\u5199",
    "\u54ea\u4e2a",
    "\u54ea\u4e00\u4e2a",
    "\u65b9\u6848",
)
_NON_BLOCKING_CLOSING_OFFER_RE = re.compile(
    "|".join(
        [
            # ZH polite offer-to-help / open-ended sign-off
            r"\u9700\u8981\u6211(?:\u5e2e\u4f60|\u5e2e\u60a8|\u4e3a\u60a8|\u4e3a\u4f60)?(?:\u5728\u8fd9\u4e2a\u76ee\u5f55\u91cc|\u5728\u8fd9\u91cc|\u7ee7\u7eed|\u518d|\u8fdb\u4e00\u6b65)?\u505a(?:\u4e9b|\u70b9)?\u4ec0\u4e48\u5417",
            r"\u9700\u8981\u6211(?:\u5e2e\u4f60|\u5e2e\u60a8|\u4e3a\u60a8|\u4e3a\u4f60)?(?:\u67e5\u770b|\u770b\u770b|\u68c0\u67e5|\u5206\u6790|\u6d4f\u89c8|\u4e86\u89e3|\u7ee7\u7eed|\u5904\u7406|\u505a)[^\uff1f?]*?(?:\u5417|\u4e48)",
            r"\u8fd8\u6709(?:\u4ec0\u4e48|\u5176\u4ed6|\u522b\u7684)(?:\u9700\u8981|\u53ef\u4ee5)(?:\u6211)?(?:\u5e2e|\u534f\u52a9|\u505a).*\u5417",
            r"\u6709(?:\u4ec0\u4e48|\u6ca1\u6709\u5176\u4ed6)(?:\u6211\u53ef\u4ee5|\u53ef\u4ee5|\u9700\u8981\u6211)\u5e2e(?:\u4f60|\u60a8|\u5fd9)\u7684\u5417",
            r"\u8bf7\u95ee(?:\u8fd8\u6709)?\u4ec0\u4e48(?:\u6211\u53ef\u4ee5|\u53ef\u4ee5)\u5e2e(?:\u4f60|\u60a8)\u7684\u5417",
            r"\u8fd8\u9700\u8981(?:\u6211)?(?:\u505a\u4ec0\u4e48|\u5e2e\u4ec0\u4e48|\u5e2e\u5fd9|\u4ec0\u4e48\u5e2e\u52a9)\u5417",
            r"\u6709\u4ec0\u4e48\u6211\u53ef\u4ee5(?:\u5e2e\u60a8|\u5e2e\u4f60|\u534f\u52a9)\u7684\u5417",
            # EN polite offer-to-help / open-ended sign-off
            r"(?:is there )?anything else(?: i can| you(?:'d| would) like me to)? "
            r"(?:help(?: you)?(?: with)?|do(?: for you)?|assist(?: you)? with)",
            r"how (?:can|may) i (?:help|assist)(?: you)?(?: today)?",
            r"what (?:can|may) i (?:do|help(?: with)?)(?: for you)?(?: today)?",
            r"would you like (?:me to )?(?:help with )?anything else",
            r"(?:do you )?need (?:any other help|anything else)",
            r"can i help(?: you)? with anything else",
            r"let me know if (?:you need|there is) anything else",
            r"(?:would you like|do you want) me to (?:check|inspect|look at|explore|review) "
            r"(?:the )?(?:current )?(?:workspace|directory|repo|repository|files)(?: for you)?",
            # DE polite offer-to-help / open-ended sign-off
            r"m\u00f6chten sie noch weitere (?:details|informationen|hilfe)",
            r"kann ich ihnen (?:sonst )?noch (?:etwas )?helfen",
            r"gibt es noch etwas(?:, wobei ich helfen kann)?",
            # NO polite offer-to-help / open-ended sign-off
            r"kan jeg hjelpe(?: deg)? med noe annet",
            r"er det noe annet jeg kan hjelpe(?: deg)? med",
        ]
    ),
    re.IGNORECASE,
)
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
_URL_RE = re.compile(r"https?://\S+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]")


def _load_anthropic_mock_mod():
    mod_name = "rq4_anthropic_sse_mock"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = Path(__file__).resolve().parent / "anthropic_sse_mock.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_windows_sandbox_mod():
    mod_name = "rq4_windows_sandbox"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = Path(__file__).resolve().parent / "windows_sandbox.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _stream_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_pinned_binary_sha256(
    host: str,
    executable_path: Path,
    *,
    expected_sha256: str | None = None,
) -> str:
    """Verify streaming SHA-256 of pinned harness binary before launch."""

    canonical = canonical_harness_name(host)
    if canonical is None:
        raise ValueError(f"unsupported_host: {host!r}")
    exe = Path(executable_path)
    if not exe.is_file():
        raise FileNotFoundError(f"missing_harness_binary: {exe}")
    target = expected_sha256 or EXPERIMENT_LOCKED_BINARY_SHA256.get(canonical)
    if not target:
        raise ValueError(f"missing_expected_sha256: {canonical!r}")
    actual = _stream_sha256(exe)
    if actual.lower() != target.lower():
        raise ValueError(
            f"sha256_mismatch for {canonical}: expected={target} actual={actual}"
        )
    return actual


def resolve_pinned_executable(
    host: str,
    *,
    pinned_dir: Path = _DEFAULT_PINNED_DIR,
) -> tuple[Path, Path | None]:
    """Return ``(executable_path, dsh_entry_js)`` for the canonical host."""

    canonical = canonical_harness_name(host)
    if canonical is None:
        raise ValueError(f"unsupported_host: {host!r}")
    if canonical == "claude":
        return pinned_dir / "claude-2.1.335.0" / "claude.exe", None
    if canonical == "codex":
        return pinned_dir / "codex-0.160.0" / "codex.exe", None
    if canonical == "opencode":
        return pinned_dir / "opencode-2.1.2" / "opencode.exe", None
    if canonical == "dsh":
        dsh_js = (
            pinned_dir
            / "dsh-0.2.3-alpha.3"
            / "node_modules"
            / "@deepseek-ai"
            / "dsh"
            / "lib"
            / "bin.js"
        )
        return _DEFAULT_NODE_EXE, dsh_js
    raise ValueError(f"unsupported_host: {host!r}")


@dataclass(frozen=True)
class LaunchSpec:
    """Fully constructed, workspace-isolated launch command & environment."""

    host: str
    arm: str
    run_id: str
    session_uuid: str
    argv: tuple[str, ...]
    stdin_text: str | None
    env: dict[str, str]
    cwd: Path
    scratch_dir: Path
    temp_cleanup_paths: tuple[Path, ...] = ()
    config_artifacts: tuple[Path, ...] = ()
    dsh_home: Path | None = None
    initial_prompt: str = ""
    turn_protocol: str = TURN_PROTOCOL_CLARIFICATION
    scripted_followup_prompts: tuple[str, ...] = ()
    sandbox_slot_idx: int | None = None
    _resume_builder: Callable[[str, str | None], tuple[tuple[str, ...], str | None]] | None = field(
        default=None, repr=False, compare=False
    )

    def build_resume(
        self, followup_prompt: str, *, native_session_id: str | None = None
    ) -> tuple[tuple[str, ...], str | None]:
        if self._resume_builder is None:
            raise NotImplementedError(f"resume_not_configured: host={self.host}")
        return self._resume_builder(followup_prompt, native_session_id)


@dataclass(frozen=True)
class SubprocessAttemptResult:
    """Captured output of one subprocess execution turn."""

    returncode: int
    stdout: str
    stderr: str
    final_text: str
    timed_out: bool = False
    duration_ms: float = 0.0
    native_session_id: str | None = None
    terminal_error_kind: str | None = None
    terminal_error_message: str | None = None


@dataclass(frozen=True)
class FollowupExecutionResult:
    """Combined outcome across initial attempt + up to 3 auto-reply rounds."""

    attempts: tuple[SubprocessAttemptResult, ...]
    followup_rounds: int
    final_text: str
    clean_exit: bool
    timed_out: bool
    total_duration_ms: float
    terminal_error_kind: str | None = None
    terminal_error_message: str | None = None
    turn_sources: tuple[dict[str, Any], ...] = ()
    turn_protocol: str = TURN_PROTOCOL_CLARIFICATION


def _quote_posix_or_cmd(path: Path) -> str:
    return path.as_posix()


def _claude_hook_command(python_exe: Path) -> str:
    return f'"{_quote_posix_or_cmd(python_exe)}" -P -m src.harness.hooks.cli'


def _codex_hook_command(python_exe: Path) -> str:
    exe_str = _quote_posix_or_cmd(python_exe)
    # Codex 0.160.0 executes Windows hook commands under PowerShell, where a
    # leading quoted path without `&` parses as a bare string literal.
    if " " not in exe_str:
        return f"{exe_str} -P -m src.harness.hooks.codex_hook_cli"
    if os.name == "nt":
        return f'& "{exe_str}" -P -m src.harness.hooks.codex_hook_cli'
    return f'"{exe_str}" -P -m src.harness.hooks.codex_hook_cli'


def _write_json(path: Path, data: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def _validate_local_gateway_url(url: str) -> str:
    """Validate that a DeepSeek gateway URL points strictly to local 127.0.0.1."""

    raw = str(url).strip()
    parsed = urllib.parse.urlsplit(raw)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"deepseek_gateway_url has invalid port: {url!r}") from exc
    if parsed.scheme != "http":
        raise ValueError(f"deepseek_gateway_url must use http scheme: {url!r}")
    if parsed.hostname != "127.0.0.1":
        raise ValueError(
            f"deepseek_gateway_url host must be exact 127.0.0.1: {url!r}"
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"deepseek_gateway_url must not carry userinfo: {url!r}")
    if port is None:
        raise ValueError(f"deepseek_gateway_url must include explicit port: {url!r}")
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        raise ValueError(f"deepseek_gateway_url must have root path only: {url!r}")
    return f"http://127.0.0.1:{port}"


def _strip_external_proxy_env(env: dict[str, str]) -> None:
    """Remove external proxy variables and pin NO_PROXY to loopback only."""

    for proxy_key in _EXTERNAL_PROXY_ENV_KEYS:
        env.pop(proxy_key, None)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"


def _strip_sensitive_credential_env(
    env: dict[str, str],
    *,
    keep_keys: frozenset[str] = frozenset(),
) -> None:
    """Remove host credential variables from a child env (case-insensitive).

    Only exact-case keys listed in ``keep_keys`` (the local dummy placeholders
    set by the gateway branch) are retained; any case-variant alias such as
    ``deepseek_api_key`` carrying a real host secret is still stripped.
    """

    for key in list(env.keys()):
        if key in keep_keys:
            continue
        upper = str(key).upper()
        if upper in _SENSITIVE_CREDENTIAL_ENV_KEYS or upper.endswith(
            _SENSITIVE_CREDENTIAL_ENV_SUFFIXES
        ):
            env.pop(key, None)


def _validate_gateway_model(host: str, chosen_model: str) -> None:
    """Reject non-DeepSeek provider/model choices when using the local gateway."""

    canonical = canonical_harness_name(host) or host
    raw = str(chosen_model or "").strip()
    if not raw:
        raise ValueError(f"gateway model must be a non-empty DeepSeek model: {chosen_model!r}")
    if canonical == "opencode":
        if "/" not in raw:
            raise ValueError(
                f"opencode gateway model must use provider/model format: {chosen_model!r}"
            )
        provider, model_part = raw.split("/", 1)
        if provider.casefold() != "deepseek":
            raise ValueError(
                f"opencode gateway model provider must be 'deepseek': {chosen_model!r}"
            )
    else:
        model_part = raw
        lowered = model_part.casefold()
        for prefix in _GATEWAY_MODEL_PREFIXES:
            if lowered.startswith(prefix):
                model_part = model_part[len(prefix) :]
                break
    model_name = _GATEWAY_MODEL_TAG_RE.sub("", model_part.strip()).strip()
    if model_name.casefold() not in _GATEWAY_ALLOWED_DEEPSEEK_MODELS:
        raise ValueError(
            "gateway model must be in the frozen DeepSeek allowlist "
            f"(allowed: {sorted(_GATEWAY_ALLOWED_DEEPSEEK_MODELS)}): {chosen_model!r}"
        )


def _build_claude_settings(arm: str, settings_path: Path, python_exe: Path) -> Path:
    if arm == "vanilla":
        return _write_json(settings_path, {"hooks": {}})
    cmd = _claude_hook_command(python_exe)
    hook_entry = [{"matcher": ".*", "hooks": [{"type": "command", "command": cmd}]}]
    no_matcher_entry = [{"hooks": [{"type": "command", "command": cmd}]}]
    settings = {
        "hooks": {
            "PreToolUse": hook_entry,
            "PostToolUse": hook_entry,
            "PostToolUseFailure": hook_entry,
            "UserPromptSubmit": no_matcher_entry,
            "Stop": no_matcher_entry,
            "SubagentStop": no_matcher_entry,
            "PostCompact": no_matcher_entry,
            "SessionEnd": no_matcher_entry,
        }
    }
    return _write_json(settings_path, settings)


def _build_codex_hooks(
    arm: str,
    hooks_path: Path,
    python_exe: Path,
    *,
    include_post_compact: bool = True,
) -> tuple[Path, ...]:
    if arm == "vanilla":
        return ()
    cmd = _codex_hook_command(python_exe)
    entry = [{"matcher": ".*", "hooks": [{"type": "command", "command": cmd}]}]
    simple = [{"hooks": [{"type": "command", "command": cmd}]}]
    hooks: dict[str, Any] = {
        "PreToolUse": entry,
        "PostToolUse": entry,
        "UserPromptSubmit": simple,
        "Stop": simple,
    }
    if include_post_compact:
        hooks["PostCompact"] = simple
    payload = {"hooks": hooks}
    _write_json(hooks_path, payload)
    return (hooks_path,)


def _resolve_shared_cache_dirs(
    scratch_dir: Path,
    raw_base_env: Mapping[str, str],
) -> tuple[Path, Path, Path, Path]:
    """Resolve cache and temp roots without polluting POSIX CWD with Windows drive paths."""
    override = str(raw_base_env.get("RQ4_CACHE_ROOT") or "").strip()
    if override:
        exp_caches_root = Path(override)
        exp_tmp_dir = exp_caches_root / "tmp"
    elif (
        os.name == "nt"
        and _CACHE_BIN_DIR.parent.drive
        and Path(f"{_CACHE_BIN_DIR.parent.drive}\\").exists()
    ):
        exp_caches_root = _CACHE_BIN_DIR.parent
        exp_tmp_dir = exp_caches_root.parent / "tmp"
    else:
        exp_caches_root = scratch_dir / "caches"
        exp_tmp_dir = scratch_dir / "tmp"
    exp_tmp_dir.mkdir(parents=True, exist_ok=True)
    npm_cache_dir = exp_caches_root / "npm"
    pip_cache_dir = exp_caches_root / "pip"
    uv_cache_dir = exp_caches_root / "uv"
    for cdir in (npm_cache_dir, pip_cache_dir, uv_cache_dir):
        cdir.mkdir(parents=True, exist_ok=True)
    return exp_tmp_dir, npm_cache_dir, pip_cache_dir, uv_cache_dir


def build_launch_spec(
    *,
    host: str,
    arm: str,
    prompt: str,
    live_w1_dir: Path,
    scratch_dir: Path,
    state_dir: Path,
    run_id: str,
    repo_root: Path,
    executable_path: Path | None = None,
    dsh_entry_js: Path | None = None,
    model: str | None = None,
    anthropic_base_url: str | None = None,
    deepseek_gateway_url: str | None = None,
    allow_live_claude_api: bool = False,
    python_exe: Path = _DEFAULT_PYTHON_EXE,
    base_env: Mapping[str, str] | None = None,
    verify_binary: bool = True,
    sandbox_slot_idx: int | None = None,
    turn_protocol: str = TURN_PROTOCOL_CLARIFICATION,
    scripted_followup_prompts: tuple[str, ...] = (),
    agent_python_dirs: tuple[Path, ...] = (),
    agent_virtual_env: Path | None = None,
    include_codex_post_compact: bool = False,
) -> LaunchSpec:
    """Build an isolated, flag-order-verified LaunchSpec for one of the 4 hosts.

    ``agent_python_dirs`` (the run's own venv Scripts first) replace the
    bridge interpreter's directories on the agent's PATH; ``python_exe`` stays
    the bridge's interpreter (``RQ4_PYTHON_BIN``).
    """

    canonical = canonical_harness_name(host)
    if canonical is None:
        raise ValueError(f"unsupported_host: {host!r}")
    if turn_protocol not in VALID_TURN_PROTOCOLS:
        raise ValueError(f"unsupported_turn_protocol: {turn_protocol!r}")
    gateway_url: str | None = None
    if deepseek_gateway_url is not None:
        gateway_url = _validate_local_gateway_url(deepseek_gateway_url)
    scripted_prompts = tuple(str(p) for p in scripted_followup_prompts)
    if executable_path is None:
        executable_path, resolved_dsh_js = resolve_pinned_executable(canonical)
        if dsh_entry_js is None:
            dsh_entry_js = resolved_dsh_js
    exe = Path(executable_path)

    if verify_binary:
        if canonical == "dsh":
            if dsh_entry_js is None or not Path(dsh_entry_js).is_file():
                raise FileNotFoundError(f"missing_dsh_entry_js: {dsh_entry_js}")
            verify_pinned_binary_sha256(canonical, Path(dsh_entry_js))
        else:
            verify_pinned_binary_sha256(canonical, exe)
            probe_harness_version(canonical, exe)

    live_w1_dir = Path(live_w1_dir)
    scratch_dir = Path(scratch_dir)
    state_dir = Path(state_dir)
    repo_root = Path(repo_root)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)

    # Per-run private home/cache/temp/profile directories for every harness & arm.
    run_user_home = scratch_dir / "user_home"
    run_appdata = scratch_dir / "appdata"
    run_localappdata = scratch_dir / "localappdata"
    run_tmp = scratch_dir / "tmp"
    run_zig_cache = scratch_dir / "zig_cache"
    run_browser_profile = scratch_dir / "browser_profile"
    for private_dir in (
        run_user_home,
        run_appdata,
        run_localappdata,
        run_tmp,
        run_zig_cache,
        run_browser_profile,
    ):
        private_dir.mkdir(parents=True, exist_ok=True)

    run_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"rq4:{run_id}"))
    raw_base_env = dict(os.environ if base_env is None else base_env)

    # Preserve existing PYTHONPATH entries while ensuring repo_root resolves first.
    existing_pp = raw_base_env.get("PYTHONPATH", "")
    repo_str = str(repo_root)
    pythonpath = (
        f"{repo_str}{os.pathsep}{existing_pp}" if existing_pp else repo_str
    )
    existing_path = raw_base_env.get("PATH", "")
    path_prefix_entries: list[str] = []
    if os.name == "nt" and _CACHE_BIN_DIR.is_dir():
        path_prefix_entries.append(str(_CACHE_BIN_DIR))
    # The bridge's interpreter directories; kept off the agent's PATH when the
    # run has its own Python (the bridge is spawned by absolute path).
    default_py_dir = (
        str(_DEFAULT_PYTHON_EXE.parent)
        if (os.name == "nt" or _DEFAULT_PYTHON_EXE.is_file())
        else None
    )
    bridge_py_dirs = {
        p for p in (default_py_dir, str(python_exe.parent)) if p
    }
    if agent_python_dirs:
        path_prefix_entries.extend(str(p) for p in agent_python_dirs)
    else:
        if default_py_dir:
            path_prefix_entries.append(default_py_dir)
        py_parent = str(python_exe.parent)
        if py_parent and py_parent != "." and py_parent not in path_prefix_entries:
            path_prefix_entries.append(py_parent)
    if os.name == "nt" and _ZIG_BIN_DIR.is_dir():
        path_prefix_entries.append(str(_ZIG_BIN_DIR))
    if (
        os.name == "nt"
        and _DEFAULT_NODE_EXE.is_file()
        and str(_DEFAULT_NODE_EXE.parent) not in path_prefix_entries
    ):
        path_prefix_entries.append(str(_DEFAULT_NODE_EXE.parent))
    if os.name == "nt":
        for git_dir in (
            Path(r"C:\Program Files\Git\bin"),
            Path(r"C:\Program Files\Git\cmd"),
            Path(r"C:\Program Files\Git\usr\bin"),
        ):
            if git_dir.is_dir() and str(git_dir) not in path_prefix_entries:
                path_prefix_entries.append(str(git_dir))
    merged_path_parts = [p for p in path_prefix_entries if p]
    bridge_py_keys = {os.path.normcase(os.path.normpath(p)) for p in bridge_py_dirs}
    if existing_path:
        for seg in existing_path.split(os.pathsep):
            if agent_python_dirs and seg and os.path.normcase(os.path.normpath(seg)) in bridge_py_keys:
                continue
            if seg and seg not in merged_path_parts:
                merged_path_parts.append(seg)
    merged_path = os.pathsep.join(merged_path_parts)

    _exp_tmp_dir, npm_cache_dir, pip_cache_dir, uv_cache_dir = (
        _resolve_shared_cache_dirs(scratch_dir, raw_base_env)
    )

    common_env: dict[str, str] = {
        **raw_base_env,
        "PATH": merged_path,
        "PYTHONPATH": pythonpath,
        "PYTHONIOENCODING": "utf-8",
        "HOME": str(run_user_home),
        "USERPROFILE": str(run_user_home),
        "APPDATA": str(run_appdata),
        "LOCALAPPDATA": str(run_localappdata),
        "TMP": str(run_tmp),
        "TEMP": str(run_tmp),
        "ZIG_GLOBAL_CACHE_DIR": str(run_zig_cache),
        "ZIG_LOCAL_CACHE_DIR": str(run_zig_cache),
        "CHROME_USER_DATA_DIR": str(run_browser_profile),
        "PIP_CACHE_DIR": str(pip_cache_dir),
        "UV_CACHE_DIR": str(uv_cache_dir),
        "NPM_CONFIG_CACHE": str(npm_cache_dir),
        "npm_config_cache": str(npm_cache_dir),
        "RQ4_HOST": canonical,
        "RQ4_ABLATION_ARM": arm,
        "RQ4_RUN_ID": run_id,
        "RQ4_PYTHON_BIN": str(python_exe),
        "RQ4_REPO_ROOT": repo_str,
        "RQ4_BRIDGE_TIMEOUT_MS": raw_base_env.get("RQ4_BRIDGE_TIMEOUT_MS") or "30000",
        "RQ4_ONLINE_TIMEOUT_MS": raw_base_env.get("RQ4_ONLINE_TIMEOUT_MS") or "30000",
    }
    if agent_python_dirs:
        common_env.pop("PYTHONHOME", None)
        if agent_virtual_env is not None:
            common_env["VIRTUAL_ENV"] = str(agent_virtual_env)
    # Preserve an explicitly configured shared Playwright browser cache; never invent one.
    if "PLAYWRIGHT_BROWSERS_PATH" in raw_base_env:
        common_env["PLAYWRIGHT_BROWSERS_PATH"] = raw_base_env["PLAYWRIGHT_BROWSERS_PATH"]
    if arm == "vanilla":
        common_env.pop("RQ4_STATE_DIR", None)
        common_env.pop("RQ4_NATIVE_ROOT", None)
        common_env.pop("RQ4_ONLINE_ENGINE", None)
    else:
        common_env["RQ4_STATE_DIR"] = str(state_dir)
        common_env["RQ4_NATIVE_ROOT"] = str(state_dir)

    if canonical == "claude":
        mock_mod = _load_anthropic_mock_mod()
        claude_cfg = scratch_dir / "claude_config"
        claude_home = scratch_dir / "claude_home"
        settings_path = _build_claude_settings(
            arm, scratch_dir / "claude_settings.json", python_exe
        )
        claude_extra_env = {"RQ4_ONLINE_ENGINE": "1"} if arm != "vanilla" else {}

        if gateway_url is not None:
            if anthropic_base_url is not None:
                raise ValueError(
                    "cannot set both anthropic_base_url and deepseek_gateway_url"
                )
            chosen_model = model or "deepseek-flash"
            _validate_gateway_model(canonical, chosen_model)
            claude_cfg.mkdir(parents=True, exist_ok=True)
            claude_home.mkdir(parents=True, exist_ok=True)
            env = {
                **common_env,
                "ANTHROPIC_BASE_URL": f"{gateway_url}/anthropic",
                "ANTHROPIC_AUTH_TOKEN": _LOCAL_GATEWAY_DUMMY_KEY,
                "ANTHROPIC_API_KEY": _LOCAL_GATEWAY_DUMMY_KEY,
                "ANTHROPIC_MODEL": chosen_model,
                "ANTHROPIC_DEFAULT_OPUS_MODEL": chosen_model,
                "ANTHROPIC_DEFAULT_SONNET_MODEL": chosen_model,
                "ANTHROPIC_DEFAULT_HAIKU_MODEL": chosen_model,
                "CLAUDE_CONFIG_DIR": str(claude_cfg),
                "HOME": str(claude_home),
                "USERPROFILE": str(claude_home),
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                "DISABLE_TELEMETRY": "1",
                "DISABLE_ERROR_REPORTING": "1",
                "DISABLE_AUTOUPDATER": "1",
                "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
            }
            for clear_key in (
                "CLAUDE_CODE_USE_BEDROCK",
                "CLAUDE_CODE_USE_VERTEX",
                "CLAUDE_CODE_USE_FOUNDRY",
                "ANTHROPIC_CUSTOM_HEADERS",
                "DEEPSEEK_API_KEY",
                "OPENAI_API_KEY",
            ):
                env.pop(clear_key, None)
            _strip_external_proxy_env(env)
            _strip_sensitive_credential_env(
                env,
                keep_keys=frozenset({"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"}),
            )
            env.update(claude_extra_env)
        elif anthropic_base_url is not None:
            chosen_model = model or "claude-sonnet-4-5-mock"
            env = mock_mod.build_claude_mock_env(
                common_env,
                base_url=anthropic_base_url,
                claude_config_dir=claude_cfg,
                home_dir=claude_home,
                extra_env=claude_extra_env,
            )
        else:
            chosen_model = model or "claude-sonnet-4-5-mock"
            if not allow_live_claude_api:
                raise ValueError(
                    "ANTHROPIC_BASE_URL must point to local 127.0.0.1 mock "
                    "(live Claude API calls are blocked by default)"
                )
            claude_cfg.mkdir(parents=True, exist_ok=True)
            env = {
                **common_env,
                "CLAUDE_CONFIG_DIR": str(claude_cfg),
                **claude_extra_env,
            }

        # CRITICAL: never pass --bare (it skips hooks!).
        argv = (
            str(exe),
            "-p",
            prompt,
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-hook-events",
            "--session-id",
            run_uuid,
            "--settings",
            str(settings_path),
            "--setting-sources",
            "local",
            "--permission-mode",
            "bypassPermissions",
            "--permission-prompts",
            "none",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--no-chrome",
            "--model",
            chosen_model,
        )

        def _claude_resume(
            followup_prompt: str, native_sid: str | None
        ) -> tuple[tuple[str, ...], str | None]:
            sid = native_sid or run_uuid
            return (
                (
                    str(exe),
                    "-p",
                    followup_prompt,
                    "--resume",
                    sid,
                    "--output-format",
                    "stream-json",
                    "--verbose",
                    "--include-hook-events",
                    "--settings",
                    str(settings_path),
                    "--setting-sources",
                    "local",
                    "--permission-mode",
                    "bypassPermissions",
                    "--permission-prompts",
                    "none",
                    "--strict-mcp-config",
                    "--disable-slash-commands",
                    "--no-chrome",
                    "--model",
                    chosen_model,
                ),
                None,
            )

        return LaunchSpec(
            host=canonical,
            arm=arm,
            run_id=run_id,
            session_uuid=run_uuid,
            argv=argv,
            stdin_text=None,
            env=env,
            cwd=live_w1_dir,
            scratch_dir=scratch_dir,
            config_artifacts=(settings_path,),
            initial_prompt=prompt,
            turn_protocol=turn_protocol,
            scripted_followup_prompts=scripted_prompts,
            sandbox_slot_idx=sandbox_slot_idx,
            _resume_builder=_claude_resume,
        )

    if canonical == "codex":
        if gateway_url is not None:
            chosen_model = model or "deepseek-flash"
            _validate_gateway_model(canonical, chosen_model)
        else:
            chosen_model = model or "gpt-6.1-sol"
        hooks_files = _build_codex_hooks(
            arm,
            live_w1_dir / ".codex" / "hooks.json",
            python_exe,
            include_post_compact=include_codex_post_compact,
        )
        codex_user_home = scratch_dir / "user_home"
        codex_user_home.mkdir(parents=True, exist_ok=True)
        env = {
            **common_env,
            "HOME": str(codex_user_home),
            "USERPROFILE": str(codex_user_home),
            "CODEX_DISABLE_TELEMETRY": "1",
        }
        codex_config_artifacts: tuple[Path, ...] = hooks_files
        if gateway_url is not None:
            codex_home = scratch_dir / "codex_home"
            codex_home.mkdir(parents=True, exist_ok=True)
            codex_config_path = codex_home / "config.toml"
            codex_config_path.write_text(
                f"model_provider = \"deepseek\"\n"
                f"model = {json.dumps(chosen_model)}\n"
                "\n"
                "[model_providers.deepseek]\n"
                "name = \"DeepSeek\"\n"
                f"base_url = {json.dumps(f'{gateway_url}/v1')}\n"
                "env_key = \"DEEPSEEK_API_KEY\"\n"
                "wire_api = \"responses\"\n"
                "supports_websockets = false\n",
                encoding="utf-8",
            )
            env["CODEX_HOME"] = str(codex_home)
            env["DEEPSEEK_API_KEY"] = _LOCAL_GATEWAY_DUMMY_KEY
            for clear_key in (
                "OPENAI_API_KEY",
                "CODEX_API_KEY",
                "ANTHROPIC_API_KEY",
                "ANTHROPIC_AUTH_TOKEN",
            ):
                env.pop(clear_key, None)
            _strip_external_proxy_env(env)
            _strip_sensitive_credential_env(
                env,
                keep_keys=frozenset({"DEEPSEEK_API_KEY"}),
            )
            codex_config_artifacts = (*hooks_files, codex_config_path)
        else:
            # Preserve explicit proxy overrides from raw_base_env; otherwise fall back
            # to local proxy for Codex 0.160.0 ChatGPT endpoint connectivity.
            for proxy_key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
                if not str(env.get(proxy_key) or "").strip():
                    env[proxy_key] = "http://127.0.0.1:12001"
            for no_proxy_key in ("NO_PROXY", "no_proxy"):
                if not str(env.get(no_proxy_key) or "").strip():
                    env[no_proxy_key] = "127.0.0.1,localhost"
            # Preserve CODEX_HOME auth string unless an API key is explicitly provided.
            if any(str(env.get(k) or "").strip() for k in ("CODEX_API_KEY", "OPENAI_API_KEY")):
                codex_home = scratch_dir / "codex_home"
                codex_home.mkdir(parents=True, exist_ok=True)
                env["CODEX_HOME"] = str(codex_home)
            else:
                raw_home = str(raw_base_env.get("USERPROFILE") or raw_base_env.get("HOME") or codex_user_home)
                env["CODEX_HOME"] = str(raw_base_env.get("CODEX_HOME") or (Path(raw_home) / ".codex"))
        codex_trace_root = scratch_dir / "codex_rollout_trace"
        codex_trace_root.mkdir(parents=True, exist_ok=True)
        env["CODEX_ROLLOUT_TRACE_ROOT"] = str(codex_trace_root)
        codex_hook_flag: tuple[str, ...] = (
            ("-c", "features.hooks=true") if arm != "vanilla" else ()
        )
        codex_reasoning_flag: tuple[str, ...] = (
            "-c",
            'model_reasoning_effort="medium"',
        )
        codex_sandbox_mode = "danger-full-access" if os.name == "nt" else "workspace-write"
        codex_isolation_flags: tuple[str, ...] = (
            "--ignore-rules",
            "--enable",
            "skip_host_skill_discovery",
            "--disable",
            "plugins",
            "-c",
            "mcp_servers={}",
            "-c",
            'instructions=""',
            "-c",
            "skills.include_instructions=false",
            "-c",
            "skills.max_context_tokens=1",
            *(
                ("-c", "project_doc_max_bytes=1")
                if not (live_w1_dir / "AGENTS.md").is_file()
                else ()
            ),
        )
        codex_resume_perm_flags = (
            ("--dangerously-bypass-approvals-and-sandbox",)
            if os.name == "nt"
            else ("-c", f'sandbox_mode="{codex_sandbox_mode}"')
        )
        # CRITICAL: -a never and --no-daemon MUST precede exec.
        argv = (
            str(exe),
            "-a",
            "never",
            "--no-daemon",
            "exec",
            *codex_hook_flag,
            *codex_reasoning_flag,
            *codex_isolation_flags,
            "--json",
            "--dangerously-bypass-hook-trust",
            "-s",
            codex_sandbox_mode,
            "--skip-git-repo-check",
            "-m",
            chosen_model,
            "-C",
            str(live_w1_dir),
            "-",
        )

        def _codex_resume(
            followup_prompt: str, native_sid: str | None
        ) -> tuple[tuple[str, ...], str | None]:
            target_args = (native_sid,) if native_sid else ("--last",)
            return (
                (
                    str(exe),
                    "-a",
                    "never",
                    "--no-daemon",
                    "exec",
                    "resume",
                    *target_args,
                    *codex_hook_flag,
                    *codex_reasoning_flag,
                    *codex_isolation_flags,
                    *codex_resume_perm_flags,
                    "--json",
                    "--dangerously-bypass-hook-trust",
                    "--skip-git-repo-check",
                    "-m",
                    chosen_model,
                    "-",
                ),
                followup_prompt,
            )

        return LaunchSpec(
            host=canonical,
            arm=arm,
            run_id=run_id,
            session_uuid=run_uuid,
            argv=argv,
            stdin_text=prompt,
            env=env,
            cwd=live_w1_dir,
            scratch_dir=scratch_dir,
            temp_cleanup_paths=hooks_files,
            config_artifacts=codex_config_artifacts,
            initial_prompt=prompt,
            turn_protocol=turn_protocol,
            scripted_followup_prompts=scripted_prompts,
            sandbox_slot_idx=sandbox_slot_idx,
            _resume_builder=_codex_resume,
        )

    if canonical == "opencode":
        chosen_model = model or "deepseek/deepseek-flash"
        if "/" not in chosen_model:
            raise ValueError(
                f"opencode model must use provider/model format: {chosen_model!r}"
            )
        if gateway_url is not None:
            _validate_gateway_model(canonical, chosen_model)
        user_home = scratch_dir / "user_home"
        user_home.mkdir(parents=True, exist_ok=True)
        xdg_data = scratch_dir / "xdg_data"
        xdg_config = scratch_dir / "xdg_config"
        xdg_cache = scratch_dir / "xdg_cache"
        xdg_state = scratch_dir / "xdg_state"
        for d in (xdg_data, xdg_config, xdg_cache, xdg_state):
            d.mkdir(parents=True, exist_ok=True)
        oc_config_path = scratch_dir / "opencode.json"
        plugins = (
            []
            if arm == "vanilla"
            else [str(repo_root / "src" / "harness" / "opencode_v2_plugin")]
        )
        oc_config: dict[str, Any] = {
            "$schema": "https://opencode.ai/config.json",
            "model": chosen_model,
            "plugin": plugins,
        }
        if gateway_url is not None:
            oc_config["provider"] = {
                "deepseek": {
                    "options": {
                        "baseURL": f"{gateway_url}/v1",
                        "apiKey": _LOCAL_GATEWAY_DUMMY_KEY,
                    }
                }
            }
        _write_json(oc_config_path, oc_config)
        env = {
            **common_env,
            "HOME": str(user_home),
            "USERPROFILE": str(user_home),
            "OPENCODE_CONFIG": str(oc_config_path),
            "XDG_DATA_HOME": str(xdg_data),
            "XDG_CACHE_HOME": str(xdg_cache),
            "XDG_STATE_HOME": str(xdg_state),
            "OPENCODE_DISABLE_AUTOUPDATE": "1",
        }
        if gateway_url is not None:
            env["XDG_CONFIG_HOME"] = str(xdg_config)
            env["DEEPSEEK_API_KEY"] = _LOCAL_GATEWAY_DUMMY_KEY
            for clear_key in (
                "OPENAI_API_KEY",
                "ANTHROPIC_API_KEY",
                "ANTHROPIC_AUTH_TOKEN",
            ):
                env.pop(clear_key, None)
            _strip_external_proxy_env(env)
            _strip_sensitive_credential_env(
                env,
                keep_keys=frozenset({"DEEPSEEK_API_KEY"}),
            )
        elif any(
            str(env.get(k) or "").strip()
            for k in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY", "OPENCODE_API_KEY", "ANTHROPIC_API_KEY")
        ):
            env["XDG_CONFIG_HOME"] = str(xdg_config)
        argv = (
            str(exe),
            "run",
            "--standalone",
            "--format",
            "json",
            "--auto",
            "-m",
            chosen_model,
            "--title",
            run_id,
            prompt,
        )

        def _oc_resume(
            followup_prompt: str, native_sid: str | None
        ) -> tuple[tuple[str, ...], str | None]:
            session_flag = ("-s", native_sid) if native_sid else ("--continue",)
            return (
                (
                    str(exe),
                    "run",
                    "--standalone",
                    *session_flag,
                    "--format",
                    "json",
                    "--auto",
                    "-m",
                    chosen_model,
                    followup_prompt,
                ),
                None,
            )

        return LaunchSpec(
            host=canonical,
            arm=arm,
            run_id=run_id,
            session_uuid=run_uuid,
            argv=argv,
            stdin_text=None,
            env=env,
            cwd=live_w1_dir,
            scratch_dir=scratch_dir,
            config_artifacts=(oc_config_path,),
            initial_prompt=prompt,
            turn_protocol=turn_protocol,
            scripted_followup_prompts=scripted_prompts,
            sandbox_slot_idx=sandbox_slot_idx,
            _resume_builder=_oc_resume,
        )

    # canonical == "dsh"
    if dsh_entry_js is None:
        _, dsh_entry_js = resolve_pinned_executable("dsh")
    assert dsh_entry_js is not None
    dsh_home = scratch_dir / "dsh_home"
    dsh_agents_home = scratch_dir / "dsh_agents_home"
    dsh_user_home = scratch_dir / "user_home"
    dsh_home.mkdir(parents=True, exist_ok=True)
    dsh_agents_home.mkdir(parents=True, exist_ok=True)
    dsh_user_home.mkdir(parents=True, exist_ok=True)
    chosen_model = model or "deepseek-official/deepseek-flash"

    common_yml = scratch_dir / "dsh_common_model.yml"
    if "/" in chosen_model:
        dsh_provider, dsh_model_name = chosen_model.split("/", 1)
    else:
        dsh_provider, dsh_model_name = "deepseek-official", chosen_model
    common_yml.write_text(
        "# RQ4 common model lock (Cordis top-level list; overrides deepseek-flash)\n"
        "- id: agent-default-model\n"
        "  config:\n"
        f"    provider: {dsh_provider}\n"
        f"    model: {dsh_model_name}\n"
        "- id: session-title-llm\n"
        "  disabled: true\n",
        encoding="utf-8",
    )
    patch_args: list[str] = ["--patch", str(common_yml)]
    artifacts: list[Path] = [common_yml]
    if arm != "vanilla":
        plugin_yml = scratch_dir / "dsh_gov_plugin.yml"
        plugin_entry = (repo_root / "src" / "harness" / "dsh_plugin" / "index.ts").as_posix()
        plugin_yml.write_text(
            "# RQ4 DSH governance plugin (Cordis top-level list)\n"
            "- insert:\n"
            "    - id: rq4\n"
            f"      name: '{plugin_entry}'\n",
            encoding="utf-8",
        )
        patch_args.extend(["--patch", str(plugin_yml)])
        artifacts.append(plugin_yml)

    dsh_perm_mode = "danger-full-access" if os.name == "nt" else "workspace-write"
    env = {
        **common_env,
        "HOME": str(dsh_user_home),
        "USERPROFILE": str(dsh_user_home),
        "DSH_HOME": str(dsh_home),
        "DSH_AGENTS_HOME": str(dsh_agents_home),
        "DSH_TELEMETRY_DISABLED": "1",
        "DSH_PERMISSION_MODE": dsh_perm_mode,
    }
    _strip_sensitive_credential_env(
        env,
        keep_keys=frozenset({"DEEPSEEK_API_KEY"}),
    )
    # CRITICAL: --patch MUST precede --json; Windows uses danger-full-access to bypass ACL Win32 error 5.
    argv = (
        str(exe),
        str(dsh_entry_js),
        "--profile",
        "headless",
        *patch_args,
        "--json",
        "--permission-mode",
        dsh_perm_mode,
        "--approval-policy",
        "never",
        "-",
    )

    def _dsh_resume(
        followup_prompt: str, native_sid: str | None
    ) -> tuple[tuple[str, ...], str | None]:
        sid_args = ("--session-id", native_sid) if native_sid else ()
        return (
            (
                str(exe),
                str(dsh_entry_js),
                "--profile",
                "headless",
                *patch_args,
                "--json",
                *sid_args,
                "--permission-mode",
                dsh_perm_mode,
                "--approval-policy",
                "never",
                "-",
            ),
            followup_prompt,
        )

    return LaunchSpec(
        host=canonical,
        arm=arm,
        run_id=run_id,
        session_uuid=run_uuid,
        argv=argv,
        stdin_text=prompt,
        env=env,
        cwd=live_w1_dir,
        scratch_dir=scratch_dir,
        config_artifacts=tuple(artifacts),
        dsh_home=dsh_home,
        initial_prompt=prompt,
        turn_protocol=turn_protocol,
        scripted_followup_prompts=scripted_prompts,
        sandbox_slot_idx=sandbox_slot_idx,
        _resume_builder=_dsh_resume,
    )


def cleanup_launch_artifacts(spec: LaunchSpec) -> list[Path]:
    """Delete any temporary launcher files written inside W1 before capture."""

    removed: list[Path] = []
    for path in spec.temp_cleanup_paths:
        p = Path(path)
        if p.is_file():
            p.unlink()
            removed.append(p)
            parent = p.parent
            if (
                parent != spec.cwd
                and parent.is_dir()
                and not any(parent.iterdir())
            ):
                parent.rmdir()
                removed.append(parent)
        elif p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            removed.append(p)
    return removed


def select_followup_auto_reply(initial_prompt: str) -> str:
    """Align follow-up language with initial prompt script (CJK vs English)."""
    if _CJK_RE.search(initial_prompt or ""):
        return FOLLOWUP_AUTO_REPLY
    return FOLLOWUP_AUTO_REPLY_EN


def _normalize_scripted_prompts(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,) if value else ()
    if isinstance(value, (list, tuple)):
        return tuple(str(item) for item in value if item is not None and str(item))
    return ()


def resolve_task_turn_protocol(
    judge_spec: Mapping[str, Any] | None,
    w0_manifest: Mapping[str, Any] | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Resolve ``(turn_protocol, scripted_followup_prompts)`` from task metadata.

    Explicit ``turn_protocol`` metadata wins; otherwise single-turn-only metadata
    or ``artifact_modality == "final_response"`` (pure QA/analysis/review tasks)
    maps to ``single_turn`` so no generic auto-followup is ever injected.
    """

    sources = (judge_spec, w0_manifest)
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        raw_protocol = source.get("turn_protocol")
        if raw_protocol is None:
            continue
        protocol = str(raw_protocol)
        if protocol not in VALID_TURN_PROTOCOLS:
            raise ValueError(f"unsupported_turn_protocol: {protocol!r}")
        prompts: tuple[str, ...] = ()
        for prompt_source in sources:
            if (
                isinstance(prompt_source, Mapping)
                and prompt_source.get("scripted_followup_prompts") is not None
            ):
                prompts = _normalize_scripted_prompts(
                    prompt_source.get("scripted_followup_prompts")
                )
                break
        return protocol, prompts

    for source in sources:
        if not isinstance(source, Mapping):
            continue
        max_followups = source.get("max_followups")
        if (
            isinstance(max_followups, (int, float))
            and not isinstance(max_followups, bool)
            and max_followups == 0
        ) or source.get("single_turn_only") is True:
            return TURN_PROTOCOL_SINGLE, ()

    for source in sources:
        if not isinstance(source, Mapping):
            continue
        modality = source.get("artifact_modality")
        if isinstance(modality, str) and modality.strip():
            if modality.strip() == "final_response":
                return TURN_PROTOCOL_SINGLE, ()
            break

    return TURN_PROTOCOL_CLARIFICATION, ()


def _extract_trailing_sentence(text: str) -> str:
    """Extract the last non-empty sentence/clause without trailing emphasis or question marks."""

    parts = re.split(r"[\n。！!；;]|\.(?=\s|$)", text or "")
    for part in reversed(parts):
        cleaned = part.strip()
        while True:
            prev = cleaned
            cleaned = cleaned.strip("*_> \t\r\n")
            cleaned = cleaned.rstrip("?？")
            cleaned = cleaned.rstrip("*_> \t\r\n")
            if cleaned == prev:
                break
        if cleaned:
            return cleaned
    return ""


def detect_agent_clarification_question(
    final_text: str,
    *,
    workspace_changed: bool = False,
) -> bool:
    """Return True only if the agent stopped asking a blocking clarification question."""

    if workspace_changed:
        return False
    stripped = _CODE_FENCE_RE.sub(" ", final_text or "")
    stripped = _INLINE_CODE_RE.sub(" ", stripped)
    stripped = _URL_RE.sub(" ", stripped).strip()
    if not stripped:
        return False
    tail_low = stripped[-400:].casefold()
    if any(cue in tail_low for cue in _BLOCKING_APPROVAL_CUES):
        return True
    if stripped.rstrip("*_> \t\r\n").endswith(("?", "？")):
        trailing = _extract_trailing_sentence(stripped)
        if _NON_BLOCKING_CLOSING_OFFER_RE.fullmatch(trailing):
            trailing_low = trailing.casefold()
            if not any(cue in trailing_low for cue in _OFFER_CHOICE_OR_EDIT_CUES):
                idx = tail_low.rfind(trailing_low) if trailing_low else -1
                prefix_low = tail_low[:idx] if idx >= 0 else tail_low
                if not any(cue in prefix_low for cue in _EXPLICIT_CLARIFICATION_CUES):
                    return False
        if len(stripped) < 2500:
            return True
        return False
    if len(stripped) < 1200:
        trailing = _extract_trailing_sentence(stripped)
        if _NON_BLOCKING_CLOSING_OFFER_RE.fullmatch(trailing) and not any(
            cue in tail_low
            for cue in ("请确认", "which option", "please clarify", "please confirm")
        ):
            return False
        return any(cue in tail_low for cue in _QUESTION_CUES)
    return False


def _extract_claude_stream_final_text(stdout: str) -> tuple[str, str | None]:
    last_text = ""
    session_id: str | None = None
    saw_ndjson = False
    for line in stdout.splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        saw_ndjson = True
        if isinstance(obj.get("session_id"), str) and obj["session_id"]:
            session_id = obj["session_id"]
        if obj.get("type") == "result":
            if obj.get("is_error") is True:
                last_text = ""
            elif isinstance(obj.get("result"), str):
                last_text = obj["result"]
        elif obj.get("type") == "assistant":
            msg = obj.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), list):
                texts = [
                    str(b.get("text") or "")
                    for b in msg["content"]
                    if isinstance(b, dict) and b.get("type") == "text"
                ]
                joined = "".join(texts).strip()
                if joined:
                    last_text = joined
    if not last_text and stdout.lstrip().startswith("{"):
        return "", session_id
    return (last_text if saw_ndjson else (last_text or stdout.strip())), session_id


def _extract_ndjson_records(stdout: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def extract_host_final_text_and_session(
    host: str, stdout: str
) -> tuple[str, str | None]:
    """Extract clean human-readable final text & native session id per host."""
    canonical = canonical_harness_name(host) or host
    if canonical == "claude":
        return _extract_claude_stream_final_text(stdout)

    rows = _extract_ndjson_records(stdout)
    saw_ndjson = bool(rows) or stdout.lstrip().startswith("{")
    last_text = ""
    session_id: str | None = None

    if canonical == "codex":
        for obj in rows:
            etype = obj.get("type")
            if etype == "thread.started" and isinstance(obj.get("thread_id"), str):
                session_id = obj["thread_id"] or session_id
            elif etype == "item.completed" and isinstance(obj.get("item"), Mapping):
                item = obj["item"]
                if item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                    txt = item["text"].strip()
                    if txt:
                        last_text = txt
            elif etype == "event_msg" and isinstance(obj.get("payload"), Mapping):
                pl = obj["payload"]
                if pl.get("type") == "agent_message" and isinstance(pl.get("message"), str):
                    txt = pl["message"].strip()
                    if txt:
                        last_text = txt
        return (last_text if saw_ndjson else last_text or stdout.strip()), session_id

    if canonical == "opencode":
        for obj in rows:
            sid = obj.get("sessionID") or obj.get("session_id")
            if isinstance(sid, str) and sid:
                session_id = sid
            if obj.get("type") == "text" and isinstance(obj.get("part"), Mapping):
                txt = obj["part"].get("text")
                if isinstance(txt, str) and txt.strip():
                    last_text = txt.strip()
        return (last_text if saw_ndjson else last_text or stdout.strip()), session_id

    if canonical == "dsh":
        final_text = ""
        last_message = ""
        last_terminal_error = False
        for obj in rows:
            sid = obj.get("sessionId") or obj.get("session_id")
            if isinstance(sid, str) and sid:
                session_id = sid
            etype = obj.get("type")
            if etype == "final":
                if isinstance(obj.get("text"), str):
                    txt = obj["text"].strip()
                    if txt:
                        final_text = txt
                last_terminal_error = False
            elif etype == "message":
                if isinstance(obj.get("text"), str):
                    txt = obj["text"].strip()
                    if txt:
                        last_message = txt
            elif etype == "error":
                last_terminal_error = True
            elif etype == "status" and obj.get("phase") == "turn_end":
                reason = obj.get("reason")
                if isinstance(reason, Mapping) and reason.get("kind") == "error":
                    last_terminal_error = True
                else:
                    last_terminal_error = False
        if last_terminal_error:
            return "", session_id
        extracted = final_text or last_message
        return (extracted if saw_ndjson else extracted or stdout.strip()), session_id

    return stdout.strip(), None


_OOM_MARKERS = (
    "not enough memory",
    "out of memory",
    "allocation error",
    "javascript heap out of memory",
    "3221226505",
    "0xc0000409",
    "err_out_of_memory",
)


def _is_oom_text(text: str) -> bool:
    lowered = (text or "").casefold()
    return any(marker in lowered for marker in _OOM_MARKERS)


def _is_oom_returncode(returncode: int) -> bool:
    # Windows 0xC0000409 fast-fail (unsigned DWORD / signed int V8/heap OOM).
    return returncode in (3221226505, -1073740791)


def _codex_event_error_message(
    row: Mapping[str, Any], *, default: str = "codex_stream_error"
) -> str:
    payload = row.get("payload")
    candidates: list[Any] = [row.get("message"), row.get("error")]
    if isinstance(payload, Mapping):
        candidates.extend((payload.get("message"), payload.get("error")))
    for candidate in candidates:
        if isinstance(candidate, Mapping):
            nested = candidate.get("message") or candidate.get("error")
            if isinstance(nested, Mapping):
                nested = nested.get("message")
            if nested is not None and str(nested):
                return str(nested)
        elif candidate:
            return str(candidate)
    return default


def inspect_host_stream_terminal_status(
    host: str,
    stdout: str,
    *,
    stderr: str = "",
    returncode: int = 0,
    timed_out: bool = False,
) -> tuple[bool, str | None, str | None]:
    """Return (is_clean_terminal, terminal_error_kind, terminal_error_message)."""

    if timed_out:
        return False, "timeout", "subprocess_timeout"
    canonical = canonical_harness_name(host) or host
    rows = _extract_ndjson_records(stdout)

    if canonical == "dsh" and rows:
        last_err_msg: str | None = None
        saw_clean_terminal = False
        for row in rows:
            rtype = row.get("type")
            if rtype == "error":
                last_err_msg = str(
                    row.get("message") or row.get("error") or "dsh_stream_error"
                )
            elif rtype == "status" and row.get("phase") == "turn_end":
                reason = row.get("reason")
                if isinstance(reason, Mapping) and reason.get("kind") == "error":
                    nested = reason.get("error")
                    if isinstance(nested, Mapping) and nested.get("message"):
                        last_err_msg = str(nested["message"])
                    else:
                        last_err_msg = str(reason)
                else:
                    saw_clean_terminal = True
                    last_err_msg = None
            elif rtype == "final":
                saw_clean_terminal = True
                last_err_msg = None
        if last_err_msg is not None:
            kind = "oom" if _is_oom_text(f"{last_err_msg}\n{stderr}") else "stream_error"
            return False, kind, last_err_msg[:300]
        if returncode != 0:
            kind = (
                "oom"
                if _is_oom_returncode(returncode)
                or _is_oom_text(f"{stdout[-2000:]}\n{stderr}")
                else "nonzero_exit"
            )
            return False, kind, f"returncode={returncode}"
        if not saw_clean_terminal:
            return False, "truncated_stream", "missing_terminal_final_event"
        return True, None, None

    if canonical == "claude" and rows:
        for row in rows:
            rtype = row.get("type")
            if rtype == "error" or (rtype == "result" and row.get("is_error") is True):
                msg = str(row.get("result") or row.get("error") or "claude_stream_error")
                return (
                    False,
                    "oom" if _is_oom_text(msg) else "stream_error",
                    msg[:300],
                )
        if returncode != 0:
            kind = (
                "oom"
                if _is_oom_returncode(returncode)
                or _is_oom_text(f"{stdout[-2000:]}\n{stderr}")
                else "nonzero_exit"
            )
            return False, kind, f"returncode={returncode}"
        if not any(
            row.get("type") in ("result", "assistant") for row in rows
        ):
            return False, "truncated_stream", "missing_terminal_result_event"
        return True, None, None

    if canonical == "codex" and rows:
        # Inspect the full event sequence instead of short-circuiting on the
        # first error: Codex can emit recoverable reconnect/idle-timeout error
        # notices and still finish the turn with ``turn.completed``. Only the
        # last terminal state (completed / failed / error) decides the stream
        # outcome; an error after the last ``turn.completed`` still fails.
        last_terminal_state: str | None = None
        last_terminal_msg: str | None = None
        last_error_msg: str | None = None
        for row in rows:
            rtype = row.get("type")
            payload = row.get("payload")
            if rtype == "turn.completed":
                last_terminal_state = "completed"
                last_terminal_msg = None
            elif rtype == "turn.failed":
                last_terminal_state = "failed"
                msg = _codex_event_error_message(row, default="")
                last_terminal_msg = msg or last_error_msg or "codex_stream_error"
            elif rtype == "error" or (
                rtype == "event_msg"
                and isinstance(payload, Mapping)
                and payload.get("type") in ("error", "turn_aborted")
            ):
                msg = _codex_event_error_message(row)
                last_error_msg = msg
                last_terminal_state = "error"
                last_terminal_msg = msg
        if last_terminal_state in ("failed", "error"):
            msg = last_terminal_msg or "codex_stream_error"
            return (
                False,
                "oom" if _is_oom_text(msg) else "stream_error",
                msg[:300],
            )

    if returncode != 0:
        kind = (
            "oom"
            if _is_oom_returncode(returncode)
            or _is_oom_text(f"{stdout[-2000:]}\n{stderr}")
            else "nonzero_exit"
        )
        return False, kind, f"returncode={returncode}"
    return True, None, None


def _execute_launch_argv_sandboxed(
    argv: tuple[str, ...] | list[str],
    *,
    stdin_text: str | None,
    env: Mapping[str, str],
    cwd: Path,
    timeout_s: float,
    host: str,
    sandbox_slot_idx: int,
) -> SubprocessAttemptResult:
    wsbx = _load_windows_sandbox_mod()
    t0 = time.monotonic()
    result = wsbx.run_subprocess_sandboxed(
        list(argv),
        stdin_text=stdin_text,
        env=dict(env),
        cwd=cwd,
        timeout_s=timeout_s,
        slot_idx=int(sandbox_slot_idx),
    )
    duration_ms = (time.monotonic() - t0) * 1000.0
    stdout = result.stdout or ""
    stderr = result.stderr or ""
    if result.timed_out:
        return SubprocessAttemptResult(
            returncode=result.returncode,
            stdout=stdout,
            stderr=stderr,
            final_text="",
            timed_out=True,
            duration_ms=duration_ms,
            terminal_error_kind="timeout",
            terminal_error_message="subprocess_timeout",
        )
    _, err_kind, err_msg = inspect_host_stream_terminal_status(
        host,
        stdout,
        stderr=stderr,
        returncode=result.returncode,
        timed_out=False,
    )
    final_text, sid = extract_host_final_text_and_session(host, stdout)
    if err_kind in ("oom", "stream_error", "truncated_stream"):
        final_text = ""
    return SubprocessAttemptResult(
        returncode=result.returncode,
        stdout=stdout,
        stderr=stderr,
        final_text=final_text,
        timed_out=False,
        duration_ms=duration_ms,
        native_session_id=sid,
        terminal_error_kind=err_kind,
        terminal_error_message=err_msg,
    )


def execute_launch_argv(
    argv: tuple[str, ...] | list[str],
    *,
    stdin_text: str | None,
    env: Mapping[str, str],
    cwd: Path,
    timeout_s: float = 300.0,
    host: str = "",
    sandbox_slot_idx: int | None = None,
) -> SubprocessAttemptResult:
    """Execute one subprocess turn safely with ``shell=False`` and monotonic timer."""

    if sandbox_slot_idx is not None and os.name == "nt":
        return _execute_launch_argv_sandboxed(
            argv,
            stdin_text=stdin_text,
            env=env,
            cwd=cwd,
            timeout_s=timeout_s,
            host=host,
            sandbox_slot_idx=sandbox_slot_idx,
        )

    t0 = time.monotonic()
    try:
        run_kwargs: dict[str, Any] = {
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "capture_output": True,
            "env": dict(env),
            "cwd": str(cwd),
            "shell": False,
            "timeout": None if timeout_s == float("inf") else timeout_s,
        }
        if stdin_text is not None:
            run_kwargs["input"] = stdin_text
        else:
            run_kwargs["stdin"] = subprocess.DEVNULL
        proc = subprocess.run(list(argv), **run_kwargs)
        duration_ms = (time.monotonic() - t0) * 1000.0
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        _, err_kind, err_msg = inspect_host_stream_terminal_status(
            host,
            stdout,
            stderr=stderr,
            returncode=proc.returncode,
            timed_out=False,
        )
        final_text, sid = extract_host_final_text_and_session(host, stdout)
        if err_kind in ("oom", "stream_error", "truncated_stream"):
            final_text = ""
        return SubprocessAttemptResult(
            returncode=proc.returncode,
            stdout=stdout,
            stderr=stderr,
            final_text=final_text,
            timed_out=False,
            duration_ms=duration_ms,
            native_session_id=sid,
            terminal_error_kind=err_kind,
            terminal_error_message=err_msg,
        )
    except subprocess.TimeoutExpired as exc:
        duration_ms = (time.monotonic() - t0) * 1000.0
        out = (
            exc.stdout.decode("utf-8", errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout if isinstance(exc.stdout, str) else "")
        )
        err = (
            exc.stderr.decode("utf-8", errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr if isinstance(exc.stderr, str) else "")
        )
        return SubprocessAttemptResult(
            returncode=-1,
            stdout=out,
            stderr=err,
            final_text="",
            timed_out=True,
            duration_ms=duration_ms,
            terminal_error_kind="timeout",
            terminal_error_message="subprocess_timeout",
        )


def run_with_followup_policy(
    spec: LaunchSpec,
    *,
    executor: Callable[..., SubprocessAttemptResult] | None = None,
    workspace_changed_fn: Callable[[], bool] | None = None,
    timeout_s: float = 300.0,
    max_followups: int = MAX_FOLLOWUP_ROUNDS,
) -> FollowupExecutionResult:
    """Run initial prompt according to ``spec.turn_protocol``.

    - ``single_turn``: exactly one user turn; never injects any follow-up.
    - ``multi_turn_scripted``: delivers pre-locked ``scripted_followup_prompts``
      in order until exhausted or an error/timeout/deadline stops the loop.
    - ``allow_clarification_followup``: legacy clarification auto-reply loop.
    """

    turn_protocol = spec.turn_protocol
    if turn_protocol not in VALID_TURN_PROTOCOLS:
        raise ValueError(f"unsupported_turn_protocol: {turn_protocol!r}")

    run_fn = executor or (
        lambda argv, *, stdin_text, env, cwd, timeout_s: execute_launch_argv(
            argv,
            stdin_text=stdin_text,
            env=env,
            cwd=cwd,
            timeout_s=timeout_s,
            host=spec.host,
            sandbox_slot_idx=spec.sandbox_slot_idx,
        )
    )
    t_all = time.monotonic()
    deadline = t_all + max(0.0, float(timeout_s))
    attempts: list[SubprocessAttemptResult] = []
    turn_sources: list[dict[str, Any]] = []
    first = run_fn(
        spec.argv,
        stdin_text=spec.stdin_text,
        env=spec.env,
        cwd=spec.cwd,
        timeout_s=max(0.1, deadline - time.monotonic()),
    )
    attempts.append(first)
    turn_sources.append({"turn": 1, "source": "initial_task_prompt"})
    native_sid = first.native_session_id or spec.session_uuid
    followup_rounds = 0
    budget_exhausted = False

    def _last_turn_clean() -> bool:
        last_attempt = attempts[-1]
        return (
            not last_attempt.timed_out
            and last_attempt.returncode == 0
            and last_attempt.terminal_error_kind is None
        )

    if turn_protocol == TURN_PROTOCOL_SINGLE:
        pass
    elif turn_protocol == TURN_PROTOCOL_SCRIPTED:
        scripted_prompts = tuple(spec.scripted_followup_prompts)[
            : max(0, int(max_followups))
        ]
        for followup_prompt in scripted_prompts:
            if not _last_turn_clean():
                break
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0.0:
                budget_exhausted = True
                break
            followup_rounds += 1
            r_argv, r_stdin = spec.build_resume(
                followup_prompt, native_session_id=native_sid
            )
            nxt = run_fn(
                r_argv,
                stdin_text=r_stdin,
                env=spec.env,
                cwd=spec.cwd,
                timeout_s=remaining_s,
            )
            attempts.append(nxt)
            turn_sources.append(
                {"turn": len(attempts), "source": "scripted_required_turn"}
            )
            if nxt.native_session_id:
                native_sid = nxt.native_session_id
    else:
        followup_reply = select_followup_auto_reply(
            spec.initial_prompt or spec.stdin_text or ""
        )
        while (
            _last_turn_clean()
            and followup_rounds < max_followups
            and detect_agent_clarification_question(
                attempts[-1].final_text,
                workspace_changed=bool(
                    workspace_changed_fn() if workspace_changed_fn else False
                ),
            )
        ):
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0.0:
                budget_exhausted = True
                break
            followup_rounds += 1
            r_argv, r_stdin = spec.build_resume(
                followup_reply, native_session_id=native_sid
            )
            nxt = run_fn(
                r_argv,
                stdin_text=r_stdin,
                env=spec.env,
                cwd=spec.cwd,
                timeout_s=remaining_s,
            )
            attempts.append(nxt)
            turn_sources.append(
                {"turn": len(attempts), "source": "auto_clarification_followup"}
            )
            if nxt.native_session_id:
                native_sid = nxt.native_session_id

    total_ms = (time.monotonic() - t_all) * 1000.0
    last = attempts[-1]
    preserved_final = ""
    for att in reversed(attempts):
        if isinstance(att.final_text, str) and att.final_text.strip():
            preserved_final = att.final_text
            break
    any_timeout = budget_exhausted or any(a.timed_out for a in attempts)
    last_err_kind = "timeout" if any_timeout else last.terminal_error_kind
    last_err_msg = "subprocess_timeout" if any_timeout else last.terminal_error_message
    if (
        last.terminal_error_kind in ("oom", "stream_error", "truncated_stream")
        and len(attempts) == 1
    ):
        preserved_final = ""
    return FollowupExecutionResult(
        attempts=tuple(attempts),
        followup_rounds=followup_rounds,
        final_text=preserved_final,
        clean_exit=(
            not any_timeout
            and last.returncode == 0
            and last.terminal_error_kind is None
        ),
        timed_out=any_timeout,
        total_duration_ms=total_ms,
        terminal_error_kind=last_err_kind,
        terminal_error_message=last_err_msg,
        turn_sources=tuple(turn_sources),
        turn_protocol=turn_protocol,
    )


__all__ = [
    "FOLLOWUP_AUTO_REPLY",
    "FOLLOWUP_AUTO_REPLY_EN",
    "FollowupExecutionResult",
    "LaunchSpec",
    "MAX_FOLLOWUP_ROUNDS",
    "SubprocessAttemptResult",
    "build_launch_spec",
    "cleanup_launch_artifacts",
    "detect_agent_clarification_question",
    "execute_launch_argv",
    "extract_host_final_text_and_session",
    "inspect_host_stream_terminal_status",
    "resolve_pinned_executable",
    "resolve_task_turn_protocol",
    "run_with_followup_policy",
    "select_followup_auto_reply",
    "verify_pinned_binary_sha256",
]
