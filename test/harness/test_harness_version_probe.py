"""T8-04R: the launcher-selected installed harness version probe.

Every case is offline.  ``subprocess.run`` is replaced by a local fake that
records the exact invocation and returns a synthetic ``CompletedProcess``; no
real program is launched, no network client is used and no harness session is
opened.  The probe is independent of the runner: it turns one already-selected
absolute executable into one small immutable result, and the runner must call
it with that executable rather than trust a caller-authored version mapping.
"""

from __future__ import annotations

import ast
import inspect
import math
import subprocess
from dataclasses import FrozenInstanceError, fields
from pathlib import Path

import pytest

from src.engine.agent_adapters.harness_identity import LOCKED_HARNESS_VERSIONS
from src.harness import harness_version_probe as probe_module
from src.harness.harness_version_probe import (
    DEFAULT_TIMEOUT_SECONDS,
    HarnessVersionEvidence,
    HarnessVersionProbeError,
    probe_harness_version,
)


class _Run:
    """A synthetic ``subprocess.run`` that never executes a real program."""

    def __init__(
        self,
        stdout: str | bytes | None = "",
        *,
        stderr: str | bytes | None = "",
        returncode: int = 0,
        raises: BaseException | None = None,
    ) -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode
        self.raises = raises
        self.calls: list[tuple[list[str], dict[str, object]]] = []

    def __call__(
        self, argv: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess:
        self.calls.append((list(argv), dict(kwargs)))
        if self.raises is not None:
            raise self.raises
        return subprocess.CompletedProcess(
            args=argv,
            returncode=self.returncode,
            stdout=self.stdout,
            stderr=self.stderr,
        )


def _exe(tmp_path: Path, name: str = "harness.exe") -> Path:
    """A real file is needed only to pass path validation; it is never run."""

    path = tmp_path / name
    path.write_bytes(b"")
    return path


def _patch(monkeypatch: pytest.MonkeyPatch, run: _Run) -> _Run:
    monkeypatch.setattr(probe_module.subprocess, "run", run)
    return run


@pytest.mark.parametrize(
    ("host", "stdout", "canonical", "locked"),
    [
        # Claude prints its documented display name; the lock stores the
        # Windows PE ProductVersion, whose only difference is the zero revision.
        ("claude", "2.1.335 (Claude Code)\n", "claude", "2.1.335.0"),
        ("claude_code", "2.1.335 (Claude Code)\r\n", "claude", "2.1.335.0"),
        # Codex prints the native ``codex-cli`` name and one locked build.
        ("codex", "codex-cli 0.160.0\n", "codex", "0.160.0"),
        ("codex", "codex-cli 0.171.0\r\n", "codex", "0.171.0"),
        # OpenCode prints ``opencode v<version>`` (or bare version); DSH prints bare.
        ("opencode", "opencode v2.1.2\n", "opencode", "2.1.2"),
        ("opencode", "2.1.2\n", "opencode", "2.1.2"),
        ("dsh", "0.2.3-alpha.3\n", "dsh", "0.2.3-alpha.3"),
    ],
)
def test_accepts_only_authoritative_locked_shapes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    host: str,
    stdout: str,
    canonical: str,
    locked: str,
) -> None:
    run = _patch(monkeypatch, _Run(stdout))
    exe = _exe(tmp_path)

    evidence = probe_harness_version(host, exe, timeout_seconds=2.5)

    assert isinstance(evidence, HarnessVersionEvidence)
    assert evidence.host == canonical
    assert evidence.version == locked
    assert evidence.executable == str(exe)
    assert locked in LOCKED_HARNESS_VERSIONS[canonical]
    # The result is produced by exactly one real probe attempt.
    assert len(run.calls) == 1


def test_claude_display_version_is_the_locked_pe_product_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # ``claude --version`` prints the three-part display form; the Windows PE
    # ProductVersion is the four-part form with the revision zero.  The single
    # lock table stores the PE form, so the probe adds exactly that trailing
    # zero from the documented display-name rule.
    _patch(monkeypatch, _Run("2.1.335 (Claude Code)\n"))

    evidence = probe_harness_version("claude", _exe(tmp_path))

    assert evidence.version == "2.1.335.0"
    assert evidence.version in LOCKED_HARNESS_VERSIONS["claude"]


def test_invocation_is_one_fixed_absolute_version_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _patch(monkeypatch, _Run("2.1.2\n"))
    exe = _exe(tmp_path)

    probe_harness_version("opencode", exe, timeout_seconds=1.25)

    assert len(run.calls) == 1
    argv, kwargs = run.calls[0]
    assert argv == [str(exe), "--version"]
    assert kwargs == {
        "shell": False,
        "cwd": str(exe.parent),
        "stdin": subprocess.DEVNULL,
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": 1.25,
        "check": False,
    }


def test_default_timeout_is_finite_and_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert math.isfinite(DEFAULT_TIMEOUT_SECONDS)
    assert DEFAULT_TIMEOUT_SECONDS > 0
    run = _patch(monkeypatch, _Run("2.1.2\n"))

    probe_harness_version("opencode", _exe(tmp_path))

    assert run.calls[0][1]["timeout"] == DEFAULT_TIMEOUT_SECONDS


def test_working_directory_is_the_executable_parent_not_caller_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install = tmp_path / "install"
    install.mkdir()
    exe = install / "tool.exe"
    exe.write_bytes(b"")
    caller_cwd = tmp_path / "caller-cwd"
    caller_cwd.mkdir()
    monkeypatch.chdir(caller_cwd)
    run = _patch(monkeypatch, _Run("2.1.2\n"))

    probe_harness_version("opencode", exe)

    assert run.calls[0][1]["cwd"] == str(install)


def test_timeout_is_a_hard_failure_without_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _patch(
        monkeypatch,
        _Run(raises=subprocess.TimeoutExpired(["harness"], 1.0)),
    )

    with pytest.raises(HarnessVersionProbeError) as caught:
        probe_harness_version("claude", _exe(tmp_path), timeout_seconds=1.0)

    assert caught.value.code == "probe_timeout"
    assert len(run.calls) == 1


def test_launch_oserror_is_a_probe_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch(monkeypatch, _Run(raises=OSError("not available")))

    with pytest.raises(HarnessVersionProbeError) as caught:
        probe_harness_version("codex", _exe(tmp_path))

    assert caught.value.code == "probe_unavailable"


@pytest.mark.parametrize("returncode", [1, 2, -1])
def test_nonzero_exit_code_fails_even_with_valid_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    returncode: int,
) -> None:
    _patch(monkeypatch, _Run("2.1.2\n", returncode=returncode))

    with pytest.raises(HarnessVersionProbeError) as caught:
        probe_harness_version("opencode", _exe(tmp_path))

    assert caught.value.code == "probe_exit_code"


INVALID_OUTPUTS = [
    # Empty and multiline output cannot name one build.
    ("claude", ""),
    ("claude", "\n"),
    ("claude", "2.1.335 (Claude Code)\nextra"),
    ("claude", "2.1.335 (Claude Code)\n2.1.335 (Claude Code)"),
    # Claude: only the documented display-name form is authoritative.
    ("claude", "2.1.335"),
    ("claude", "2.1.335.0 (Claude Code)"),
    ("claude", "2.1.336 (Claude Code)"),
    ("claude", "2.1.335 (claude code)"),
    ("claude", "Claude Code 2.1.335"),
    ("claude", "v2.1.335 (Claude Code)"),
    # Codex: exact ``codex-cli`` spelling and a locked build only.
    ("codex", "codex-cli 0.172.0"),
    ("codex", "0.160.0"),
    ("codex", "codex 0.160.0"),
    ("codex", "codex-cli 0.160"),
    ("codex", "codex-cli 0.160.0 extra"),
    ("codex", "Codex-cli 0.160.0"),
    # OpenCode: the bare lock only.  The adapter HOST label is not proof
    # that the native CLI prints it, so a host prefix is rejected.
    ("opencode", "opencode 2.1.2"),
    ("opencode", "2.1.20"),
    ("opencode", "opencode 2.1.20"),
    ("opencode", "OpenCode 2.1.2"),
    ("opencode", "opencode/2.1.2"),
    ("opencode", "v2.1.2"),
    ("opencode", "opencode: 2.1.2"),
    # DSH: the bare lock only, and the alpha suffix is not a numeric prefix.
    ("dsh", "dsh 0.2.3-alpha.3"),
    ("dsh", "0.2.3-alpha.30"),
    ("dsh", "dsh 0.2.3-alpha.30"),
    ("dsh", "DSH 0.2.3-alpha.3"),
    ("dsh", "0.2.3-alpha.3 extra"),
    ("dsh", "0.2.3-alpha.3\n0.2.3-alpha.3"),
]


@pytest.mark.parametrize(("host", "stdout"), INVALID_OUTPUTS)
def test_unknown_ambiguous_or_unlocked_output_fails_without_guessing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    host: str,
    stdout: str,
) -> None:
    run = _patch(monkeypatch, _Run(stdout))

    with pytest.raises(HarnessVersionProbeError) as caught:
        probe_harness_version(host, _exe(tmp_path))

    assert caught.value.code == "unparsable_output"
    # One attempt, no retry and no fallback to a different shape.
    assert len(run.calls) == 1


def test_stderr_is_not_accepted_as_a_version_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch(monkeypatch, _Run("", stderr="2.1.2\n"))

    with pytest.raises(HarnessVersionProbeError) as caught:
        probe_harness_version("opencode", _exe(tmp_path))

    assert caught.value.code == "unparsable_output"


def test_non_text_stdout_is_not_decoded_by_guess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch(monkeypatch, _Run(b"2.1.2\n"))

    with pytest.raises(HarnessVersionProbeError) as caught:
        probe_harness_version("opencode", _exe(tmp_path))

    assert caught.value.code == "unparsable_output"


def test_error_detail_never_repeats_external_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel = "unlocked-build-sentinel-" + ("z" * 200)
    _patch(monkeypatch, _Run(sentinel))

    with pytest.raises(HarnessVersionProbeError) as caught:
        probe_harness_version("claude", _exe(tmp_path))

    message = str(caught.value)
    assert sentinel not in message
    assert "zzzz" not in message


@pytest.mark.parametrize(
    "executable",
    [
        "harness.exe",
        "./harness.exe",
        "bin/harness.exe",
        "",
        "   ",
        b"C:\\harness.exe",
        None,
        7,
        "//server/share/harness.exe",
        "\\\\server\\share\\harness.exe",
    ],
)
def test_non_absolute_local_or_non_file_path_is_rejected_before_any_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    executable: object,
) -> None:
    run = _patch(monkeypatch, _Run("2.1.2\n"))

    with pytest.raises(HarnessVersionProbeError) as caught:
        probe_harness_version("opencode", executable)  # type: ignore[arg-type]

    assert caught.value.code == "invalid_executable"
    assert run.calls == []


@pytest.mark.parametrize(
    "name",
    [
        "harness.bat",
        "harness.cmd",
        "HARNESS.BAT",
        "cmd.exe",
        "powershell.exe",
        "pwsh.exe",
    ],
)
def test_windows_shell_and_batch_templates_are_rejected_before_any_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    # On Windows a batch file can be routed through the system shell even with
    # ``shell=False``; the probe refuses that template rather than run it.
    run = _patch(monkeypatch, _Run("2.1.2\n"))

    with pytest.raises(HarnessVersionProbeError) as caught:
        probe_harness_version("opencode", _exe(tmp_path, name))

    assert caught.value.code == "invalid_executable"
    assert run.calls == []


def test_missing_and_directory_paths_are_rejected_before_any_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _patch(monkeypatch, _Run("2.1.2\n"))
    missing = tmp_path / "missing" / "harness.exe"

    with pytest.raises(HarnessVersionProbeError):
        probe_harness_version("opencode", missing)
    with pytest.raises(HarnessVersionProbeError):
        probe_harness_version("opencode", tmp_path)

    assert run.calls == []


@pytest.mark.parametrize(
    "host", ["", "unknown", "Claude", "codex-cli", "opencode ", None, 1]
)
def test_unknown_host_is_rejected_before_any_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    host: object,
) -> None:
    run = _patch(monkeypatch, _Run("2.1.2\n"))

    with pytest.raises(HarnessVersionProbeError) as caught:
        probe_harness_version(host, _exe(tmp_path))  # type: ignore[arg-type]

    assert caught.value.code == "invalid_host"
    assert run.calls == []


@pytest.mark.parametrize(
    "timeout",
    [0, -1, -0.5, math.inf, -math.inf, math.nan, True, "5", None],
)
def test_non_finite_or_non_positive_timeout_is_rejected_before_any_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    timeout: object,
) -> None:
    run = _patch(monkeypatch, _Run("2.1.2\n"))

    with pytest.raises(HarnessVersionProbeError) as caught:
        probe_harness_version(
            "opencode", _exe(tmp_path), timeout_seconds=timeout  # type: ignore[arg-type]
        )

    assert caught.value.code == "invalid_timeout"
    assert run.calls == []


def test_result_is_a_small_frozen_record_not_a_token() -> None:
    # A Python object cannot prove that a process ran.  The result is a plain
    # immutable record of one call; the runner must invoke the probe itself.
    assert not hasattr(probe_module, "_PROBE_TOKEN")
    assert [field.name for field in fields(HarnessVersionEvidence)] == [
        "host",
        "version",
        "executable",
    ]

    result = HarnessVersionEvidence(
        host="claude",
        version="2.1.335.0",
        executable="C:\\claude.exe",
    )
    assert (
        result.host,
        result.version,
        result.executable,
    ) == ("claude", "2.1.335.0", "C:\\claude.exe")

    with pytest.raises(FrozenInstanceError):
        result.version = "0.160.0"  # type: ignore[misc]


def test_result_exposes_no_duplicate_mapping_interface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch(monkeypatch, _Run("codex-cli 0.171.0\n"))
    result = probe_harness_version("codex", _exe(tmp_path))

    assert not hasattr(result, "observed_versions")
    assert not hasattr(result, "as_observed_versions")


def test_module_exposes_one_probe_error_type() -> None:
    assert issubclass(HarnessVersionProbeError, RuntimeError)
    assert not hasattr(probe_module, "HarnessVersionProbeInputError")


def test_probe_entry_has_no_version_or_observed_versions_parameter() -> None:
    parameters = inspect.signature(probe_harness_version).parameters

    assert tuple(parameters) == ("host", "executable", "timeout_seconds")
    assert parameters["timeout_seconds"].kind is inspect.Parameter.KEYWORD_ONLY


def test_probe_entry_rejects_caller_supplied_version_evidence(
    tmp_path: Path,
) -> None:
    with pytest.raises(TypeError):
        probe_harness_version(
            "claude",
            _exe(tmp_path),
            observed_versions={"claude": "2.1.335.0"},
        )  # type: ignore[call-arg]


def test_runner_block_calls_the_probe_with_the_selected_executable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A real runner owns the host/executable selection and calls the probe
    # itself; it does not pass a caller-authored version or evidence object.
    run = _patch(monkeypatch, _Run("codex-cli 0.171.0\n"))
    exe = _exe(tmp_path)

    def runner_block(host: str, executable: Path) -> HarnessVersionEvidence:
        return probe_harness_version(host, executable)

    result = runner_block("codex", exe)

    assert (result.host, result.version) == ("codex", "0.171.0")
    assert [call[0] for call in run.calls] == [[str(exe), "--version"]]


def test_exact_harness_locks_are_not_changed() -> None:
    assert {
        name: set(versions) for name, versions in LOCKED_HARNESS_VERSIONS.items()
    } == {
        "claude": {"2.1.335.0"},
        "codex": {"0.160.0", "0.171.0"},
        "opencode": {"2.1.2"},
        "dsh": {"0.2.3-alpha.3"},
    }


def test_output_matching_uses_the_single_harness_identity_table() -> None:
    # The module must not keep a second copy of any locked version literal.
    source = _module_source()
    locked_literals = {
        version
        for versions in LOCKED_HARNESS_VERSIONS.values()
        for version in versions
    }

    for locked in locked_literals:
        assert locked not in source


def _module_source() -> str:
    return Path(probe_module.__file__).read_text(encoding="utf-8")


def _module_tree() -> ast.Module:
    return ast.parse(_module_source())


def test_probe_module_does_not_import_the_runner() -> None:
    source = _module_source()

    assert "rq4_native_runner" not in source
    assert "serve_rq4_run" not in source


def test_probe_imports_no_network_or_process_control_modules() -> None:
    imported: set[str] = set()
    for node in ast.walk(_module_tree()):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    assert imported.isdisjoint(
        {
            "socket",
            "urllib",
            "http",
            "httpx",
            "requests",
            "psutil",
            "shutil",
            "signal",
        }
    )


def test_probe_never_uses_shell_rm_or_process_control_calls() -> None:
    source = _module_source()
    forbidden_attributes = {
        "remove",
        "unlink",
        "rmtree",
        "kill",
        "terminate",
        "Popen",
        "system",
        "popen",
    }
    used = {
        node.attr
        for node in ast.walk(_module_tree())
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attributes
    }

    assert "shell=True" not in source
    assert "rm -" not in source
    assert used == set()


def test_probe_does_not_search_paths_install_or_read_user_dirs() -> None:
    source = _module_source()

    for token in (
        "shutil",
        "which(",
        "expanduser",
        "Path.home",
        "os.environ",
        "http://",
        "https://",
        "pip install",
        "npm install",
    ):
        assert token not in source


def _runner_binding(tmp_path: Path, host: str, version: str):
    from src.engine.agent_adapters.native_session import Binding
    from src.engine.detection.redundancy.online_policy import AblationArm
    from src.engine.detection.redundancy.online_runtime import POLICY_REVISION
    from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger

    return Binding(
        scope=(host, "run-1", f"sess-{host}", "actor-1", 0),
        version=version,
        arm=AblationArm.VANILLA,
        revision=POLICY_REVISION,
        ledger=TrajectoryLedger(task_id="t", harness=host, model_id="m"),
        audit_path=tmp_path / f"{host}-audit.jsonl",
        semantic=None,
        capabilities=frozenset({"pre_tool_deny"}),
        path_platform="windows",
    )


def _session_key(binding):
    from src.harness.receipt_store import SessionKey

    host, run_id, session_id, actor, generation = binding.scope
    return SessionKey(
        host=host,
        run_id=run_id,
        session_id=session_id,
        actor=actor,
        generation=generation,
        arm=binding.arm.value,
        revision=binding.revision,
        version=binding.version,
    )


def test_serve_rq4_run_rejects_codex_0171_by_default(tmp_path: Path) -> None:
    from src.harness.native_session import run_for, stop_run
    from src.harness.rq4_native_runner import serve_rq4_run

    binding = _runner_binding(tmp_path, "codex", "0.171.0")
    key = _session_key(binding)

    with pytest.raises(ValueError, match="observed_version_unsupported"):
        serve_rq4_run(
            tmp_path / "strict",
            {key: binding},
            observed_versions={"codex": "0.171.0"},
        )
    assert run_for(tmp_path / "strict") is None

    run = serve_rq4_run(
        tmp_path / "compat",
        {key: binding},
        observed_versions={"codex": "0.171.0"},
        allow_compat_versions=True,
    )
    try:
        assert run is run_for(tmp_path / "compat")
    finally:
        stop_run(tmp_path / "compat")


def test_serve_rq4_run_validates_observed_binary_digests_when_provided(
    tmp_path: Path,
) -> None:
    from src.harness.native_session import run_for, stop_run
    from src.harness.rq4_native_runner import serve_rq4_run

    binding = _runner_binding(tmp_path, "codex", "0.160.0")
    key = _session_key(binding)

    for bad in (
        {},
        {"codex": "not-a-sha256"},
        {"codex": "A" * 64},
        {"codex": "0" * 64},
    ):
        with pytest.raises(ValueError, match="observed_binary_digest"):
            serve_rq4_run(
                tmp_path / "bad",
                {key: binding},
                observed_versions={"codex": "0.160.0"},
                observed_binary_digests=bad,
            )
        assert run_for(tmp_path / "bad") is None

    good_digest = "fdda5fa3cf3fb3d000b876720742857676293e4315e4b045fae6f8bd7e866d1d"
    run = serve_rq4_run(
        tmp_path / "good",
        {key: binding},
        observed_versions={"codex": "0.160.0"},
        observed_binary_digests={"codex": good_digest},
    )
    try:
        assert dict(run.observed_binary_digests) == {"codex": good_digest}
    finally:
        stop_run(tmp_path / "good")


def test_probe_dsh_node_version_runs_node_bin_js_and_accepts_bare_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.harness.harness_version_probe import probe_dsh_node_version

    node_exe = _exe(tmp_path, "node.exe")
    entry_js = tmp_path / "dsh" / "lib" / "bin.js"
    entry_js.parent.mkdir(parents=True)
    entry_js.write_text("// dsh entry\n", encoding="utf-8")

    run = _patch(monkeypatch, _Run("0.2.3-alpha.3\n"))
    evidence = probe_dsh_node_version(node_exe, entry_js, timeout_seconds=2.0)

    assert evidence == HarnessVersionEvidence(
        host="dsh",
        version="0.2.3-alpha.3",
        executable=str(entry_js),
    )
    assert run.calls[0][0] == [str(node_exe), str(entry_js), "--version"]
    assert run.calls[0][1]["cwd"] == str(entry_js.parent)
    assert run.calls[0][1]["shell"] is False

    # Relative or missing entry_script must be rejected before launch.
    with pytest.raises(HarnessVersionProbeError) as rel_err:
        probe_dsh_node_version(node_exe, Path("lib/bin.js"))
    assert rel_err.value.code == "invalid_executable"

    _patch(monkeypatch, _Run("dsh 0.2.3-alpha.3\n"))
    with pytest.raises(HarnessVersionProbeError) as bad_out:
        probe_dsh_node_version(node_exe, entry_js)
    assert bad_out.value.code == "unparsable_output"


def test_serve_rq4_run_requires_observed_binary_digests_in_formal_mode(
    tmp_path: Path,
) -> None:
    from src.harness.native_session import run_for
    from src.harness.rq4_native_runner import serve_rq4_run

    binding = _runner_binding(tmp_path, "codex", "0.160.0")
    key = _session_key(binding)

    with pytest.raises(ValueError, match="observed_binary_digest_missing"):
        serve_rq4_run(
            tmp_path / "formal-no-digest",
            {key: binding},
            observed_versions={"codex": "0.160.0"},
        )
    assert run_for(tmp_path / "formal-no-digest") is None


def test_serve_rq4_run_rejects_conflicting_path_platform(
    tmp_path: Path,
) -> None:
    from dataclasses import replace
    from src.harness.native_session import run_for
    from src.harness.rq4_native_runner import serve_rq4_run

    base = _runner_binding(tmp_path, "codex", "0.160.0")
    win = replace(
        base,
        scope=(*base.scope[:3], "actor-win", base.scope[4]),
        path_platform="windows",
    )
    posix = replace(
        base,
        scope=(*base.scope[:3], "actor-posix", base.scope[4]),
        path_platform="posix",
    )
    good_digest = "fdda5fa3cf3fb3d000b876720742857676293e4315e4b045fae6f8bd7e866d1d"
    with pytest.raises(ValueError, match="conflicting_path_platform"):
        serve_rq4_run(
            tmp_path / "conflict-platform",
            {_session_key(win): win, _session_key(posix): posix},
            observed_versions={"codex": "0.160.0"},
            observed_binary_digests={"codex": good_digest},
        )
    assert run_for(tmp_path / "conflict-platform") is None


def test_serve_rq4_run_rejects_context_dialect_mismatch_and_unknown_key(
    tmp_path: Path,
) -> None:
    from src.harness.native_session import _default_context, run_for
    from src.harness.rq4_native_runner import serve_rq4_run

    codex_binding = _runner_binding(tmp_path, "codex", "0.160.0")
    codex_key = _session_key(codex_binding)
    claude_binding = _runner_binding(tmp_path, "claude", "2.1.335.0")
    claude_key = _session_key(claude_binding)
    good_digest = "fdda5fa3cf3fb3d000b876720742857676293e4315e4b045fae6f8bd7e866d1d"

    # Extra key not in bindings
    with pytest.raises(ValueError, match="context_dialect_mismatch"):
        serve_rq4_run(
            tmp_path / "extra-ctx-key",
            {codex_key: codex_binding},
            observed_versions={"codex": "0.160.0"},
            observed_binary_digests={"codex": good_digest},
            contexts={
                codex_key: _default_context(codex_binding),
                claude_key: _default_context(claude_binding),
            },
        )
    assert run_for(tmp_path / "extra-ctx-key") is None

    # Wrong host dialect attached to codex key
    with pytest.raises(ValueError, match="context_dialect_mismatch"):
        serve_rq4_run(
            tmp_path / "wrong-dialect",
            {codex_key: codex_binding},
            observed_versions={"codex": "0.160.0"},
            observed_binary_digests={"codex": good_digest},
            contexts={codex_key: _default_context(claude_binding)},
        )
    assert run_for(tmp_path / "wrong-dialect") is None


def test_serve_rq4_run_rejects_mismatched_binary_sha256_in_formal_mode(
    tmp_path: Path,
) -> None:
    """HF-04A: formal mode requires exact match against EXPERIMENT_LOCKED_BINARY_SHA256."""

    from src.engine.agent_adapters.harness_identity import (
        EXPERIMENT_LOCKED_BINARY_SHA256,
    )
    from src.harness.native_session import run_for, stop_run
    from src.harness.rq4_native_runner import serve_rq4_run

    binding = _runner_binding(tmp_path, "codex", "0.160.0")
    key = _session_key(binding)
    fake_digest = "2" * 64
    assert fake_digest != EXPERIMENT_LOCKED_BINARY_SHA256["codex"]

    with pytest.raises(ValueError, match="observed_binary_digest_mismatch"):
        serve_rq4_run(
            tmp_path / "mismatch",
            {key: binding},
            observed_versions={"codex": "0.160.0"},
            observed_binary_digests={"codex": fake_digest},
        )
    assert run_for(tmp_path / "mismatch") is None

    # Compat mode still allows non-pinned test digests when explicitly enabled.
    run = serve_rq4_run(
        tmp_path / "compat-digest",
        {key: binding},
        observed_versions={"codex": "0.160.0"},
        observed_binary_digests={"codex": fake_digest},
        allow_compat_versions=True,
    )
    try:
        assert dict(run.observed_binary_digests) == {"codex": fake_digest}
    finally:
        stop_run(tmp_path / "compat-digest")

