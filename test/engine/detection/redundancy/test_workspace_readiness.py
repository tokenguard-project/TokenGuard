from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.engine.detection.redundancy import workspace_readiness as wr
from src.engine.detection.redundancy.workspace_readiness import (
    WorkspaceReadinessTracker,
    is_node_install_command,
    parse_job_output_status,
)

_DEPS = {"dependencies": {"left-pad": "^1.3.0"}}


def _which_all(name: str) -> str | None:
    return f"/usr/bin/{name}"


def _which_none(name: str) -> str | None:
    return None


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _make_node_modules(directory: Path, name: str = "left-pad") -> None:
    pkg = directory / "node_modules" / name
    pkg.mkdir(parents=True, exist_ok=True)
    _write_json(pkg / "package.json", {"name": name})


@pytest.mark.parametrize(
    "command",
    [
        "npm install",
        "npm i",
        "npm ci",
        "npm install left-pad",
        "pnpm install",
        "pnpm i",
        "pnpm add left-pad",
        "bun install",
        "bun i",
        "bun add left-pad",
        "yarn",
        "yarn install",
        "yarn install --frozen-lockfile",
        "yarn --frozen-lockfile",
        "yarn add left-pad",
        "cd web && npm install",
        "pnpm install; npm run build",
    ],
)
def test_is_node_install_command_true(command: str) -> None:
    assert is_node_install_command(command) is True


@pytest.mark.parametrize(
    "command",
    [
        "npm test",
        "npm run build",
        "pnpm test",
        "yarn test",
        "yarn build",
        "yarn run build",
        "pytest",
        "pip install requests",
        "cargo build",
        "node --version",
        "",
    ],
)
def test_is_node_install_command_false(command: str) -> None:
    assert is_node_install_command(command) is False


def test_no_root_is_unknown() -> None:
    tracker = WorkspaceReadinessTracker(which=_which_all)
    assert tracker.state.status == "unknown"
    assert tracker.state.installable_deps is False
    assert tracker.state.missing_reason == "no_root"

    tracker.set_root(None)
    assert tracker.root is None
    assert tracker.state.status == "unknown"
    assert tracker.state.installable_deps is False

    tracker.set_root("")
    assert tracker.state.status == "unknown"


def test_nonexistent_root_is_unknown(tmp_path: Path) -> None:
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path / "does-not-exist"))
    assert tracker.root is None
    assert tracker.state.status == "unknown"
    assert tracker.state.installable_deps is False
    assert tracker.state.missing_reason == "no_root"


def test_empty_workspace_is_ready(tmp_path: Path) -> None:
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    assert tracker.state.status == "ready"
    assert tracker.state.installable_deps is False
    assert tracker.state.missing_reason == "no_package_json"
    assert tracker.state.manifests == ()


def test_package_json_without_deps_is_ready(tmp_path: Path) -> None:
    _write_json(tmp_path / "package.json", {"name": "app", "dependencies": {}})
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    assert tracker.state.status == "ready"
    assert tracker.state.installable_deps is False
    assert tracker.state.missing_reason == "no_deps_declared"
    assert tracker.state.manifests == ("package.json",)


def test_root_missing_node_modules_npm_missing(tmp_path: Path) -> None:
    _write_json(tmp_path / "package.json", _DEPS)
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    state = tracker.state
    assert state.status == "missing"
    assert state.installable_deps is True
    assert state.missing_reason == "missing_node_modules"
    assert state.package_manager == "npm"
    assert state.install_cmd == "npm install"
    assert state.manifests == ("package.json",)
    assert state.install_failed is False


def test_dot_only_node_modules_is_still_missing(tmp_path: Path) -> None:
    _write_json(tmp_path / "package.json", _DEPS)
    (tmp_path / "node_modules" / ".cache").mkdir(parents=True)
    (tmp_path / "node_modules" / ".bin").mkdir(parents=True)
    (tmp_path / "node_modules" / ".package-lock.json").write_text("{}", encoding="utf-8")
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    assert tracker.state.status == "missing"
    assert tracker.state.missing_reason == "missing_node_modules"


def test_node_modules_with_package_is_ready(tmp_path: Path) -> None:
    _write_json(tmp_path / "package.json", _DEPS)
    _make_node_modules(tmp_path)
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    assert tracker.state.status == "ready"
    assert tracker.state.installable_deps is False


def test_node_modules_with_scoped_package_is_ready(tmp_path: Path) -> None:
    _write_json(tmp_path / "package.json", _DEPS)
    _make_node_modules(tmp_path, "@scope/pkg")
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    assert tracker.state.status == "ready"


def test_empty_scope_dir_in_node_modules_is_unverified(tmp_path: Path) -> None:
    _write_json(tmp_path / "package.json", _DEPS)
    (tmp_path / "node_modules" / "@scope").mkdir(parents=True)
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    state = tracker.state
    assert state.status == "unknown"
    assert state.installable_deps is False
    assert state.missing_reason == "unverified_node_modules"


@pytest.mark.parametrize(
    "contents",
    [
        "[]",
        "null",
    ],
)
def test_non_object_manifest_root_is_unknown(tmp_path: Path, contents: str) -> None:
    (tmp_path / "package.json").write_text(contents, encoding="utf-8")
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    state = tracker.state
    assert state.status == "unknown"
    assert state.installable_deps is False
    assert state.missing_reason == "unparsed_package_json"


@pytest.mark.parametrize("dependencies", [[], "bad", 123])
def test_malformed_dependencies_is_unknown(tmp_path: Path, dependencies: object) -> None:
    _write_json(tmp_path / "package.json", {"dependencies": dependencies})
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    state = tracker.state
    assert state.status == "unknown"
    assert state.installable_deps is False
    assert state.missing_reason == "unparsed_package_json"


def test_invalid_utf8_package_json_is_unknown(tmp_path: Path) -> None:
    (tmp_path / "package.json").write_bytes(b'{"dependencies": {"a": "\xff\xfe"}}')
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    state = tracker.state
    assert state.status == "unknown"
    assert state.installable_deps is False
    assert state.missing_reason == "unparsed_package_json"


def test_node_modules_with_only_unrelated_file_is_unverified(tmp_path: Path) -> None:
    _write_json(tmp_path / "package.json", _DEPS)
    nm = tmp_path / "node_modules"
    nm.mkdir()
    (nm / "README.md").write_text("# nothing installed\n", encoding="utf-8")
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    state = tracker.state
    assert state.status == "unknown"
    assert state.installable_deps is False
    assert state.missing_reason == "unverified_node_modules"


def test_node_modules_dir_without_package_json_is_unverified(tmp_path: Path) -> None:
    _write_json(tmp_path / "package.json", _DEPS)
    (tmp_path / "node_modules" / "left-pad").mkdir(parents=True)
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    state = tracker.state
    assert state.status == "unknown"
    assert state.installable_deps is False
    assert state.missing_reason == "unverified_node_modules"


def test_monorepo_root_package_manager_is_used_for_subpackage(
    tmp_path: Path,
) -> None:
    _write_json(
        tmp_path / "package.json",
        {"name": "root", "packageManager": "pnpm@9.0.0"},
    )
    _write_json(tmp_path / "packages" / "web" / "package.json", _DEPS)
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    state = tracker.state
    assert state.status == "missing"
    assert state.installable_deps is True
    assert state.package_manager == "pnpm"
    assert state.install_cmd == "pnpm install"


def test_monorepo_root_package_manager_unavailable_without_fallback(
    tmp_path: Path,
) -> None:
    _write_json(
        tmp_path / "package.json",
        {"name": "root", "packageManager": "pnpm@9.0.0"},
    )
    _write_json(tmp_path / "packages" / "web" / "package.json", _DEPS)

    def which(name: str) -> str | None:
        return "/usr/bin/npm" if name == "npm" else None

    tracker = WorkspaceReadinessTracker(which=which)
    tracker.set_root(str(tmp_path))
    state = tracker.state
    assert state.status == "unknown"
    assert state.installable_deps is False
    assert state.missing_reason == "package_manager_unavailable"
    assert state.package_manager == "pnpm"
    assert state.install_cmd == ""


def test_yarn_pnp_is_ready(tmp_path: Path) -> None:
    _write_json(tmp_path / "package.json", _DEPS)
    (tmp_path / ".pnp.cjs").write_text("module.exports = {};", encoding="utf-8")
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    assert tracker.state.status == "ready"
    assert tracker.state.installable_deps is False


def test_root_node_modules_satisfies_subpackage(tmp_path: Path) -> None:
    _write_json(tmp_path / "package.json", {"name": "root"})
    _write_json(tmp_path / "packages" / "web" / "package.json", _DEPS)
    _make_node_modules(tmp_path)
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    assert tracker.state.status == "ready"
    assert tracker.state.manifests == ("package.json", "packages/web/package.json")


def test_subpackage_missing_node_modules_detected(tmp_path: Path) -> None:
    _write_json(tmp_path / "package.json", {"name": "root"})
    _write_json(tmp_path / "packages" / "web" / "package.json", _DEPS)
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    state = tracker.state
    assert state.status == "missing"
    assert state.missing_reason == "missing_node_modules"
    assert state.manifests == ("package.json", "packages/web/package.json")
    assert state.package_manager == "npm"


def test_strict_package_manager_no_fallback(tmp_path: Path) -> None:
    _write_json(tmp_path / "package.json", _DEPS)
    (tmp_path / "pnpm-lock.yaml").write_text("lockfileVersion: 9\n", encoding="utf-8")

    def which(name: str) -> str | None:
        return "/usr/bin/npm" if name == "npm" else None

    tracker = WorkspaceReadinessTracker(which=which)
    tracker.set_root(str(tmp_path))
    state = tracker.state
    assert state.status == "unknown"
    assert state.missing_reason == "package_manager_unavailable"
    assert state.installable_deps is False
    assert state.package_manager == "pnpm"
    assert state.install_cmd == ""


def test_package_manager_field_beats_lockfiles(tmp_path: Path) -> None:
    _write_json(tmp_path / "package.json", {**_DEPS, "packageManager": "yarn@4.1.0"})
    (tmp_path / "package-lock.json").write_text("{}", encoding="utf-8")
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    state = tracker.state
    assert state.status == "missing"
    assert state.package_manager == "yarn"
    assert state.install_cmd == "yarn install"


def test_unsupported_package_manager(tmp_path: Path) -> None:
    _write_json(tmp_path / "package.json", {**_DEPS, "packageManager": "poetry@1.0"})
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    assert tracker.state.status == "unknown"
    assert tracker.state.missing_reason == "unsupported_package_manager"


def test_ambiguous_lockfiles(tmp_path: Path) -> None:
    _write_json(tmp_path / "package.json", _DEPS)
    (tmp_path / "pnpm-lock.yaml").write_text("lockfileVersion: 9\n", encoding="utf-8")
    (tmp_path / "yarn.lock").write_text("# yarn lockfile v1\n", encoding="utf-8")
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    state = tracker.state
    assert state.status == "unknown"
    assert state.missing_reason == "ambiguous_lockfiles"
    assert state.installable_deps is False


def test_set_root_locks_once(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_json(first / "package.json", _DEPS)
    _write_json(second / "package.json", _DEPS)
    (second / "yarn.lock").write_text("", encoding="utf-8")
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(first))
    tracker.set_root(str(second))
    assert tracker.root == first
    assert tracker.state.package_manager == "npm"


def test_observe_non_install_command_returns_false(tmp_path: Path) -> None:
    _write_json(tmp_path / "package.json", _DEPS)
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    before = tracker.state
    assert tracker.observe_shell_result("npm test", success=False) is False
    assert tracker.observe_shell_result("pytest", success=False) is False
    assert tracker.state == before
    assert tracker.state.install_failed is False


def test_observe_background_still_running_no_transition(tmp_path: Path) -> None:
    _write_json(tmp_path / "package.json", _DEPS)
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    acknowledged = tracker.observe_shell_result(
        "npm install",
        success=False,
        result="[still running after 20000ms; moved to background job pwsh-abc]",
    )
    assert acknowledged is True
    state = tracker.state
    assert state.status == "missing"
    assert state.installable_deps is True
    assert state.install_failed is False


def test_observe_failed_install_prevents_nagging(tmp_path: Path) -> None:
    _write_json(tmp_path / "package.json", _DEPS)
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    assert tracker.observe_shell_result("npm install", success=False, result="boom") is True
    state = tracker.state
    assert state.status == "missing"
    assert state.install_failed is True
    assert state.install_fail_reason == "install_failed"
    assert state.installable_deps is False


def test_observe_timed_out_install(tmp_path: Path) -> None:
    _write_json(tmp_path / "package.json", _DEPS)
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    assert (
        tracker.observe_shell_result(
            "npm install", success=True, result="command timed out after 120000ms"
        )
        is True
    )
    state = tracker.state
    assert state.status == "missing"
    assert state.install_failed is True
    assert state.install_fail_reason == "install_timed_out"
    assert state.installable_deps is False


def test_observe_success_install_flips_to_ready_using_cached_manifests(
    tmp_path: Path,
) -> None:
    _write_json(tmp_path / "package.json", _DEPS)
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    assert tracker.state.status == "missing"

    _make_node_modules(tmp_path)
    # A new manifest added after the scan must not be picked up.
    _write_json(tmp_path / "late" / "package.json", _DEPS)

    assert tracker.observe_shell_result("npm install", success=True, result="ok") is True
    state = tracker.state
    assert state.status == "ready"
    assert state.install_failed is False
    assert state.manifests == ("package.json",)


def test_reset_request_clears_install_failed_and_keeps_root(tmp_path: Path) -> None:
    _write_json(tmp_path / "package.json", _DEPS)
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    tracker.observe_shell_result("npm install", success=False, result="boom")
    assert tracker.state.install_failed is True
    tracker.reset_request()
    assert tracker.root == tmp_path
    assert tracker.state.install_failed is False
    assert tracker.state.install_fail_reason == ""
    assert tracker.state.installable_deps is True
    assert tracker.state.status == "missing"


def test_corrupt_package_json_is_unknown(tmp_path: Path) -> None:
    (tmp_path / "package.json").write_text("{not valid json", encoding="utf-8")
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    state = tracker.state
    assert state.status == "unknown"
    assert state.installable_deps is False
    assert state.missing_reason == "unparsed_package_json"
    assert state.manifests == ("package.json",)


def test_listdir_oserror_is_io_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_json(tmp_path / "package.json", _DEPS)
    (tmp_path / "node_modules").mkdir()

    real_listdir = wr.os.listdir

    def failing_listdir(path: object = ".") -> list[str]:
        if Path(str(path)).name == "node_modules":
            raise PermissionError("denied")
        return real_listdir(path)

    monkeypatch.setattr(wr.os, "listdir", failing_listdir)
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    state = tracker.state
    assert state.status == "unknown"
    assert state.installable_deps is False
    assert state.missing_reason == "io_error"


def test_depth_limit_skips_deep_manifest(tmp_path: Path) -> None:
    _write_json(tmp_path / "a" / "b" / "c" / "d" / "package.json", _DEPS)
    tracker = WorkspaceReadinessTracker(which=_which_all, max_depth=3)
    tracker.set_root(str(tmp_path))
    assert tracker.state.status == "ready"
    assert tracker.state.missing_reason == "no_package_json"
    assert tracker.state.manifests == ()


def test_depth_limit_includes_manifest_at_max_depth(tmp_path: Path) -> None:
    _write_json(tmp_path / "a" / "b" / "c" / "package.json", _DEPS)
    tracker = WorkspaceReadinessTracker(which=_which_all, max_depth=3)
    tracker.set_root(str(tmp_path))
    assert tracker.state.status == "missing"
    assert tracker.state.manifests == ("a/b/c/package.json",)


def test_background_install_job_tracked_and_running_stays_pending(
    tmp_path: Path,
) -> None:
    _write_json(tmp_path / "package.json", _DEPS)
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    assert (
        tracker.observe_shell_result(
            "npm install",
            success=True,
            result=(
                "[still running after 20000ms; moved to background job pwsh-inst1]"
            ),
        )
        is True
    )
    assert (
        tracker.observe_job_result(
            "pwsh-inst1",
            success=True,
            result="downloading...\n[status: running]",
        )
        is True
    )
    state = tracker.state
    assert state.status == "missing"
    assert state.installable_deps is True
    assert state.install_failed is False


@pytest.mark.parametrize(
    "failed_result",
    [
        "ERR! network\n[status: failed]",
        "ERR! network\n[exit code: 1]",
    ],
)
def test_background_install_job_failure_marks_install_failed(
    tmp_path: Path, failed_result: str
) -> None:
    _write_json(tmp_path / "package.json", _DEPS)
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    tracker.observe_shell_result(
        "npm install",
        success=True,
        result=(
            "[still running after 20000ms; moved to background job pwsh-inst1]"
        ),
    )
    assert (
        tracker.observe_job_result(
            "pwsh-inst1",
            success=False,
            result=failed_result,
        )
        is True
    )
    state = tracker.state
    assert state.install_failed is True
    assert state.installable_deps is False


def test_background_install_job_completion_flips_to_ready(tmp_path: Path) -> None:
    _write_json(tmp_path / "package.json", _DEPS)
    tracker = WorkspaceReadinessTracker(which=_which_all)
    tracker.set_root(str(tmp_path))
    tracker.observe_shell_result(
        "npm install",
        success=True,
        result=(
            "[still running after 20000ms; moved to background job pwsh-inst1]"
        ),
    )
    _make_node_modules(tmp_path)
    assert (
        tracker.observe_job_result(
            "pwsh-inst1",
            success=True,
            result="added 10 packages\n[status: completed]",
        )
        is True
    )
    state = tracker.state
    assert state.status == "ready"
    assert state.install_failed is False


@pytest.mark.parametrize(
    "result,expected",
    [
        ("1 test failed\ncompleted 3 items\n[status: running]", "running"),
        ("[status: completed]", "completed"),
        ("[exit code: 0]", "completed"),
        ("[status: failed]", "failed"),
        ("[exit code: 1]", "failed"),
    ],
)
def test_parse_job_output_status(result: str, expected: str) -> None:
    assert parse_job_output_status(result) == expected
