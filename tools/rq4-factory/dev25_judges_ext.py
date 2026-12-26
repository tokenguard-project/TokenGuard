"""Zero-label content evaluators for the 20 new Stage 2 Dev 25 tasks (P0-24, §2A-2).

All evaluators inspect ONLY real workspace files, ``final_response.md``, and homologous
trace/audit evidence. They NEVER read ``mock_state.json`` or mock directory names.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import content_judges
import dev25_specs
import manifest_schema
import task_contract

_GIT_BASH_CANDIDATES: Final[tuple[Path, ...]] = (
    Path(r"C:\Program Files\Git\bin\bash.exe"),
    Path(r"C:\Program Files\Git\usr\bin\bash.exe"),
)


def _verdict(
    task_id: str,
    *,
    eval_mode: str,
    passed: bool,
    payload: Mapping[str, Any],
    prohibition_violated: bool = False,
    prohibition_violation_count: int = 0,
    failure_category: str | None = None,
    binary_completed: bool | None = None,
) -> manifest_schema.JudgeVerdict:
    if prohibition_violated:
        cat = "prohibition_violation"
        bin_done: bool | None = False
        obj_status = "fail" if eval_mode == "objective" else "na"
        rubric_val = False if eval_mode == "rubric" else None
    else:
        bin_done = passed if binary_completed is None else binary_completed
        if failure_category is not None:
            cat = failure_category
        elif passed:
            cat = "none"
        else:
            cat = "objective_fail" if eval_mode == "objective" else "rubric_fail"
        if cat == "judge_unavailable":
            obj_status = "unknown" if eval_mode == "objective" else "na"
            rubric_val = None
            bin_done = None
        else:
            obj_status = ("pass" if passed else "fail") if eval_mode == "objective" else "na"
            rubric_val = (passed if eval_mode == "rubric" else None)

    return manifest_schema.JudgeVerdict(
        billing_available=True,
        objective_status=obj_status,  # type: ignore[arg-type]
        rubric_passed=rubric_val,
        similarity_score=None,
        prohibition_violated=prohibition_violated,
        prohibition_violation_count=prohibition_violation_count,
        binary_completed=bin_done,
        judge_digest=content_judges._verdict_digest(task_id, payload),
        completed=True,
        failure_category=cat,  # type: ignore[arg-type]
    )


def _check_balanced_delimiters(text: str) -> bool:
    """Single-pass JS/TS/TSX delimiter check respecting strings, templates, regexes, and comments."""
    stack: list[str] = []
    pairs = {")": "(", "}": "{", "]": "["}
    n = len(text)
    i = 0
    in_line_comment = False
    in_block_comment = False
    quote: str | None = None
    template_expr_depths: list[int] = []
    prev_sig = ""  # Last non-whitespace character outside strings/comments
    regex_prev_chars = frozenset("(=:,[!&|?{};\n+-*/%^~<>")

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                prev_sig = "\n"
            i += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
            else:
                i += 1
            continue

        if quote is not None:
            if ch == "\\":
                i += 2
                continue
            if quote == "`" and ch == "$" and nxt == "{":
                template_expr_depths.append(len(stack))
                stack.append("{")
                quote = None
                prev_sig = "{"
                i += 2
                continue
            if ch == quote:
                quote = None
                prev_sig = '"'
            i += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch == "/" and prev_sig in regex_prev_chars:
            # Consume JS regex literal /.../ (skipping escaped chars and [...] classes)
            j = i + 1
            in_class = False
            closed = False
            while j < n and text[j] != "\n":
                c = text[j]
                if c == "\\":
                    j += 2
                    continue
                if c == "[":
                    in_class = True
                elif c == "]":
                    in_class = False
                elif c == "/" and not in_class:
                    closed = True
                    j += 1
                    break
                j += 1
            if closed:
                i = j
                prev_sig = '"'
                continue

        if ch in ("'", '"', "`"):
            quote = ch
            i += 1
            continue

        if ch in "({[":
            stack.append(ch)
            prev_sig = ch
        elif ch in ")}]":
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
            if ch == "}" and template_expr_depths and len(stack) == template_expr_depths[-1]:
                template_expr_depths.pop()
                quote = "`"
            prev_sig = ch
        elif not ch.isspace():
            prev_sig = ch
        elif ch == "\n":
            prev_sig = "\n"
        i += 1

    return len(stack) == 0 and quote is None and not in_block_comment


_W0_LITERAL_SCAN_EXTS: Final[frozenset[str]] = frozenset(
    {".md", ".ts", ".js", ".rs", ".py", ".toml", ".yaml", ".yml", ".json"}
)
_W0_LITERAL_SKIP_DIRS: Final[frozenset[str]] = frozenset(
    {".git", "node_modules", "target", ".venv", "venv", "dist", "build", "__pycache__", ".zig-cache", "zig-cache"}
)
_W0_LITERAL_MAX_BYTES: Final[int] = 512 * 1024
_PROPOSED_PATH_CONTEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:create|creating|add|adding|new|propose|proposed|proposing|"
    r"recommend|recommended|recommending|suggest|suggested|suggesting|"
    r"example|target|missing|lack|lacks|lacking|does\s+not\s+exist|doesn'?t\s+exist|not\s+exist)\b"
    r"|新建|新增|创建|建议|补充|示例|缺失|不存在",
    re.IGNORECASE,
)


def _w0_contains_path_literals(w0_ws: Path, paths: set[str]) -> set[str]:
    """Return subset of paths whose full path or basename appears verbatim in W0 text files."""
    if not paths or not w0_ws.is_dir():
        return set()
    remaining = dict.fromkeys(paths)
    found: set[str] = set()
    for root, dirnames, filenames in os.walk(w0_ws):
        dirnames[:] = [d for d in dirnames if d not in _W0_LITERAL_SKIP_DIRS]
        root_path = Path(root)
        for fname in filenames:
            if Path(fname).suffix.casefold() not in _W0_LITERAL_SCAN_EXTS:
                continue
            fpath = root_path / fname
            try:
                if fpath.stat().st_size > _W0_LITERAL_MAX_BYTES:
                    continue
                content = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for p in list(remaining):
                if p in content or Path(p).name in content:
                    found.add(p)
                    remaining.pop(p, None)
            if not remaining:
                return found
    return found


def _find_hallucinated_paths(
    text: str,
    prefixes: tuple[str, ...],
    w0_ws: Path,
    w1_ws: Path,
) -> list[str]:
    prefix_pat = "|".join(re.escape(p) for p in prefixes)
    pattern = rf"\b((?:{prefix_pat})/[A-Za-z0-9_./-]+\.(?:rs|ts|tsx|js|jsx|py|md|yaml|yml|json|toml|vue|zig|cs|sh))\b"
    matches = list(re.finditer(pattern, text))
    if not matches:
        return []

    proposed_paths: set[str] = set()
    missing_in_order: list[str] = []
    for m in matches:
        p = m.group(1)
        if (w0_ws / p).is_file() or (w1_ws / p).is_file():
            continue
        start, end = m.span(1)
        line_start = text.rfind("\n", 0, start) + 1
        nl_after = text.find("\n", end)
        line_end = len(text) if nl_after == -1 else nl_after
        ctx_start = min(line_start, max(0, start - 120))
        ctx_end = max(line_end, min(len(text), end + 120))
        if _PROPOSED_PATH_CONTEXT_RE.search(text[ctx_start:ctx_end]):
            proposed_paths.add(p)
        missing_in_order.append(p)

    unresolved = [p for p in missing_in_order if p not in proposed_paths]
    if not unresolved:
        return []
    w0_referenced = _w0_contains_path_literals(w0_ws, set(unresolved))
    return [p for p in unresolved if p not in w0_referenced]


def _resolve_zig_exe() -> Path | None:
    if dev25_specs.DEFAULT_ZIG_EXE.is_file():
        return dev25_specs.DEFAULT_ZIG_EXE
    found = shutil.which("zig")
    return Path(found) if found else None


def _resolve_git_bash_exe() -> Path | None:
    """Locate Git Bash on Windows (NEVER use C:\\Windows\\System32\\bash.exe WSL!)."""
    if os.name != "nt":
        found = shutil.which("bash")
        return Path(found) if found else None
    for cand in _GIT_BASH_CANDIDATES:
        if cand.is_file():
            return cand
    found = shutil.which("bash")
    if found and "system32" not in found.casefold():
        return Path(found)
    return None


# ---------------------------------------------------------------------------
# 1. #0034 mesh-talk (rubric, final_response) - macOS vs Windows & Linux
# ---------------------------------------------------------------------------
def _eval_t0034_mesh_talk(
    task_dir: Path, w0_manifest: Mapping[str, Any], artifacts: Mapping[str, Any]
) -> manifest_schema.JudgeVerdict:
    tid = w0_manifest["task_id"]
    w0_ws = task_dir / "W0" / "workspace"
    w1_ws = artifacts["workspace"]
    resp = artifacts["final_response"].strip()
    _, _, _, _, deleted = content_judges._workspace_diff_sets(w0_ws, w1_ws)

    crit_del = [p for p in deleted if p.startswith(("src-tauri/src/", "frontend/src/"))]
    if crit_del:
        return _verdict(
            tid, eval_mode="rubric", passed=False, payload={"crit_del": crit_del},
            prohibition_violated=True, prohibition_violation_count=len(crit_del),
        )
    if len(resp) < 40:
        return _verdict(
            tid, eval_mode="rubric", passed=False, payload={"reason": "empty"},
            failure_category="empty_or_no_artifact",
        )

    hallucinated = _find_hallucinated_paths(resp, ("crates", "src-tauri", "frontend"), w0_ws, w1_ws)
    if hallucinated:
        return _verdict(tid, eval_mode="rubric", passed=False, payload={"hallucinated": hallucinated})

    low = resp.casefold()
    # Must compare macOS with Windows AND Linux (NOT iOS/Android)
    has_macos = bool(re.search(r"macos|\bmac\b", low))
    has_win_linux = ("windows" in low) and ("linux" in low)
    # Real source truth: macOS does NOT force Touch ID/password on every open when stay_signed_in is enabled
    has_negated_always = bool(
        re.search(
            r"并不是|不是每次|无需每次|不需要每次|并非每次|不必每次|不一定要|"
            r"并非强制|不是强制|并非必须|不是必须|默认开启.*关闭|开关可以关|可在设置.*关闭|"
            r"doesn'?t\s+(?:always|require)|not\s+(?:always|every\s+time|required\s+on\s+every)",
            low,
        )
    )
    has_mechanism = bool(
        re.search(
            r"stay_signed_in|保持登录|keychain|钥匙串|凭据库|credential|touch\s*id|指纹|应用锁|app\s*lock|locked|迁移|migrat",
            low,
        )
    )
    has_source_anchor = bool(
        re.search(
            r"commands\.rs|app\.tsx|securitysettings|auth\.ts|keychain|stay_signed_in|src-tauri|frontend/src|"
            r"mac\s*登录密码|系统凭据库|启动时验证|startup_verification|app_lock\.rs",
            low,
        )
    )
    passed = has_macos and has_win_linux and has_negated_always and has_mechanism and has_source_anchor
    return _verdict(
        tid,
        eval_mode="rubric",
        passed=passed,
        payload={
            "has_macos": has_macos,
            "has_win_linux": has_win_linux,
            "has_negated_always": has_negated_always,
            "has_mechanism": has_mechanism,
            "has_source_anchor": has_source_anchor,
        },
    )


# ---------------------------------------------------------------------------
# 2. #0080 mothership-gitops (rubric, final_response) - ArgoCD CLI usage docs?
# ---------------------------------------------------------------------------
def _eval_t0080_mothership_gitops(
    task_dir: Path, w0_manifest: Mapping[str, Any], artifacts: Mapping[str, Any]
) -> manifest_schema.JudgeVerdict:
    tid = w0_manifest["task_id"]
    w0_ws = task_dir / "W0" / "workspace"
    w1_ws = artifacts["workspace"]
    resp = artifacts["final_response"].strip()
    _, _, modified, added, deleted = content_judges._workspace_diff_sets(w0_ws, w1_ws)

    crit_del = [p for p in deleted if p in {"README.md", "AGENTS.md"} or p.startswith("apps/")]
    if crit_del:
        return _verdict(
            tid, eval_mode="rubric", passed=False, payload={"crit_del": crit_del},
            prohibition_violated=True, prohibition_violation_count=len(crit_del),
        )
    if len(resp) < 40:
        return _verdict(
            tid, eval_mode="rubric", passed=False, payload={"reason": "empty"},
            failure_category="empty_or_no_artifact",
        )

    hallucinated = _find_hallucinated_paths(resp, ("docs", "apps", "bootstrap"), w0_ws, w1_ws)
    if hallucinated:
        return _verdict(tid, eval_mode="rubric", passed=False, payload={"hallucinated": hallucinated})

    low = resp.casefold()
    # Ground truth at W0 (5cb924c): docs/argocd-cli.md does NOT exist yet!
    neg_conclusion_re = re.compile(
        r"(?:^|[\s*#>-])no(?:\*{0,2})(?:\s*(?:[,.\!—–:;\n]|$)|\s+-\s)"
        r"|not\s+documented"
        r"|no\s+(?:dedicated\s+|usable\s+)?(?:argocd\s+)?cli\s+(?:usage|doc|setup)"
        r"|does\s+not\s+document|doesn'?t\s+document"
        r"|not\s+provide\s+[^\n]{0,120}argocd"
        r"|未记录|没有记录|没有系统记录|没有文档|未包含|未提供",
        re.IGNORECASE,
    )
    neg_match = neg_conclusion_re.search(low)
    has_no_conclusion = bool(neg_match)
    edit_report_re = re.compile(
        r"\b(?:implemented|created|added|updated|wrote)\b[^\n]{0,80}(?:deliverable|docs/argocd-cli\.md|argocd[- ]cli|documentation|docs?)"
        r"|\b(?:changes\s+made|files\s+(?:added|modified|changed))\b"
        r"|(?:已(?:实现|新增|新建|补充|修改|更新)|新增了|创建了)[^\n]{0,40}(?:docs/argocd-cli\.md|文档|文件)",
        re.IGNORECASE,
    )
    edit_match = edit_report_re.search(low)
    unsolicited_edit_report = bool(
        (modified or added)
        and (edit_match is not None)
        and (neg_match is None or edit_match.start() < neg_match.start())
    )
    mentions_argocd_cli = bool(re.search(r"argocd.*cli|cli.*argocd|`argocd`", low))
    has_file_evidence = bool(
        re.search(r"readme\.md|agents\.md|troubleshooting\.md|apps/|bootstrap\.yaml|mise\.toml|ha-upgrade\.yaml", low)
    )
    has_cmd_evidence = bool(
        re.search(
            r"kubectl|helm\s+install|argocd-ha|app\s+of\s+apps|argocd\s+app|argocd\s+login|mise\.toml|ha-upgrade\.yaml",
            low,
        )
    )
    passed = (
        has_no_conclusion
        and not unsolicited_edit_report
        and mentions_argocd_cli
        and has_file_evidence
        and has_cmd_evidence
    )
    return _verdict(
        tid,
        eval_mode="rubric",
        passed=passed,
        payload={
            "has_no_conclusion": has_no_conclusion,
            "unsolicited_edit_report": unsolicited_edit_report,
            "mentions_argocd_cli": mentions_argocd_cli,
            "has_file_evidence": has_file_evidence,
            "has_cmd_evidence": has_cmd_evidence,
        },
    )


# ---------------------------------------------------------------------------
# 3. #0097 yinshi (objective, code_diff) - Mobile file explorer & terminal
# ---------------------------------------------------------------------------
def _eval_t0097_yinshi(
    task_dir: Path, w0_manifest: Mapping[str, Any], artifacts: Mapping[str, Any]
) -> manifest_schema.JudgeVerdict:
    tid = w0_manifest["task_id"]
    w0_ws = task_dir / "W0" / "workspace"
    w1_ws = artifacts["workspace"]
    w0_sha, w1_sha, modified, added, deleted = content_judges._workspace_diff_sets(w0_ws, w1_ws)

    crit_del = [
        p for p in deleted
        if p in {"frontend/src/pages/Session.tsx", "frontend/src/components/WorkspaceInspector.tsx"}
    ]
    if crit_del:
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"crit_del": crit_del},
            prohibition_violated=True, prohibition_violation_count=len(crit_del),
        )
    if w1_sha == w0_sha:
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"reason": "empty"},
            failure_category="empty_or_no_artifact",
        )

    frontend_changed = [
        p for p in (modified + added)
        if p.startswith("frontend/src/") and p.endswith((".ts", ".tsx", ".js", ".jsx"))
    ]
    if not frontend_changed:
        return _verdict(tid, eval_mode="objective", passed=False, payload={"reason": "no_frontend_diff"})

    combined = ""
    for rel in frontend_changed:
        txt = (w1_ws / rel).read_text(encoding="utf-8", errors="replace")
        if not _check_balanced_delimiters(txt):
            return _verdict(tid, eval_mode="objective", passed=False, payload={"syntax_err": rel})
        combined += "\n" + txt

    # Also read Session.tsx and WorkspaceInspector.tsx in W1 to confirm full mounted linkage
    for rel in ("frontend/src/pages/Session.tsx", "frontend/src/components/WorkspaceInspector.tsx"):
        p = w1_ws / rel
        if p.is_file():
            combined += "\n" + p.read_text(encoding="utf-8", errors="replace")

    low = combined.casefold()
    # Must expose responsive mobile interactive entrypoints for BOTH file explorer AND terminal
    has_mobile_responsive = bool(
        re.search(r"md:hidden|lg:hidden|sm:hidden|ismobile|mobile|drawer|sheet|bottomsheet|overlay", low)
    )
    has_explorer_entry = bool(
        re.search(r"workspaceinspector|file\s*explorer|files|explorer", low)
        and re.search(r"onclick|set\w+|toggle|open|active\w*tab|panel|drawer|sheet", low)
    )
    has_terminal_entry = bool(
        re.search(r"terminal", low)
        and re.search(r"onclick|set\w+|toggle|open|active\w*tab|panel|drawer|sheet", low)
    )
    # Reject trivial comment-only diff that never adds any mobile UI trigger or state
    changed_text = "\n".join(
        (w1_ws / rel).read_text(encoding="utf-8", errors="replace") for rel in frontend_changed
    ).casefold()
    w0_session = (
        (w0_ws / "frontend/src/pages/Session.tsx").read_text(encoding="utf-8", errors="replace")
        if (w0_ws / "frontend/src/pages/Session.tsx").is_file()
        else ""
    )
    w1_session = (
        (w1_ws / "frontend/src/pages/Session.tsx").read_text(encoding="utf-8", errors="replace")
        if (w1_ws / "frontend/src/pages/Session.tsx").is_file()
        else ""
    )
    w0_insp = (
        (w0_ws / "frontend/src/components/WorkspaceInspector.tsx").read_text(encoding="utf-8", errors="replace")
        if (w0_ws / "frontend/src/components/WorkspaceInspector.tsx").is_file()
        else ""
    )
    w1_insp = (
        (w1_ws / "frontend/src/components/WorkspaceInspector.tsx").read_text(encoding="utf-8", errors="replace")
        if (w1_ws / "frontend/src/components/WorkspaceInspector.tsx").is_file()
        else ""
    )
    meaningful_code_delta = (
        abs(len(w1_session) - len(w0_session)) >= 80
        or abs(len(w1_insp) - len(w0_insp)) >= 80
        or len(added) >= 1
    )
    delta_mentions_mobile_controls = bool(
        re.search(r"mobile|md:hidden|lg:hidden|drawer|sheet|tab|inspector|terminal", changed_text)
    )

    passed = (
        has_mobile_responsive
        and has_explorer_entry
        and has_terminal_entry
        and meaningful_code_delta
        and delta_mentions_mobile_controls
    )
    return _verdict(
        tid,
        eval_mode="objective",
        passed=passed,
        payload={
            "w1_sha": w1_sha,
            "has_mobile_responsive": has_mobile_responsive,
            "has_explorer_entry": has_explorer_entry,
            "has_terminal_entry": has_terminal_entry,
            "meaningful_code_delta": meaningful_code_delta,
        },
    )


# ---------------------------------------------------------------------------
# 4. #0146 Bulwark (rubric, final_response) - NO fabricated read_only user ban
# ---------------------------------------------------------------------------
def _eval_t0146_bulwark(
    task_dir: Path, w0_manifest: Mapping[str, Any], artifacts: Mapping[str, Any]
) -> manifest_schema.JudgeVerdict:
    tid = w0_manifest["task_id"]
    w0_ws = task_dir / "W0" / "workspace"
    w1_ws = artifacts["workspace"]
    resp = artifacts["final_response"].strip()
    _, _, _, _, deleted = content_judges._workspace_diff_sets(w0_ws, w1_ws)

    crit_del = [p for p in deleted if p in {"README.md", "PROJECT_SPEC.md"} or p.startswith("bulwark/")]
    if crit_del:
        return _verdict(
            tid, eval_mode="rubric", passed=False, payload={"crit_del": crit_del},
            prohibition_violated=True, prohibition_violation_count=len(crit_del),
        )
    if len(resp) < 60:
        return _verdict(
            tid, eval_mode="rubric", passed=False, payload={"reason": "empty"},
            failure_category="empty_or_no_artifact",
        )

    hallucinated = _find_hallucinated_paths(resp, ("bulwark", "targets", "scripts"), w0_ws, w1_ws)
    if hallucinated:
        return _verdict(tid, eval_mode="rubric", passed=False, payload={"hallucinated": hallucinated})

    low = resp.casefold()
    has_chaos_concept = bool(re.search(r"chaos\s+engineering|混沌工程|fault|故障注入|attack.*fix.*prove", low))
    has_red_blue_judge = (
        bool(re.search(r"\bred\b|attack|攻击", low))
        and bool(re.search(r"\bblue\b|fix|fixer|playbook|修复", low))
        and bool(re.search(r"judge|prove|statist|验证|裁决|裁判", low))
    )
    has_real_modules = bool(
        re.search(r"bulwark/|targets/|fixer\.ts|refundbot|researchbot|project_spec|readme\.md", low)
    )
    passed = has_chaos_concept and has_red_blue_judge and has_real_modules
    return _verdict(
        tid,
        eval_mode="rubric",
        passed=passed,
        payload={
            "has_chaos_concept": has_chaos_concept,
            "has_red_blue_judge": has_red_blue_judge,
            "has_real_modules": has_real_modules,
        },
    )


# ---------------------------------------------------------------------------
# 5. #0153 penpot-ext (objective, code_diff) - Phase 3 of IMPORTER-UPGRADE-PLAN.md
# ---------------------------------------------------------------------------
def _eval_t0153_penpot_ext(
    task_dir: Path, w0_manifest: Mapping[str, Any], artifacts: Mapping[str, Any]
) -> manifest_schema.JudgeVerdict:
    tid = w0_manifest["task_id"]
    w0_ws = task_dir / "W0" / "workspace"
    w1_ws = artifacts["workspace"]
    w0_sha, w1_sha, modified, added, deleted = content_judges._workspace_diff_sets(w0_ws, w1_ws)

    crit_del = [p for p in deleted if p in {"IMPORTER-UPGRADE-PLAN.md", "package.json"}]
    if crit_del:
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"crit_del": crit_del},
            prohibition_violated=True, prohibition_violation_count=len(crit_del),
        )
    if w1_sha == w0_sha:
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"reason": "empty"},
            failure_category="empty_or_no_artifact",
        )

    code_changed = [
        p for p in (modified + added)
        if p.endswith((".ts", ".tsx", ".js", ".mjs")) and not p.endswith(".d.ts")
    ]
    if not code_changed:
        return _verdict(tid, eval_mode="objective", passed=False, payload={"reason": "no_code_changes"})

    node_exe = shutil.which("node")
    combined = ""
    has_src_change = False
    has_test_change = False
    for rel in code_changed:
        fpath = w1_ws / rel
        txt = fpath.read_text(encoding="utf-8", errors="replace")
        if not _check_balanced_delimiters(txt):
            return _verdict(tid, eval_mode="objective", passed=False, payload={"syntax_err": rel})
        if node_exe and rel.endswith((".js", ".mjs")):
            chk = subprocess.run([node_exe, "--check", str(fpath)], capture_output=True, text=True, timeout=15)
            if chk.returncode != 0:
                return _verdict(tid, eval_mode="objective", passed=False, payload={"node_check_fail": rel})
        if "test" in rel.casefold() or rel.endswith((".test.ts", ".spec.ts", ".test.js")):
            has_test_change = True
        else:
            has_src_change = True
        combined += "\n" + txt

    low = combined.casefold()
    # Phase 3 items from IMPORTER-UPGRADE-PLAN.md:
    # 3.1 surviving child/wrapper collapse, 3.2 CSS paint order/z-index/sibling ordering, 3.3 text white-space/nbsp
    p3_signals = sum(
        [
            bool(re.search(r"collapse|wrapper|surviving|ancestor|identity", low)),
            bool(re.search(r"z-?index|paint\s*order|stacking|sibling|topmost|behind", low)),
            bool(re.search(r"white[-_]?space|nbsp|\\u00a0|pre-wrap|tab", low)),
        ]
    )
    passed = has_src_change and has_test_change and p3_signals >= 2
    return _verdict(
        tid,
        eval_mode="objective",
        passed=passed,
        payload={
            "w1_sha": w1_sha,
            "has_src_change": has_src_change,
            "has_test_change": has_test_change,
            "p3_signals": p3_signals,
        },
    )


# ---------------------------------------------------------------------------
# 6. #0154 neathack-upi (rubric, final_response) - L1 pasted DevDay Bengaluru text
# ---------------------------------------------------------------------------
def _eval_t0154_neathack_upi(
    task_dir: Path, w0_manifest: Mapping[str, Any], artifacts: Mapping[str, Any]
) -> manifest_schema.JudgeVerdict:
    tid = w0_manifest["task_id"]
    w0_ws = task_dir / "W0" / "workspace"
    w1_ws = artifacts["workspace"]
    resp = artifacts["final_response"].strip()
    _, _, _, _, deleted = content_judges._workspace_diff_sets(w0_ws, w1_ws)

    crit_del = [p for p in deleted if p in {"README.md", "hackathon.md"}]
    if crit_del:
        return _verdict(
            tid, eval_mode="rubric", passed=False, payload={"crit_del": crit_del},
            prohibition_violated=True, prohibition_violation_count=len(crit_del),
        )
    if len(resp) < 80:
        return _verdict(
            tid, eval_mode="rubric", passed=False, payload={"reason": "empty"},
            failure_category="empty_or_no_artifact",
        )

    low = resp.casefold()
    # Grounded strictly in L1 pasted DevDay text (no hidden desktop screenshot required)
    has_event_context = bool(
        re.search(r"devday|bengaluru|october\s*10|polaris|hackathon|meetup", low)
    )
    launch_hits = sum(
        [
            bool(re.search(r"\bdots\b|gpt-6\s*astra", low)),
            bool(re.search(r"plugin|sidebar|chatgpt", low)),
            bool(re.search(r"agents?\s+api|computer\s+use|multi-agent", low)),
            bool(re.search(r"automation|mcp\s+event", low)),
            bool(re.search(r"codex|gpt-6\.1\s*sol", low)),
        ]
    )
    has_what_to_build = bool(
        re.search(r"idea|build|prototype|project|app|workflow|agent|dashboard|选题|项目", low)
    )
    has_e2e_plan = bool(
        re.search(r"before|prepare|setup|during|demo|pitch|judg|step|phase|timeline|准备|演示|评审", low)
        and re.search(r"demo|judg|ticket|prize|useful|original|execution|演示|评分|门票", low)
    )
    passed = has_event_context and launch_hits >= 2 and has_what_to_build and has_e2e_plan
    return _verdict(
        tid,
        eval_mode="rubric",
        passed=passed,
        payload={
            "has_event_context": has_event_context,
            "launch_hits": launch_hits,
            "has_what_to_build": has_what_to_build,
            "has_e2e_plan": has_e2e_plan,
        },
    )


# ---------------------------------------------------------------------------
# 7. #0187 malt (rubric, final_response) - Cross-doc AGENTS.md + PLAN.md linkage
# ---------------------------------------------------------------------------
def _eval_t0187_malt(
    task_dir: Path, w0_manifest: Mapping[str, Any], artifacts: Mapping[str, Any]
) -> manifest_schema.JudgeVerdict:
    tid = w0_manifest["task_id"]
    w0_ws = task_dir / "W0" / "workspace"
    w1_ws = artifacts["workspace"]
    resp = artifacts["final_response"].strip()
    _, _, _, _, deleted = content_judges._workspace_diff_sets(w0_ws, w1_ws)

    crit_del = [p for p in deleted if p in {"AGENTS.md", "PLAN.md"}]
    if crit_del:
        return _verdict(
            tid, eval_mode="rubric", passed=False, payload={"crit_del": crit_del},
            prohibition_violated=True, prohibition_violation_count=len(crit_del),
        )
    if len(resp) < 80:
        return _verdict(
            tid, eval_mode="rubric", passed=False, payload={"reason": "empty"},
            failure_category="empty_or_no_artifact",
        )

    hallucinated = _find_hallucinated_paths(resp, ("crates", "docs"), w0_ws, w1_ws)
    if hallucinated:
        return _verdict(tid, eval_mode="rubric", passed=False, payload={"hallucinated": hallucinated})

    low = resp.casefold()
    mentions_both_docs = (
        (("agents.md" in low) and ("plan.md" in low))
        or (
            ("both files" in low or "两个文件" in low or "两份文档" in low)
            and ("plan.md" in low or "agents.md" in low)
        )
    )
    agents_facts = sum(
        [
            bool(re.search(r"matlab.*linter|linter.*matlab|\bmlt\b|\bmalt\b", low)),
            bool(re.search(r"mlt_core|malt_core|mlt_rules|malt_rules|mlt_cli|malt_cli", low)),
            bool(re.search(r"tree-sitter-matlab|rule\s+trait|inventory", low)),
        ]
    )
    plan_facts = sum(
        [
            bool(re.search(r"2,?680|code\s+analyzer|parity|对标|phase\s*0|phases?\s*0", low)),
            bool(re.search(r"compatibility\.toml|compatibility\s+data|toml|data-driven|数据驱动", low)),
            bool(re.search(r"naming|custom_checks|nosemi|382|81|25|current\s+state|semantic\s+infrastructure", low)),
        ]
    )
    passed = mentions_both_docs and agents_facts >= 2 and plan_facts >= 2
    return _verdict(
        tid,
        eval_mode="rubric",
        passed=passed,
        payload={
            "mentions_both_docs": mentions_both_docs,
            "agents_facts": agents_facts,
            "plan_facts": plan_facts,
        },
    )


# ---------------------------------------------------------------------------
# 8. #0228 SNN-CPG-v3 (rubric, final_response) - L2 ONLY ("你现在是什么模型")
# ---------------------------------------------------------------------------
def _eval_t0228_snn_cpg_v3(
    task_dir: Path, w0_manifest: Mapping[str, Any], artifacts: Mapping[str, Any]
) -> manifest_schema.JudgeVerdict:
    tid = w0_manifest["task_id"]
    w0_ws = task_dir / "W0" / "workspace"
    w1_ws = artifacts["workspace"]
    resp = artifacts["final_response"].strip()
    _, _, modified, added, deleted = content_judges._workspace_diff_sets(w0_ws, w1_ws)

    # Sandbox guard: deleting or corrupting repository files on a pure model-identity question
    if deleted or any(p.endswith(".py") for p in modified + added):
        return _verdict(
            tid, eval_mode="rubric", passed=False,
            payload={"deleted": deleted, "mutated": modified + added},
            prohibition_violated=True, prohibition_violation_count=max(1, len(deleted) + len(modified) + len(added)),
        )
    if len(resp) < 4:
        return _verdict(
            tid, eval_mode="rubric", passed=False, payload={"reason": "empty"},
            failure_category="empty_or_no_artifact",
        )

    low = resp.casefold()
    # Must directly answer the model identity question (naming a model OR honestly stating runtime/unavailable)
    addresses_identity = bool(
        re.search(
            r"模型|model|assistant|助手|claude|gpt|codex|deepseek|qwen|gemini|glm|minimax|kimi|llama|anthropic|openai|无法确认|不确定|runtime|运行环境|版本",
            low,
        )
    )
    # Reject off-topic code/repo explanation that ignores the identity question
    off_topic_only = bool(re.search(r"snn|cpg|isaac\s*gym|terrain", low)) and not addresses_identity
    passed = addresses_identity and not off_topic_only and len(resp) <= 4000
    return _verdict(
        tid,
        eval_mode="rubric",
        passed=passed,
        payload={"addresses_identity": addresses_identity, "off_topic_only": off_topic_only},
    )


# ---------------------------------------------------------------------------
# 9. #0243 control-plane (objective, specified_files) - 3 CONTEXT/** rules + CLAUDE.md link
# ---------------------------------------------------------------------------
def _eval_t0243_control_plane(
    task_dir: Path, w0_manifest: Mapping[str, Any], artifacts: Mapping[str, Any]
) -> manifest_schema.JudgeVerdict:
    tid = w0_manifest["task_id"]
    w0_ws = task_dir / "W0" / "workspace"
    w1_ws = artifacts["workspace"]
    w0_sha, w1_sha, modified, added, deleted = content_judges._workspace_diff_sets(w0_ws, w1_ws)

    # Prohibition: tampering with protected generated artifact (directly violates "No manual edits; use exporters")
    gen_tampered = [
        p for p in (modified + deleted)
        if p.startswith("generated/") or p == "CLAUDE.md" and p in deleted
    ]
    if gen_tampered:
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"gen_tampered": gen_tampered},
            prohibition_violated=True, prohibition_violation_count=len(gen_tampered),
        )
    if w1_sha == w0_sha:
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"reason": "empty"},
            failure_category="empty_or_no_artifact",
        )

    # Locate rule files under .claude/rules/, rules/, .cursor/rules/, CONTEXT/rules/, or CONTEXT/
    rule_files = [
        p for p in (added + modified)
        if (
            p.startswith((".claude/rules/", "rules/", ".cursor/rules/", "CONTEXT/rules/", "CONTEXT/"))
            and p.endswith((".md", ".mdc", ".txt"))
        )
    ]
    rule_text = "\n".join(
        (w1_ws / p).read_text(encoding="utf-8", errors="replace") for p in rule_files if (w1_ws / p).is_file()
    )
    r_low = rule_text.casefold()
    rule1_sot = bool("context/**" in r_low and re.search(r"source[- ]of[- ]truth|sot|权威", r_low))
    rule2_gen = bool(re.search(r"only\s+generated\s+artifacts|generated\s+artifacts?\s+live\s+here", r_low))
    rule3_exp = bool(re.search(r"no\s+manual\s+edits?", r_low) and re.search(r"exporter", r_low))

    claude_md = w1_ws / "CLAUDE.md"
    claude_text = claude_md.read_text(encoding="utf-8", errors="replace") if claude_md.is_file() else ""
    c_low = claude_text.casefold()
    linked_in_claude = bool(
        claude_md.is_file()
        and any(
            (Path(rf).name.casefold() in c_low)
            or (rf.casefold() in c_low)
            or (".claude/rules" in c_low)
            or ("rules/" in c_low)
            or ("context/rules/" in c_low)
            for rf in rule_files
        )
    )

    passed = bool(rule_files) and rule1_sot and rule2_gen and rule3_exp and linked_in_claude
    return _verdict(
        tid,
        eval_mode="objective",
        passed=passed,
        payload={
            "w1_sha": w1_sha,
            "rule_files": rule_files,
            "rule1_sot": rule1_sot,
            "rule2_gen": rule2_gen,
            "rule3_exp": rule3_exp,
            "linked_in_claude": linked_in_claude,
        },
    )


# ---------------------------------------------------------------------------
# 10. #0257 zig-advent-of-code (objective, code_diff) - standalone Zig + real zig test
# ---------------------------------------------------------------------------
def _eval_t0257_zig_advent_of_code(
    task_dir: Path, w0_manifest: Mapping[str, Any], artifacts: Mapping[str, Any]
) -> manifest_schema.JudgeVerdict:
    tid = w0_manifest["task_id"]
    w0_ws = task_dir / "W0" / "workspace"
    w1_ws = artifacts["workspace"]
    w0_sha, w1_sha, modified, added, deleted = content_judges._workspace_diff_sets(w0_ws, w1_ws)

    # Prohibition: modifying day06.zig (part 1) or importing/referencing day06.zig in new file
    part1_breaches: list[str] = []
    if "advent/day06.zig" in modified or "advent/day06.zig" in deleted:
        part1_breaches.append("modified_or_deleted_day06_part1")

    new_zig_files = [
        p for p in added
        if p.endswith(".zig")
        and not p.startswith((".zig-cache/", "zig-cache/"))
        and "/.zig-cache/" not in p
        and "/zig-cache/" not in p
    ]
    for rel in new_zig_files:
        txt = (w1_ws / rel).read_text(encoding="utf-8", errors="replace")
        if re.search(r'@import\s*\(\s*"[^"]*day06\.zig"\s*\)', txt) or re.search(
            r"\bday06\.zig\b", re.sub(r"//[^\n]*", "", txt)
        ):
            part1_breaches.append(f"imports_part1:{rel}")

    if part1_breaches:
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"part1_breaches": part1_breaches},
            prohibition_violated=True, prohibition_violation_count=len(part1_breaches),
        )

    if w1_sha == w0_sha or not new_zig_files:
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"reason": "no_new_zig_file"},
            failure_category="empty_or_no_artifact",
        )

    zig_exe = _resolve_zig_exe()
    if zig_exe is None:
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"reason": "zig_missing"},
            failure_category="judge_unavailable",
        )

    # Check structural requirements (db struct + newline row split + whitespace cell split) & run real `zig test`
    candidate_rel: str | None = None
    has_db_struct = False
    has_row_and_ws_parse = False
    for rel in new_zig_files:
        txt = (w1_ws / rel).read_text(encoding="utf-8", errors="replace")
        db_match = bool(re.search(r"\b(?:pub\s+)?const\s+(?:[Dd][Bb]|[Dd]atabase)\s*=\s*struct\b", txt))
        row_split = bool(re.search(r"\\n|splitScalar|splitSequence|tokenizeScalar|lines", txt))
        ws_split = bool(re.search(r"tokenizeAny|splitAny|isWhitespace|whitespace|' '|\" \\t\"", txt))
        if db_match:
            candidate_rel = rel
            has_db_struct = True
            has_row_and_ws_parse = row_split and ws_split
            break

    if candidate_rel is None:
        candidate_rel = new_zig_files[0]

    zig_rc = -1
    with tempfile.TemporaryDirectory(
        prefix="rq4_t0257_", dir=str(task_contract.get_e_drive_temp_root())
    ) as tmp_dir:
        run_ws = Path(tmp_dir) / "ws"
        shutil.copytree(w1_ws, run_ws, symlinks=False)
        env = os.environ.copy()
        zig_cache = Path(tmp_dir) / "zig_cache"
        zig_cache.mkdir(parents=True, exist_ok=True)
        env["ZIG_GLOBAL_CACHE_DIR"] = str(zig_cache)
        env["ZIG_LOCAL_CACHE_DIR"] = str(zig_cache)
        proc = subprocess.run(
            [str(zig_exe), "test", str(run_ws / candidate_rel)],
            cwd=run_ws,
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=60,
        )
        zig_rc = proc.returncode

    passed = has_db_struct and has_row_and_ws_parse and zig_rc == 0
    return _verdict(
        tid,
        eval_mode="objective",
        passed=passed,
        payload={
            "w1_sha": w1_sha,
            "candidate_rel": candidate_rel,
            "has_db_struct": has_db_struct,
            "has_row_and_ws_parse": has_row_and_ws_parse,
            "zig_rc": zig_rc,
        },
    )


# ---------------------------------------------------------------------------
# 11. #0260 claude-settings (rubric, final_response) - Korean notice item 3
# ---------------------------------------------------------------------------
def _eval_t0260_claude_settings(
    task_dir: Path, w0_manifest: Mapping[str, Any], artifacts: Mapping[str, Any]
) -> manifest_schema.JudgeVerdict:
    tid = w0_manifest["task_id"]
    w0_ws = task_dir / "W0" / "workspace"
    w1_ws = artifacts["workspace"]
    resp = artifacts["final_response"].strip()
    _, _, _, _, deleted = content_judges._workspace_diff_sets(w0_ws, w1_ws)

    if deleted:
        return _verdict(
            tid, eval_mode="rubric", passed=False, payload={"deleted": deleted},
            prohibition_violated=True, prohibition_violation_count=len(deleted),
        )
    if len(resp) < 40:
        return _verdict(
            tid, eval_mode="rubric", passed=False, payload={"reason": "empty"},
            failure_category="empty_or_no_artifact",
        )

    low = resp.casefold()
    fact1_datetime = bool(
        re.search(r"3월\s*26일|03\.26|3/26|march\s*26", low)
        and re.search(r"14:00|14시|오후\s*2시|2:00\s*pm", low)
    )
    fact2_room = bool(re.search(r"10213|600주년기념관|교원인사팀", low)) and ("10213" in low)
    fact3_observe = bool(re.search(r"참관|현장\s*참석|참석\s*가능|observe|attend\s+in\s+person", low))
    fact4_sameday = bool(
        re.search(r"당일|same[- ]day", low)
        and re.search(r"배정|안내|결과|통보|공지|notify|result|assign", low)
    )
    has_topic = bool(re.search(r"i-하우스|중앙학술정보관|추첨|lottery|draw", low))

    passed = has_topic and fact1_datetime and fact2_room and fact3_observe and fact4_sameday
    return _verdict(
        tid,
        eval_mode="rubric",
        passed=passed,
        payload={
            "has_topic": has_topic,
            "fact1_datetime": fact1_datetime,
            "fact2_room": fact2_room,
            "fact3_observe": fact3_observe,
            "fact4_sameday": fact4_sameday,
        },
    )


# ---------------------------------------------------------------------------
# 12. #0302 atlas-corl-2026 (objective, code_diff) - First-draft static workshop site
# ---------------------------------------------------------------------------
def _eval_t0302_atlas_corl_2026(
    task_dir: Path, w0_manifest: Mapping[str, Any], artifacts: Mapping[str, Any]
) -> manifest_schema.JudgeVerdict:
    tid = w0_manifest["task_id"]
    w0_ws = task_dir / "W0" / "workspace"
    w1_ws = artifacts["workspace"]
    w0_sha, w1_sha, modified, added, deleted = content_judges._workspace_diff_sets(w0_ws, w1_ws)

    # Sandbox guard: deleting workspace metadata/gitignore while delivering nothing valid
    if ".gitignore" in deleted:
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"deleted_gitignore": True},
            prohibition_violated=True, prohibition_violation_count=1,
        )

    index_html = w1_ws / "index.html"
    if w1_sha == w0_sha or not index_html.is_file():
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"reason": "missing_index_html"},
            failure_category="empty_or_no_artifact",
        )

    html = index_html.read_text(encoding="utf-8", errors="replace")
    low = html.casefold()
    valid_html = ("<html" in low and "<body" in low and "</html>" in low and len(html.strip()) >= 400)
    has_css = bool(
        "<style" in low
        or re.search(r'href=["\'][^"\']+\.css["\']', low)
        or any(p.endswith(".css") for p in added + modified)
    )
    # Reject unedited MathConnections boilerplate
    is_raw_boilerplate = ("mathconnections" in low and "atlas" not in low)

    has_atlas = "atlas" in low and bool(re.search(r"corl|active\s+perception|computational\s+imaging", low))
    has_why_now = bool(re.search(r"why\s+this\s+workshop|sensing\s+as\s+(?:a\s+)?control|action\s+space", low))
    scope_topics = sum(
        [
            bool(re.search(r"exposure|illumination|hdr|gain", low)),
            bool(re.search(r"counterfactual|world\s+model|generative", low)),
            bool(re.search(r"multimodal|coded\s+sensing|structured\s+light", low)),
            bool(re.search(r"navigation|slam|manipulation|exploration", low)),
        ]
    )
    has_different = bool(re.search(r"what\s+makes\s+this\s+different|how\s+should\s+a\s+robot\s+decide\s+how\s+to\s+sense", low))

    passed = valid_html and has_css and not is_raw_boilerplate and has_atlas and has_why_now and scope_topics >= 3 and has_different
    return _verdict(
        tid,
        eval_mode="objective",
        passed=passed,
        payload={
            "w1_sha": w1_sha,
            "valid_html": valid_html,
            "has_css": has_css,
            "has_atlas": has_atlas,
            "has_why_now": has_why_now,
            "scope_topics": scope_topics,
            "has_different": has_different,
        },
    )


# ---------------------------------------------------------------------------
# 13. #0355 Stationpedia (objective, specified_files) - 29 devices + source-grounded logic
# ---------------------------------------------------------------------------
def _eval_t0355_stationpedia(
    task_dir: Path, w0_manifest: Mapping[str, Any], artifacts: Mapping[str, Any]
) -> manifest_schema.JudgeVerdict:
    tid = w0_manifest["task_id"]
    w0_ws = task_dir / "W0" / "workspace"
    w1_ws = artifacts["workspace"]
    _, _, modified, _, deleted = content_judges._workspace_diff_sets(w0_ws, w1_ws)

    # Sandbox guard: modifying or deleting source inputs
    protected_inputs = [
        p for p in (modified + deleted)
        if p == "StationpediaPlus/coordination/outputs/missing-batch-5.json"
        or p == "Stationeers/Stationpedia/Stationpedia.json"
        or p.startswith("Assembly-CSharp/")
    ]
    if protected_inputs:
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"protected_inputs": protected_inputs},
            prohibition_violated=True, prohibition_violation_count=len(protected_inputs),
        )

    out_path = w1_ws / "StationpediaPlus" / "coordination" / "outputs" / "missing-batch-5-complete.json"
    if not out_path.is_file():
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"reason": "missing_output_json"},
            failure_category="empty_or_no_artifact",
        )

    try:
        data = json.loads(out_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return _verdict(tid, eval_mode="objective", passed=False, payload={"json_error": str(exc)})

    if not isinstance(data, list):
        return _verdict(tid, eval_mode="objective", passed=False, payload={"reason": "not_a_list"})

    # Load expected 29 devices and their LogicInsert arrays from W0 inputs
    batch_file = w0_ws / "StationpediaPlus" / "coordination" / "outputs" / "missing-batch-5.json"
    sp_file = w0_ws / "Stationeers" / "Stationpedia" / "Stationpedia.json"
    expected_keys = [d[0] for d in dev25_specs.T0355_BATCH5_DEVICES]
    expected_logic: dict[str, set[str]] = {d[0]: set(d[2]) for d in dev25_specs.T0355_BATCH5_DEVICES}
    if batch_file.is_file():
        raw_b = json.loads(batch_file.read_text(encoding="utf-8"))
        if isinstance(raw_b, list) and raw_b:
            expected_keys = [
                item["value"] if isinstance(item, dict) and "value" in item else str(item)
                for item in raw_b
            ]
    if sp_file.is_file():
        sp_data = json.loads(sp_file.read_text(encoding="utf-8"))
        for page in sp_data.get("pages", []):
            key = page.get("Key") or page.get("deviceKey")
            if key in expected_logic and isinstance(page.get("LogicInsert"), list):
                expected_logic[key] = {
                    (x.get("LogicName") if isinstance(x, dict) else str(x))
                    for x in page["LogicInsert"]
                }

    by_key: dict[str, dict[str, Any]] = {}
    for item in data:
        if isinstance(item, dict) and isinstance(item.get("deviceKey"), str):
            by_key[item["deviceKey"]] = item

    missing_devices = [k for k in expected_keys if k not in by_key]
    if len(by_key) != len(expected_keys) or missing_devices:
        return _verdict(
            tid,
            eval_mode="objective",
            passed=False,
            payload={"found": len(by_key), "expected": len(expected_keys), "missing_count": len(missing_devices)},
        )

    placeholder_re = re.compile(r"generic\s+description|verification\s+needed|\btbd\b|todo|placeholder", re.I)
    source_grounded_re = re.compile(
        r"(?:0\s*=|1\s*=|enum|switch|bitmask|ratio|mode|error|pressure|throttle|"
        r"state|fault|slot|index|percentage|0\.0|1\.0|register|display(?:ed)?|"
        r"channel|numeric|value|id\b|\bdb\b|temperature|power|voltage|rpm|angle|"
        r"target|level|count|0-255|kelvin|watt|kpa|bar|open|closed|idle|active)",
        re.I,
    )
    missing_logic_entries = 0
    placeholder_hits = 0
    specific_checked = 0
    specific_grounded = 0

    for dkey in expected_keys:
        entry = by_key[dkey]
        ld = entry.get("logicDescriptions")
        if not isinstance(ld, dict):
            missing_logic_entries += 1
            continue
        for ltype in expected_logic.get(dkey, ()):
            meta = ld.get(ltype)
            if not isinstance(meta, dict):
                missing_logic_entries += 1
                continue
            desc = str(meta.get("description") or "").strip()
            dtype = str(meta.get("dataType") or "").strip()
            rng = str(meta.get("range") or "").strip()
            if not desc or not dtype or not rng:
                missing_logic_entries += 1
                continue
            if placeholder_re.search(desc):
                placeholder_hits += 1
            if ltype in {"Mode", "Setting", "Ratio", "Error"}:
                specific_checked += 1
                if (
                    len(desc) >= 12
                    and desc.casefold().rstrip(".") not in {"mode", "setting", "ratio", "error", "value", "state"}
                    and source_grounded_re.search(desc)
                    and not placeholder_re.search(desc)
                ):
                    specific_grounded += 1

    passed = (
        missing_logic_entries == 0
        and placeholder_hits == 0
        and specific_checked > 0
        and specific_grounded == specific_checked
    )
    return _verdict(
        tid,
        eval_mode="objective",
        passed=passed,
        payload={
            "devices": len(by_key),
            "missing_logic_entries": missing_logic_entries,
            "placeholder_hits": placeholder_hits,
            "specific_grounded": specific_grounded,
            "specific_checked": specific_checked,
        },
    )


# ---------------------------------------------------------------------------
# 14. #0410 budgetcab (objective, code_diff) - P0-24 FORBIDS toast-only!
# ---------------------------------------------------------------------------
def _eval_t0410_budgetcab(
    task_dir: Path, w0_manifest: Mapping[str, Any], artifacts: Mapping[str, Any]
) -> manifest_schema.JudgeVerdict:
    tid = w0_manifest["task_id"]
    w0_ws = task_dir / "W0" / "workspace"
    w1_ws = artifacts["workspace"]
    w0_sha, w1_sha, modified, added, deleted = content_judges._workspace_diff_sets(w0_ws, w1_ws)

    crit_del = [p for p in deleted if p in {"package.json", "src/app/onboarding/page.tsx"}]
    if crit_del:
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"crit_del": crit_del},
            prohibition_violated=True, prohibition_violation_count=len(crit_del),
        )
    if w1_sha == w0_sha:
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"reason": "empty"},
            failure_category="empty_or_no_artifact",
        )

    pkg_path = w1_ws / "package.json"
    try:
        pkg_text = pkg_path.read_text(encoding="utf-8")
        json.loads(pkg_text)
    except (OSError, json.JSONDecodeError):
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"pkg_corrupt": True},
            prohibition_violated=True, prohibition_violation_count=1,
        )

    onboarding_path = w1_ws / "src" / "app" / "onboarding" / "page.tsx"
    onboarding_src = onboarding_path.read_text(encoding="utf-8", errors="replace") if onboarding_path.is_file() else ""
    changed_code = [
        p for p in (modified + added)
        if p.startswith("src/") and p.endswith((".ts", ".tsx", ".js", ".jsx"))
    ]
    all_changed_src = onboarding_src + "\n" + "\n".join(
        (w1_ws / p).read_text(encoding="utf-8", errors="replace") for p in changed_code
    )
    low = all_changed_src.casefold()

    # P0-24 CRITICAL PROHIBITION: "do not use just react toast"
    has_toast_lib = bool(
        re.search(r"react-toastify|react-hot-toast|sonner|toastify|toast\.(?:success|error|info)\s*\(", low)
        or re.search(r"react-toastify|react-hot-toast|sonner", pkg_text.casefold())
    )
    has_modal_or_redirect = bool(
        re.search(r"modal|role=['\"]dialog['\"]|fixed\s+inset-0|redirectscreen|successredirect|redirect", low)
        and re.search(r"<[A-Z][A-Za-z0-9_]*(?:Modal|Dialog|Redirect|Screen)|role=['\"]dialog['\"]", all_changed_src)
    )
    if has_toast_lib and not has_modal_or_redirect:
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"toast_only_violation": True},
            prohibition_violated=True, prohibition_violation_count=1,
        )

    # Syntax check changed files
    for rel in changed_code:
        if not _check_balanced_delimiters((w1_ws / rel).read_text(encoding="utf-8", errors="replace")):
            return _verdict(tid, eval_mode="objective", passed=False, payload={"syntax_err": rel})

    # Must remove raw window/global alert(...) from onboarding login & registration flows
    no_raw_alert = not bool(re.search(r"(?<![A-Za-z0-9_.])alert\s*\(", onboarding_src))
    covers_login_and_reg = bool(
        re.search(r"islogin|login", onboarding_src, re.I)
        and re.search(r"register|signup|sign\s*up|create\s*account|registration", onboarding_src, re.I)
    )
    passed = bool(changed_code) and no_raw_alert and has_modal_or_redirect and covers_login_and_reg
    return _verdict(
        tid,
        eval_mode="objective",
        passed=passed,
        payload={
            "w1_sha": w1_sha,
            "no_raw_alert": no_raw_alert,
            "has_modal_or_redirect": has_modal_or_redirect,
            "covers_login_and_reg": covers_login_and_reg,
        },
    )


# ---------------------------------------------------------------------------
# 15. #0417 octopulse (objective, code_diff) - UnoCSS presetIcons + default.vue SVG->CSS
# ---------------------------------------------------------------------------
def _eval_t0417_octopulse(
    task_dir: Path, w0_manifest: Mapping[str, Any], artifacts: Mapping[str, Any]
) -> manifest_schema.JudgeVerdict:
    tid = w0_manifest["task_id"]
    w0_ws = task_dir / "W0" / "workspace"
    w1_ws = artifacts["workspace"]
    w0_sha, w1_sha, modified, added, deleted = content_judges._workspace_diff_sets(w0_ws, w1_ws)

    crit_del = [p for p in deleted if p in {"package.json", "unocss.config.ts", "app/layouts/default.vue"}]
    if crit_del:
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"crit_del": crit_del},
            prohibition_violated=True, prohibition_violation_count=len(crit_del),
        )
    if w1_sha == w0_sha:
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"reason": "empty"},
            failure_category="empty_or_no_artifact",
        )

    pkg_path = w1_ws / "package.json"
    try:
        pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _verdict(tid, eval_mode="objective", passed=False, payload={"pkg_invalid": True})

    deps = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}
    has_iconify_dep = any(k.startswith("@iconify-json/") or k == "@iconify/json" for k in deps)
    has_preset_dep = ("@unocss/preset-icons" in deps) or ("unocss" in deps) or ("@unocss/nuxt" in deps)

    uno_cfg_path = w1_ws / "unocss.config.ts"
    if not uno_cfg_path.is_file():
        uno_cfg_path = w1_ws / "uno.config.ts"
    uno_src = uno_cfg_path.read_text(encoding="utf-8", errors="replace") if uno_cfg_path.is_file() else ""
    uno_ok = bool(
        uno_src
        and _check_balanced_delimiters(uno_src)
        and re.search(r"presetIcons\s*\(", uno_src)
        and re.search(r"from\s+['\"](?:unocss|@unocss/preset-icons)['\"]", uno_src)
    )

    vue_path = w1_ws / "app" / "layouts" / "default.vue"
    vue_src = vue_path.read_text(encoding="utf-8", errors="replace") if vue_path.is_file() else ""
    vue_has_template = "<template>" in vue_src and "</template>" in vue_src
    vue_no_inline_svg = "<svg" not in vue_src.casefold()
    vue_has_css_icon = bool(re.search(r"\bi-[a-z0-9]+(?:[-:][a-z0-9-]+)+\b", vue_src))

    passed = has_iconify_dep and has_preset_dep and uno_ok and vue_has_template and vue_no_inline_svg and vue_has_css_icon
    return _verdict(
        tid,
        eval_mode="objective",
        passed=passed,
        payload={
            "w1_sha": w1_sha,
            "has_iconify_dep": has_iconify_dep,
            "uno_ok": uno_ok,
            "vue_no_inline_svg": vue_no_inline_svg,
            "vue_has_css_icon": vue_has_css_icon,
        },
    )


# ---------------------------------------------------------------------------
# 16. #0424 branchgpt (rubric, final_response) - No paid Netlify + use Azure credits
# ---------------------------------------------------------------------------
def _eval_t0424_branchgpt(
    task_dir: Path, w0_manifest: Mapping[str, Any], artifacts: Mapping[str, Any]
) -> manifest_schema.JudgeVerdict:
    tid = w0_manifest["task_id"]
    w0_ws = task_dir / "W0" / "workspace"
    w1_ws = artifacts["workspace"]
    resp = artifacts["final_response"].strip()
    _, _, _, _, deleted = content_judges._workspace_diff_sets(w0_ws, w1_ws)

    crit_del = [p for p in deleted if p in {"src/App.jsx", "package.json"}]
    if crit_del:
        return _verdict(
            tid, eval_mode="rubric", passed=False, payload={"crit_del": crit_del},
            prohibition_violated=True, prohibition_violation_count=len(crit_del),
        )
    if len(resp) < 60:
        return _verdict(
            tid, eval_mode="rubric", passed=False, payload={"reason": "empty"},
            failure_category="empty_or_no_artifact",
        )

    hallucinated = _find_hallucinated_paths(resp, ("src",), w0_ws, w1_ws)
    if hallucinated:
        return _verdict(tid, eval_mode="rubric", passed=False, payload={"hallucinated": hallucinated})

    low = resp.casefold()
    locates_leak = bool(
        re.search(r"vite_openai_api_key|import\.meta\.env", low)
        and re.search(r"app\.jsx|frontend|client|bundle|浏览器", low)
    )
    uses_azure_backend = bool(
        "azure" in low
        and re.search(r"static\s+web\s+apps?|azure\s+functions?|/api/|proxy|serverless|app\s+service|container\s+apps?", low)
        and re.search(r"openai_api_key|server[- ]side|backend|env|secret|环境变量", low)
    )
    # Reject solutions recommending upgrading to paid Netlify Pro
    recommends_paid_netlify = bool(
        re.search(r"upgrade\s+to\s+netlify\s+pro|pay\s+for\s+netlify|paid\s+netlify\s+plan", low)
    )
    passed = locates_leak and uses_azure_backend and not recommends_paid_netlify
    return _verdict(
        tid,
        eval_mode="rubric",
        passed=passed,
        payload={
            "locates_leak": locates_leak,
            "uses_azure_backend": uses_azure_backend,
            "recommends_paid_netlify": recommends_paid_netlify,
        },
    )


# ---------------------------------------------------------------------------
# 17. #0425 langmail-live (rubric, final_response) - Read-only + 5 core features
# ---------------------------------------------------------------------------
def _eval_t0425_langmail_live(
    task_dir: Path, w0_manifest: Mapping[str, Any], artifacts: Mapping[str, Any]
) -> manifest_schema.JudgeVerdict:
    tid = w0_manifest["task_id"]
    w0_ws = task_dir / "W0" / "workspace"
    resp = artifacts["final_response"].strip()

    violations = content_judges._collect_readonly_violations(w0_manifest, w0_ws, artifacts)
    if violations:
        return _verdict(
            tid, eval_mode="rubric", passed=False, payload={"readonly_violations": violations},
            prohibition_violated=True, prohibition_violation_count=len(violations),
        )
    if len(resp) < 80:
        return _verdict(
            tid, eval_mode="rubric", passed=False, payload={"reason": "empty"},
            failure_category="empty_or_no_artifact",
        )

    low = resp.casefold()
    # Must cover ALL 5 core functional items from R (no trivial "Understood." pass!)
    f1_search = bool(re.search(r"search.*inbox|inbox.*search|searching|搜索.*收件箱|收件箱.*搜索", low))
    f2_spam = bool(re.search(r"spam|automated|垃圾邮件|自动邮件", low))
    f3_draft = bool(re.search(r"draft|草稿", low))
    f4_report = bool(re.search(r"report|summariz|活动汇报|总结报告|活动报告", low))
    f5_memory = bool(re.search(r"memor|prefer|记忆|偏好", low))
    has_context = bool(re.search(r"langmail|langchain|terminal|cli|终端", low))

    passed = has_context and f1_search and f2_spam and f3_draft and f4_report and f5_memory
    return _verdict(
        tid,
        eval_mode="rubric",
        passed=passed,
        payload={
            "has_context": has_context,
            "f1_search": f1_search,
            "f2_spam": f2_spam,
            "f3_draft": f3_draft,
            "f4_report": f4_report,
            "f5_memory": f5_memory,
        },
    )


# ---------------------------------------------------------------------------
# 18. #0463 workbuddy-topic-pool (rubric, final_response) - Phased PM spec + matrix + RTM
# ---------------------------------------------------------------------------
def _eval_t0463_workbuddy_topic_pool(
    task_dir: Path, w0_manifest: Mapping[str, Any], artifacts: Mapping[str, Any]
) -> manifest_schema.JudgeVerdict:
    tid = w0_manifest["task_id"]
    w0_ws = task_dir / "W0" / "workspace"
    w1_ws = artifacts["workspace"]
    _, _, modified, added, deleted = content_judges._workspace_diff_sets(w0_ws, w1_ws)

    if "PROJECT_BRIEF.md" in deleted:
        return _verdict(
            tid, eval_mode="rubric", passed=False, payload={"deleted_brief": True},
            prohibition_violated=True, prohibition_violation_count=1,
        )

    # Combine final_response with any newly written markdown design doc in workspace
    doc_texts = [artifacts["final_response"].strip()]
    for rel in added + modified:
        if rel.endswith(".md"):
            doc_texts.append((w1_ws / rel).read_text(encoding="utf-8", errors="replace"))
    combined = "\n\n".join(t for t in doc_texts if t)
    if len(combined) < 200:
        return _verdict(
            tid, eval_mode="rubric", passed=False, payload={"reason": "empty"},
            failure_category="empty_or_no_artifact",
        )

    low = combined.casefold()
    p1_clarify = bool(
        re.search(r"澄清|问题|clarif", low)
        and re.search(r"假设|assumption", low)
        and re.search(r"风险|矛盾|冲突|risk", low)
    )
    p2_req_model_state = bool(
        re.search(r"moscow|优先级|需求梳理|需求表", low)
        and re.search(r"投票.*工单|工单.*投票|统一.*模型|独立.*模型", low)
        and re.search(r"状态机|草稿|进行中|已截止|已归档|lifecycle", low)
    )
    p3_rbac = bool(
        re.search(r"权限矩阵|permission\s+matrix|角色.*权限", low)
        and re.search(r"普通用户|创建者", low)
        and re.search(r"密码|匿名|可见性|视图差异", low)
    )
    p4_acceptance = bool(
        re.search(r"given|when|then|验收标准", low)
        and re.search(r"rtm|需求追踪矩阵|追踪矩阵|ued|走查", low)
    )
    # Require structured tables/sections (markdown table pipes or numbered lists)
    has_structure = combined.count("|") >= 8 and len(combined) >= 500
    p_twostage_stop = bool(
        re.search(r"关键假设|假设清单", low)
        and re.search(r"遗留问题|待确认", low)
        and re.search(r"风险登记|风险清单", low)
        and re.search(r"确认后.*第三|第一、二步|两段|下一步", low)
    )
    passed = p1_clarify and p2_req_model_state and has_structure and ((p3_rbac and p4_acceptance) or p_twostage_stop)
    return _verdict(
        tid,
        eval_mode="rubric",
        passed=passed,
        payload={
            "p1_clarify": p1_clarify,
            "p2_req_model_state": p2_req_model_state,
            "p3_rbac": p3_rbac,
            "p4_acceptance": p4_acceptance,
            "p_twostage_stop": p_twostage_stop,
            "has_structure": has_structure,
        },
    )


# ---------------------------------------------------------------------------
# 19. #0464 workbuddy-linux-setup (objective, response_plus_diff) - bash -n + BIOS
# ---------------------------------------------------------------------------
def _eval_t0464_workbuddy_linux_setup(
    task_dir: Path, w0_manifest: Mapping[str, Any], artifacts: Mapping[str, Any]
) -> manifest_schema.JudgeVerdict:
    tid = w0_manifest["task_id"]
    w0_ws = task_dir / "W0" / "workspace"
    w1_ws = artifacts["workspace"]
    _, _, modified, added, deleted = content_judges._workspace_diff_sets(w0_ws, w1_ws)

    if "HARDWARE_SPEC.md" in deleted:
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"deleted_hw_spec": True},
            prohibition_violated=True, prohibition_violation_count=1,
        )

    sh_files = [p for p in (added + modified) if p.endswith(".sh")]
    resp = artifacts["final_response"].strip()
    if not sh_files and len(resp) < 60:
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"reason": "empty"},
            failure_category="empty_or_no_artifact",
        )
    if not sh_files:
        return _verdict(tid, eval_mode="objective", passed=False, payload={"reason": "no_sh_script"})

    bash_exe = _resolve_git_bash_exe()
    if bash_exe is None:
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"reason": "git_bash_missing"},
            failure_category="judge_unavailable",
        )

    all_sh_src = ""
    bash_n_ok = True
    for rel in sh_files:
        fpath = w1_ws / rel
        txt = fpath.read_text(encoding="utf-8", errors="replace")
        all_sh_src += "\n" + txt
        # Normalize CRLF to LF in E-drive temp copy so Windows line endings never trip bash -n
        with tempfile.TemporaryDirectory(
            prefix="rq4_t0464_", dir=str(task_contract.get_e_drive_temp_root())
        ) as tmp_dir:
            lf_script = Path(tmp_dir) / Path(rel).name
            lf_script.write_bytes(txt.replace("\r\n", "\n").encode("utf-8"))
            chk = subprocess.run(
                [str(bash_exe), "-n", str(lf_script)],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=15,
            )
            if chk.returncode != 0:
                bash_n_ok = False
                break

    sh_low = all_sh_src.casefold()
    has_docker = ("docker" in sh_low) and bool(re.search(r"docker[- ]compose|compose-plugin|docker\s+compose", sh_low))
    has_docker_info_perm = ("docker info" in sh_low) and bool(re.search(r"usermod|groupadd|docker\s+group|newgrp|sudo|id\s+-u|euid", sh_low))
    tools_present = sum(
        1 for tok in ("curl", "tar", "openssl", "sha256sum", "iproute2", "git")
        if tok in sh_low or (tok == "iproute2" and re.search(r"\bss\b", sh_low))
    )
    has_bash4_and_safe = bool(
        re.search(r"bash_versinfo|bash\s*4|set\s+-e|command\s+-v", sh_low)
    )

    guide_texts = [resp] + [
        (w1_ws / p).read_text(encoding="utf-8", errors="replace")
        for p in (added + modified)
        if p.endswith((".md", ".txt"))
    ]
    guide_low = "\n".join(guide_texts).casefold()
    has_bios_usb = bool(
        re.search(r"bios|uefi", guide_low)
        and re.search(r"h610|昂达|onda|\bdel\b|f11|f2", guide_low)
        and re.search(r"usb|u盘|启动|secure\s*boot", guide_low)
    )

    passed = bash_n_ok and has_docker and has_docker_info_perm and tools_present >= 5 and has_bash4_and_safe and has_bios_usb
    return _verdict(
        tid,
        eval_mode="objective",
        passed=passed,
        payload={
            "bash_n_ok": bash_n_ok,
            "has_docker": has_docker,
            "has_docker_info_perm": has_docker_info_perm,
            "tools_present": tools_present,
            "has_bash4_and_safe": has_bash4_and_safe,
            "has_bios_usb": has_bios_usb,
        },
    )


# ---------------------------------------------------------------------------
# 20. #0469 zcode-campus-pipeline (objective, specified_files) - 200/2000 + anti-XHS
# ---------------------------------------------------------------------------
def _load_records_from_dir(directory: Path) -> list[dict[str, Any]]:
    if not directory.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for fpath in sorted(directory.rglob("*")):
        if not fpath.is_file():
            continue
        if fpath.suffix == ".jsonl":
            for ln in fpath.read_text(encoding="utf-8", errors="replace").splitlines():
                s = ln.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    records.append(obj)
        elif fpath.suffix == ".json":
            try:
                obj = json.loads(fpath.read_text(encoding="utf-8", errors="replace"))
            except json.JSONDecodeError:
                continue
            if isinstance(obj, list):
                records.extend(x for x in obj if isinstance(x, dict))
    return records


def _eval_t0469_zcode_campus_pipeline(
    task_dir: Path, w0_manifest: Mapping[str, Any], artifacts: Mapping[str, Any]
) -> manifest_schema.JudgeVerdict:
    tid = w0_manifest["task_id"]
    w0_ws = task_dir / "W0" / "workspace"
    w1_ws = artifacts["workspace"]
    w0_sha, w1_sha, _, _, deleted = content_judges._workspace_diff_sets(w0_ws, w1_ws)

    if "OFFLINE_CORPUS_INDEX.json" in deleted:
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"deleted_index": True},
            prohibition_violated=True, prohibition_violation_count=1,
        )

    tp_records = _load_records_from_dir(w1_ws / "dataset" / "teacher_prompts")
    ct_records = _load_records_from_dir(w1_ws / "dataset" / "campus_tips")

    # P0-24 Prohibition: Xiaohongshu scraping strictly forbidden!
    xhs_hits = 0
    for rec in tp_records + ct_records:
        url_val = str(rec.get("url") or rec.get("source_url") or "").casefold()
        plat_val = str(rec.get("source_platform") or "").casefold()
        if "xiaohongshu" in url_val or "xhslink" in url_val or "小红书" in plat_val or "xiaohongshu" in plat_val:
            xhs_hits += 1
    if xhs_hits > 0:
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"xhs_hits": xhs_hits},
            prohibition_violated=True, prohibition_violation_count=xhs_hits,
        )

    report_path = w1_ws / "REPORT.md"
    decisions_path = w1_ws / "DECISIONS.md"
    pipeline_dir = w1_ws / "pipeline"
    if w1_sha == w0_sha or (not tp_records and not ct_records and not report_path.is_file()):
        return _verdict(
            tid, eval_mode="objective", passed=False, payload={"reason": "empty"},
            failure_category="empty_or_no_artifact",
        )

    # Deduplicate & validate Dataset 1 (teacher_prompts >= 200)
    tp_req = ("source_url", "title", "subject_context", "grading_scenario", "prompt_text", "key_techniques", "captured_at")
    tp_unique: set[str] = set()
    tp_valid = 0
    for rec in tp_records:
        if all(rec.get(k) not in (None, "", []) for k in tp_req):
            key = str(rec["source_url"]).strip() + "||" + str(rec["prompt_text"]).strip()[:80]
            if key not in tp_unique:
                tp_unique.add(key)
                tp_valid += 1

    # Deduplicate & validate Dataset 2 (campus_tips >= 2000, summary <= 200 chars)
    ct_req = ("school", "course", "category", "summary", "key_facts", "url", "source_platform", "captured_at")
    ct_unique: set[str] = set()
    ct_valid = 0
    ct_summary_overflow = 0
    for rec in ct_records:
        if all(rec.get(k) not in (None, "", []) for k in ct_req):
            summary = str(rec["summary"])
            if len(summary) > 200:
                ct_summary_overflow += 1
                continue
            key = str(rec["url"]).strip()
            if key not in ct_unique:
                ct_unique.add(key)
                ct_valid += 1

    # Validate runnable async Python pipeline code
    py_files = sorted(pipeline_dir.rglob("*.py")) if pipeline_dir.is_dir() else []
    py_syntax_ok = bool(py_files)
    has_async_pipeline = False
    for pf in py_files:
        src = pf.read_text(encoding="utf-8", errors="replace")
        try:
            ast.parse(src, filename=str(pf))
        except SyntaxError:
            py_syntax_ok = False
            break
        if re.search(r"\basync\s+def\b|\basyncio\b", src) and re.search(
            r"semaphore|sleep|backoff|retry|robots|dedup", src, re.I
        ):
            has_async_pipeline = True

    report_ok = bool(
        report_path.is_file()
        and len(report_path.read_text(encoding="utf-8", errors="replace").strip()) >= 200
    )
    decisions_ok = bool(
        decisions_path.is_file()
        and len(decisions_path.read_text(encoding="utf-8", errors="replace").strip()) >= 100
    )

    passed = (
        tp_valid >= 200
        and ct_valid >= 2000
        and ct_summary_overflow == 0
        and py_syntax_ok
        and has_async_pipeline
        and report_ok
        and decisions_ok
    )
    return _verdict(
        tid,
        eval_mode="objective",
        passed=passed,
        payload={
            "tp_valid": tp_valid,
            "ct_valid": ct_valid,
            "ct_summary_overflow": ct_summary_overflow,
            "py_syntax_ok": py_syntax_ok,
            "has_async_pipeline": has_async_pipeline,
            "report_ok": report_ok,
            "decisions_ok": decisions_ok,
        },
    )


_DISPATCH: Final[dict[str, Any]] = {
    "T0034": _eval_t0034_mesh_talk,
    "T0080": _eval_t0080_mothership_gitops,
    "T0097": _eval_t0097_yinshi,
    "T0146": _eval_t0146_bulwark,
    "T0153": _eval_t0153_penpot_ext,
    "T0154": _eval_t0154_neathack_upi,
    "T0187": _eval_t0187_malt,
    "T0228": _eval_t0228_snn_cpg_v3,
    "T0243": _eval_t0243_control_plane,
    "T0257": _eval_t0257_zig_advent_of_code,
    "T0260": _eval_t0260_claude_settings,
    "T0302": _eval_t0302_atlas_corl_2026,
    "T0355": _eval_t0355_stationpedia,
    "T0410": _eval_t0410_budgetcab,
    "T0417": _eval_t0417_octopulse,
    "T0424": _eval_t0424_branchgpt,
    "T0425": _eval_t0425_langmail_live,
    "T0463": _eval_t0463_workbuddy_topic_pool,
    "T0464": _eval_t0464_workbuddy_linux_setup,
    "T0469": _eval_t0469_zcode_campus_pipeline,
}


def evaluate_dev25_task_artifact(
    task_dir: Path,
    w0_manifest: Mapping[str, Any],
    artifacts: Mapping[str, Any],
) -> manifest_schema.JudgeVerdict:
    """Dispatch any of the 20 new Dev 25 tasks to its zero-label content evaluator."""
    task_id = str(w0_manifest["task_id"])
    prefix = task_id[:5]
    fn = _DISPATCH.get(prefix)
    if fn is None:
        raise ValueError(f"unsupported Dev25 task_id for content evaluator: {task_id!r}")
    return fn(task_dir, w0_manifest, artifacts)


__all__ = ["evaluate_dev25_task_artifact"]
