"""Operational envelopes and observation semantics from native recorded tools.

Patterns describe Codex/OpenCode/Copilot shell, edit and business-tool records;
none of these functions consumes labels or makes a redundancy decision.
"""

from __future__ import annotations

import json
import posixpath
import re
from pathlib import Path

from src.engine.semantics.shell_words import _shell_apply_patch

ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


TRUNC = re.compile(
    r"(?i)output (?:was )?truncated|truncated.{0,20}(?:characters|lines|tokens)|\[.{0,10}lines omitted|content omitted"
)


SHELL = re.compile(
    r"(?i)^(?:bash|powershell|exec_command|run_command|run_in_terminal|shell_command|shell|terminal|execute|exec|codemode)$"
)


READ = re.compile(r"(?i)^(?:read|read_file|readfile|view_file|view|cat|file_read)$")


EDIT = re.compile(r"(?i)(?:edit|replace|apply_patch|str_replace)")


WRITE = re.compile(
    r"(?i)(?:write|edit|replace|patch|create_file|delete|remove|mkdir|rmdir|^cp$|^mv$|^echo$|^touch$)"
)


ENV = re.compile(
    r"(?i)rate.?limit|too many requests|timed? ?out|timeout|connection (?:reset|refused)|network (?:is )?unreachable|user (?:cancel|interrupt)|cancelled by|canceled by|TLS handshake|temporary failure|\bENOTFOUND\b|ECONN|429|502 Bad Gateway|503 Service Unavailable"
)


ERRORLINE = re.compile(
    r"(?i)(?:^|\n)\s*(?:<tool_use_error>|Error:|ERROR while calling tool:|Script failed|Script error:|Encountered error in step execution:|apply_patch verification failed:|Could not find (?:oldString|edits\[|the exact text)|Found \d+ (?:occurrences|matches)|Cannot use write|No active run matched|Offset \d+ is beyond|Semantic workspace search is not|No replacement was performed|String replacement failed|File .{0,250} not found|File not found:|The edit tool was called with invalid|TDD Guard|STE check error:|No red test evidence)"
)


DIAG = re.compile(
    r"(?im)^\s*(?:(?:/[^\n:]+/)?(?:ba|z|fi)?sh(?::\s*line \d+)?(?:\:\d+)?\:|\(eval\):\d+:|(?:cat|sed|ls|rg|ugrep|grep|cp|mv|tar|head|tail|chmod|python\d*)\:|fatal\:|(?:\w*Error|\w*Exception)\:|npm (?:error|ERR!)|error: (?:unexpected|unknown|unrecognized|pathspec)|Not connected\. Run|.*FullyQualifiedErrorId\s*:|.*CategoryInfo\s*:)"
)


def args_of(e):
    a = e.get("arguments")
    if isinstance(a, dict):
        return a
    raw = e.get("arguments_raw")
    if isinstance(raw, str):
        try:
            a = json.loads(raw)
            if isinstance(a, dict):
                return a
        except ValueError:
            pass
    return {}


def command_of(e):
    a = args_of(e)
    for k in ["CommandLine", "cmd", "command", "code", "input"]:
        if isinstance(a.get(k), str) and (
            k != "command" or SHELL.search(e.get("tool_name_raw") or "")
        ):
            return a[k]
    if (e.get("tool_name_raw") or "").lower() in ("exec", "apply_patch") and not a:
        return e.get("arguments_raw") or ""
    return ""


def normalized_path(s, cwd=""):
    s = str(s).strip().strip("`\"'").replace("\\", "/")
    if not s:
        return ""
    if s.startswith(("http:", "https:")):
        return s
    if not s.startswith("/") and not re.match(r"^[A-Za-z]:/", s) and cwd:
        s = cwd.rstrip("/") + "/" + s
    s = posixpath.normpath(s)
    if re.match(r"^[A-Za-z]:/", s):
        s = s.casefold()
    return s


def explicit_paths(a, raw=""):
    out = []
    for k in [
        "file_path",
        "filePath",
        "path",
        "Path",
        "AbsolutePath",
        "TargetFile",
        "file_name",
        "source",
        "dir_name",
        "folder",
    ]:
        if isinstance(a.get(k), str):
            out.append(a[k])
    for m in re.finditer(
        r"(?m)^\*\*\* (?:Update|Add|Delete) File: (.+)$",
        a.get("patchText") or a.get("patch") or raw,
    ):
        out.append(m[1].strip())
    return list(dict.fromkeys(out))


def walk(x):
    if isinstance(x, dict):
        yield x
        for v in x.values():
            if isinstance(v, (dict, list)):
                yield from walk(v)
    elif isinstance(x, list):
        for v in x:
            yield from walk(v)


def errornorm(text):
    lines = [
        x.strip()
        for x in text.splitlines()
        if x.strip()
        and not re.search(
            r"(?i)Wall time|chunk_id|original_token_count|Output:|Completed At:|Created At:",
            x,
        )
    ]
    s = " ".join(lines)[:2500].casefold()
    s = re.sub(r"https?://\S+", "<url>", s)
    s = re.sub(r"(?:[a-z]:[\\/]|/)[^\s'\"`:,;)}]+", "<path>", s)
    s = re.sub(r"\b[0-9a-f]{8}-[0-9a-f-]{20,}\b", "<id>", s)
    s = re.sub(r"\b\d+(?:\.\d+)?\b", "<n>", s)
    return re.sub(r"\s+", " ", s).strip()[:600]


_FOCUS_WRAPPER = re.compile(
    r"(?i)Wall time|chunk_id|original_token_count|^Output:|Completed At:"
    r"|Created At:|The command exited|Command exited|Process exited"
)


def error_focus(body):
    """The failure's own words minus transport wrappers; concrete values kept.

    Unlike errornorm this keeps ids, paths and numbers so two failures can be
    compared on the element each named.
    """
    lines = [
        x.strip()
        for x in (body or "").splitlines()
        if x.strip() and not _FOCUS_WRAPPER.search(x)
    ]
    return re.sub(r"\s+", " ", " ".join(lines)).casefold().strip()[:600]


def rejected_elements(args, command):
    """Concrete values a call carries: argument values and command tokens."""
    out = set()

    def add(value):
        v = value.strip().casefold()
        if len(v) >= 4:
            out.add(v)
            out.update(c for c in re.split(r"[/\\]", v) if len(c) >= 4)

    def visit(value):
        if isinstance(value, dict):
            for val in value.values():
                visit(val)
        elif isinstance(value, list):
            for val in value:
                visit(val)
        elif isinstance(value, str):
            add(value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            out.add(str(value))

    visit(args or {})
    tokens = set((command or "").split())
    out.update(t for t in tokens if len(t) >= 4 and not t.startswith("-"))
    out.update(
        c
        for t in tokens
        for c in re.split(r"[/\\]", t)
        if len(c) >= 3 and not c.startswith("-")
    )
    return sorted(out)


_GENERIC_ERROR_WORDS = {
    "error", "failed", "exit", "code", "with", "output", "command", "term",
    "recognized", "cmdlet", "objectnotfound", "categoryinfo", "line", "char",
    "invalid", "path", "unable", "adding", "files", "fatal", "file", "name",
    "exception", "script", "operable", "program", "spelling", "correct",
    "check", "verify", "included", "string", "fullyqualifiederrorid",
    "commandnotfoundexception", "position", "parameter", "argument", "found",
    "such", "directory", "permission", "denied", "cannot", "not", "the",
    "that", "this", "from", "were", "been", "have", "will", "does", "exist",
    "already", "still", "only", "when", "try", "again", "please", "note",
    "stdout", "stderr", "stdin",
}


def error_named(body):
    """Elements the failure text names, minus generic error vocabulary."""
    return sorted(
        {t for t in re.split(r"[^a-z0-9_]+", (body or "").casefold()) if len(t) >= 4}
        - _GENERIC_ERROR_WORDS
    )


_ERROR_FILE = re.compile(
    r"[a-z0-9_][a-z0-9_\-]*(?:\.[a-z0-9_]+)+", re.IGNORECASE
)


def error_files(body):
    """Filename-shaped tokens (name.ext) the failure body names anywhere.

    error_focus truncates the body, so a failing-test footer naming the file
    under test falls outside it; the answering-write check needs the file
    name the failure actually printed. Requiring a dotted shape keeps
    version numbers and bare words out.
    """
    return sorted(
        {
            m.group(0).casefold()
            for m in _ERROR_FILE.finditer(body or "")
            if len(m.group(0)) >= 5 and not m.group(0)[0].isdigit()
        }
    )


_GENERIC_PATH_WORDS = {
    "home", "users", "user", "runner", "workspace", "worktree", "worktrees",
    "tmp", "var", "opt", "srv", "mnt", "data", "root", "usr", "lib", "src",
    "dist", "bin", "etc", "nix", "store", "project", "projects", "code",
    "repo", "repos", "documents", "downloads", "desktop", "windows",
    "node_modules", "packages", "cli", "app", "build", "output", "index",
}


def nonpath_tokens(focus):
    """Tokens >=4 chars appearing in `focus` outside a path context — not
    immediately preceded or followed by a path separator. An element an
    error names (a session id, a parameter) shows up bare; a worktree the
    command happens to run under shows up only inside /-delimited paths."""
    out = set()
    for m in re.finditer(r"[a-z0-9_]{4,}", focus or ""):
        prev = focus[m.start() - 1] if m.start() else ""
        nxt = focus[m.end()] if m.end() < len(focus) else ""
        if prev not in "/\\" and nxt not in "/\\":
            out.add(m.group(0))
    return out


def subject_components(subject):
    """Non-generic components of the subject path a failure names."""
    return {
        c.casefold()
        for c in re.split(r"[/\\]", subject or "")
        if len(c) >= 4
    } - _GENERIC_PATH_WORDS


def rawtext(e):
    value = e.get("content") or ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def canon(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def safe(value, n=180):
    return str(value)[:n]


def _base_reason(s, e):
    a = args_of(e)
    tool = e.get("tool_name_raw") or ""
    cmd = command_of(e)
    rules = [
        (
            "read_required",
            r"file has not been read|read it first before|must (?:be )?read.{0,30}before",
        ),
        ("stale_read", r"modified since read"),
        (
            "replace_absent",
            r"could not find.{0,90}(?:oldstring|oldtext|exact text|edits\[)|(?:target content|old.?str(?:ing)?).{0,30}not found|failed to find expected lines|No replacement was performed|String replacement failed|substring not found",
        ),
        (
            "replace_multiple",
            r"Found \d+ (?:occurrences|matches)|Found multiple matches",
        ),
        (
            "missing_program",
            r"command not found|No module named|ModuleNotFoundError|Cannot find module|CommandNotFoundException|not recognized as (?:the )?name|not recognized as an internal",
        ),
        (
            "missing_resource",
            r"no such file|ENOENT|File not found|File .{0,300} not found|not found for agent|pathspec .*did not match|Not Found \(HTTP 404\)|404: Not Found|not found in archive|not available on date|user id .{0,80}not found",
        ),
        (
            "form",
            r"path not allowed|SchemaError|Missing key|unexpected argument|unrecognized flag|unknown flag|Unknown ID format|invalid option|no matches found:|==.*not found|SyntaxError|syntax error|Invalid view_range|Offset \d+ is beyond|Invalid file pattern|positional parameter",
        ),
        (
            "restriction",
            r"Permission denied|read.only file system|sandbox|This session is isolated in the worktree|TDD Guard|No red test evidence|was not driven by a failing test|without session evidence|Cannot use write to modify|currently disabled by the user|not connected.{0,40}login|not logged in|STE-SENTENCE|STE_GUARD",
        ),
        (
            "state",
            r"already exists|already checked out|Already in a worktree|No active run matched|cannot kill task|Line must be suspended|Non-pending order|not enough balance|does not add up|Number of passengers does not match|new item id should be different|Payment method not found|Credit card not registered|tank capacity|already the root|New item .{0,30}not found|Number of .{0,30} not found|Port \d+ is already in use",
        ),
        (
            "capability",
            r"not currently available|couldn.t complete|could not complete|unavailable|no attribute|This is not the tsc command|does not support",
        ),
        (
            "outcome",
            r"(?:some|all|\d+) tests? failed|test suite failed|assertion(?:error| failed)|expected .{0,80} but (?:got|was|received)|(?:^|\s)FAIL(?:ED|URES)?\b|was thrown running a test|exited with code [1-9]\d*\b[^\n]*\b(?:test|spec)",
        ),
    ]
    reason = next((name for name, pat in rules if re.search(pat, s, re.IGNORECASE)), "other")
    subject = ""
    form = ""
    if reason == "missing_program":
        for pat in [
            r"No module named ['\"]([^'\"]+)",
            r"Cannot find module ['\"]([^'\"]+)",
            r"command not found:\s*([^\s]+)",
            r"([^\s:]+): (?:command )?not found",
            r"^([^:\n ]+)\s*:.*not recognized",
        ]:
            m = re.search(pat, s, re.IGNORECASE | re.MULTILINE)
            if m:
                subject = m[1]
                break
    if reason == "missing_resource":
        for pat in [
            r"(?:cannot (?:copy|move|write to|remove|access|open)|FileNotFoundError:.*No such file or directory:) ['\"]([^'\"]+)",
            r"(?:cat|sed|ugrep: warning|grep|rg): ([^\n:]+): (?:No such|The system)",
            r"File (.+?) not found",
            r"File not found: (.+?)(?:\n|$)",
            r"ENOENT:.*(?:access|stat|open) ['\"]([^'\"]+)",
            r"cd: ['\"]?([^'\"\n:]+)['\"]?: No such",
            r"User ID ['\"]([^'\"]+)",
            r"(?:source=)([^,\s]+)",
            r"pathspec ['\"]([^'\"]+)",
        ]:
            m = re.search(pat, s, re.IGNORECASE | re.MULTILINE)
            if m:
                subject = m[1]
                break
    if reason == "form":
        for pat, prefix in [
            (
                r"(?:unrecognized|unknown|invalid) (?:flag|option)(?: --)?\s*:?\s*['\"]?(--?[\w-]+)",
                "flag:",
            ),
            (r"unexpected argument ['\"]([^'\"]+)", "positional:"),
            (r"Missing key(?:\s*:?\s*[\"\']?)([\w]+)", "required:"),
            (r"Unknown ID format or type", "id_format:"),
            (r"path not allowed in (\w+)", "path:"),
            (r"no matches found:\s*(--[\w-]+=)[^\s]*", "glob:"),
            (r"(==[^\s]*) not found", "equals:"),
            (r"Offset \d+ is beyond", "range:"),
            (r"Invalid view_range", "range:"),
        ]:
            m = re.search(pat, s, re.IGNORECASE)
            if m:
                form = prefix + (m[1] if m.lastindex else "")
                break
        if "SchemaError" in s and not form:
            m = re.search(r"Missing key\s*\n?\s*([\w]+)", s, re.IGNORECASE)
            form = "required:" + m[1] if m else "schema:unknown"
    if not subject:
        paths = explicit_paths(a, e.get("arguments_raw") or "")
        if paths:
            subject = paths[0]
        elif reason == "missing_resource" and re.search(r"HTTP 404|404: Not Found", s):
            m = re.search(r"(?:repos/[^\s\"\']+|https?://[^\s\"\']+)", cmd)
            subject = m[0] if m else ""
    if reason == "restriction":
        if "This session is isolated in the worktree" in s:
            form = "worktree_guard"
        elif re.search(
            r"TDD Guard|red test|failing test|without session evidence", s, re.IGNORECASE
        ):
            form = "tdd_guard"
        elif "Cannot use write to modify" in s:
            form = "plan_directory"
        elif "currently disabled by the user" in s:
            form = "tool_disabled:" + tool
        elif re.search(r"login|logged in|Not connected", s, re.IGNORECASE):
            form = "login_required"
        elif re.search(r"Permission denied", s, re.IGNORECASE):
            form = "permission_denied"
        elif "STE" in s:
            form = "ste_guard"
    if reason in ("read_required", "stale_read", "replace_absent", "replace_multiple"):
        form = reason
    return reason, subject, form


def reason_of(s, e):
    reason, subject, form = _base_reason(s, e)
    if re.search(r"(?i)file or directory not found:", s):
        m = re.search(r"(?i)file or directory not found:\s*([^\s\n]+)", s)
        reason = "missing_resource"
        subject = m[1] if m else ""
    if re.search(r"SchemaError\(Missing key", s):
        m = re.search(r"Missing key\s+at\s*\[\s*[\"\']([^\"\']+)", s)
        reason = "form"
        form = "required:" + m[1] if m else ""
    if re.search(r"validation error.*Payment", s, re.DOTALL) and re.search(
        r"amount\s*\n\s*Field required", s
    ):
        reason = "form"
        form = "required:payment.amount"
    if "CommandNotFoundException" in s:
        m = re.search(r"ObjectNotFound:\s*\(([^:()]+):", s)
        if m:
            reason = "missing_program"
            subject = m[1]
    if (
        re.search(
            r"path .* does not exist|path .* does not exist|path .*not exist|File exists|must be a file",
            s,
            re.IGNORECASE,
        )
        and reason == "other"
    ):
        reason = "state"
    if re.search(r"(?i)Invalid view_range|Offset \d+ is beyond", s):
        reason = "range"
        form = "range"
    if re.search(r"JSON hook.*failed", s, re.IGNORECASE):
        reason = "restriction"
        form = "hook_failed"
    if re.search(r"(?i)Test directory .+ not found", s):
        reason = "missing_resource"
        m = re.search(r"Test directory [\"\']([^\"\']+)", s)
        subject = m[1] if m else ""
    if re.search(r"(?i)not found:.*::|found no collectors", s):
        reason = "test_symbol"
    if re.search(r"(?i)Missing script:", s):
        reason = "script_missing"
        m = re.search(r"Missing script:\s*[\"\']([^\"\']+)", s)
        subject = m[1] if m else ""
    if re.search(r"(?i)no matches found:", s):
        reason = "form"
        m = re.search(r"no matches found:\s*(\S+)", s)
        v = m[1] if m else ""
        form = "shell_glob:" + (
            "--include="
            if v.startswith("--include=")
            else "unquoted_query"
            if "?" in v
            else v
        )
    if re.search(r"(?i)(?:==\S*|=+) not found", s):
        reason = "form"
        form = "shell_equals"
    if re.search(r"(?i)unrecognized flag --include", s):
        reason = "form"
        form = "flag:--include"
    if re.search(r"(?i)unexpected argument", s):
        reason = "form"
        cmd = command_of(e)
        if re.search(r"cargo\s+test", cmd):
            form = "cargo_test_multiple_filters"
        elif re.search(r"cargo\s+insta\s+accept", cmd):
            form = "cargo_insta_accept_positional"
    if re.search(r"not found in archive", s, re.IGNORECASE) and re.search(r"\*", command_of(e)):
        reason = "form"
        form = "tar_literal_glob"
    if re.search(r"SyntaxError.*never closed", s):
        reason = "form"
        form = ""  # equality of this error is not equality of malformed syntax
    if re.search(r"positional parameter cannot be found", s, re.IGNORECASE):
        reason = "form"
        form = "positional_parameter"
    return reason, subject, form


def strip_wrapper(s):
    return re.sub(
        r"(?m)^(?:Created At:|Completed At:|Wall time:|Chunk ID:|Original token count:|Output:|The command exited|Command exited|Process exited).*\n?",
        "",
        s,
    ).strip()


SEARCH = re.compile(r"(?i)(?:^grep$|search|^glob$|^find_files$)")


NATIVE_EXIT = re.compile(
    r"(?im)^\s*(?:(?:The command|Command|Process) exited with code\s*:?[ ]*|Exit code\s*:?\s*)(-?\d+)\b"
)


def is_source_display(cmd):
    # Only a returned source/log/diff viewer. This is a provenance guard, not
    # a per-command failure signature. Real stderr/nonzero status remains valid.
    s = cmd.strip()
    s = re.sub(r"(?is)^cd\s+[^;&\n]+(?:&&|;|\n)\s*", "", s)
    starts = bool(
        re.match(
            r"(?i)(?:git\s+(?:diff|show)\b|cat\s|head\s|tail\s|sed\s+-n\b|(?:rg|grep)\s|Get-Content\b|(?:powershell|pwsh)\s+[^\n]*Get-Content\b)",
            s,
        )
    )
    if not starts:
        return False
    # Executing an interpreter, test/build, or a write after a viewer can fail
    # independently; do not erase such an operation's diagnostics.
    rest = re.split(r"[;\n]|&&|\|\|", s)[1:]
    return not any(
        re.match(
            r"(?i)\s*(?:python\w*|node|npm|pnpm|bun|uv|cargo|go|make|rm|cp|mv|chmod|bash|sh|git\s+(?:commit|push|pull|merge))\b",
            z,
        )
        for z in rest
    )


def root_json(text):
    s = ANSI.sub("", text)
    s = re.sub(
        r"(?m)^(?:Script completed\s*|Wall time\s+[\d.]+\s+seconds\s*|==> text \d+/\d+ <==\s*|Running query on connection[^\n]*\n)",
        "",
        s,
    )
    s = strip_wrapper(s).strip()
    out = []
    dec = json.JSONDecoder()
    while s:
        s = re.sub(r"^==> text \d+/\d+ <==\s*", "", s)
        if not s.startswith(("{", "[")):
            break
        try:
            x, n = dec.raw_decode(s)
        except ValueError:
            break
        out.append(x)
        s = s[n:].strip()
    return out


def result_parts(text, tool):
    parts = [ANSI.sub("", text)]
    codes = []
    flags = []
    if (
        READ.fullmatch(tool)
        or SEARCH.search(tool)
        or re.search(r"(?i)list_dir|find", tool)
    ):
        return parts, codes, flags
    for obj in root_json(text):
        for z in walk(obj):
            for k in ["exit_code", "exitCode", "returncode"]:
                if isinstance(z.get(k), int):
                    codes.append(z[k])
            if (
                z.get("success") is False
                or z.get("isError") is True
                or any(
                    z.get(k) is False
                    for k in ["login_status", "booking_status", "insurance_status"]
                )
            ):
                flags.append("json_false")
            if isinstance(z.get("error"), str) and z["error"]:
                flags.append("json_error")
                parts.append(z["error"])
            if str(z.get("status", "")).lower() in (
                "error",
                "failed",
                "failure",
                "rejected",
            ):
                flags.append("json_status")
            for k in ["output", "text", "message", "response"]:
                if isinstance(z.get(k), str):
                    parts.append(ANSI.sub("", z[k]))
    return parts, codes, flags


def _base_failure(e, rr, rawflag=None):
    tool = e.get("tool_name_raw") or ""
    text = "\n".join(rawtext(r) for r in rr)
    parts, codes, jf = result_parts(text, tool)
    body = "\n".join(parts)
    shell = bool(SHELL.search(tool))
    codes += [
        int(m[1])
        for m in re.finditer(
            r"(?im)^\s*(?:The command |Command |Process |)?(?:exit(?:ed)?(?: with)?(?: code)?|Exit code)\s*:?\s*(-?\d+)\b",
            body,
        )
    ]
    # Protect literal JSON shown by cat/sed: numeric envelope is trusted only when
    # its chunk_id/output/exit_code trio is present in a code-mode result.
    wraps = []
    if any(r.get("status") in ("error", "failed", "failure") for r in rr):
        wraps.append("状态error")
    if rawflag is False:
        wraps.append("Copilot完成外壳success=false")
    if any(c != 0 for c in codes):
        wraps.append("非零退出码")
    if jf:
        wraps.append("结构化结果失败")
    err = ERRORLINE.search(body)
    if err:
        wraps.append("工具失败外壳")
    diag = []
    if shell:
        for line in body.splitlines():
            if DIAG.match(line) and re.search(
                r"(?i)not found|no such|cannot|could not|error|denied|not allowed|not connected|commandnotfound|invalid|no matches|already|unexpected|MISSING",
                line,
            ):
                diag.append(line)
        if diag:
            wraps.append("内部诊断失败")
    if not wraps:
        rec = (
            False
            if rr
            and (
                any(r.get("status") == "success" for r in rr)
                or rawflag is True
                or (codes and all(x == 0 for x in codes))
            )
            else None
        )
    else:
        rec = True
    # Focus only diagnostics; excerpts from a long read are never a premise.
    diagnostic = [
        s
        for s in body.splitlines()
        if ERRORLINE.search(s)
        or DIAG.match(s)
        or re.search(
            r"(?i)no such file|not found|could not find|not been read|modified since|old.?string|oldText|failed to find|No replacement|already exists|must be|not available|not match|not enough balance|not registered|path not allowed|schemaerror|missing key|suspended|non-pending",
            s,
        )
    ]
    focus = "\n".join(dict.fromkeys(diagnostic)) or body
    reason, subject, form = reason_of(focus, e)
    return {
        "record_failed": rec,
        "wrappers": list(dict.fromkeys(wraps)),
        "codes": codes,
        "inner_failure": bool(
            "内部诊断失败" in wraps
            and not any(c != 0 for c in codes)
            and any(r.get("status") == "success" for r in rr)
        ),
        "reason": reason,
        "subject": subject,
        "form": form,
        "error_norm": errornorm(focus),
        "error_quote": safe(focus, 150),
        "environment": bool(ENV.search(focus)),
        "body": body,
        "text": text,
        "result_events": rr,
    }


def _diagnostic_failure(e, rr, rawflag=None):
    f = _base_failure(e, rr, rawflag)
    body = f["body"]
    tool = e.get("tool_name_raw") or ""
    cmd = command_of(e)
    shell = bool(SHELL.fullmatch(tool))
    # Additional operational errors in an exit-zero wrapper, never arbitrary code reads.
    runtime = shell and bool(
        re.search(
            r"(?im)^\s*(?:rg: unrecognized flag|ERROR: (?:not found|found no collectors)|collecting \.\.\. ERROR:|This is not the tsc command|Not connected\. Run|404: Not Found|npm error Missing script:|(?:ValueError|AttributeError|KeyError|ModuleNotFoundError):)",
            body,
        )
    )
    if runtime:
        f["record_failed"] = True
        if "内部诊断失败" not in f["wrappers"]:
            f["wrappers"].append("内部诊断失败")
    if tool == "repoprompt_context_builder":
        responses = [
            z.get("response", "")
            for obj in json_values(f["text"])
            for z in walk(obj)
            if isinstance(z.get("response"), str)
        ]
        if any(
            re.search(
                r"(?i)(?:couldn.t|could not|cannot|can.t).{0,60}(?:complete|review)|(?:unavailable|not present).{0,60}(?:commit|worktree)|(?:commit|worktree).{0,100}(?:unavailable|not available|not present)",
                s,
            )
            for s in responses
        ):
            f["record_failed"] = True
            f["wrappers"].append("工具响应未完成任务")
    # Numeric exit 8 from a live check query is a pending-state response, not C.1 failure.
    f["pending"] = bool(
        re.search(r"\bgh\s+pr\s+checks\b", cmd) and re.search(r"(?m)\bpending\b", body)
    )
    if f["pending"]:
        f["record_failed"] = False
        f["wrappers"] = ["状态查询仍pending"]
    # Classify environmental failures from actual error lines, not echoed source/paths.
    diagnostic = "\n".join(
        l for l in body.splitlines() if DIAG.match(l) or ERRORLINE.match(l)
    )
    f["environment"] = bool(
        re.search(
            r"(?i)rate.?limit|too many requests|(?:network|connection|request|command).{0,40}(?:timed? ?out|timeout)|connection (?:reset|refused)|network (?:is )?unreachable|user (?:cancel|interrupt)|cancelled by|canceled by|TLS handshake|temporary failure|\bENOTFOUND\b|ECONN|\b429\b|502 Bad Gateway|503 Service Unavailable|model is not supported",
            diagnostic,
        )
    )
    reason, subject, form = reason_of(body, e)
    f.update(reason=reason, subject=subject, form=form)
    f["inner_failure"] = (
        f["record_failed"] is True
        and any(r.get("status") == "success" for r in rr)
        and not any(c != 0 for c in f["codes"])
    )
    return f


def _own_result_failure(e, rr, rawflag=None):
    f = _diagnostic_failure(e, rr, rawflag)
    tool = e.get("tool_name_raw") or ""
    text = strip_wrapper(f["text"])
    cmd = command_of(e)
    # Successful edits with LSP diagnostics have changed the source. The attached
    # diagnostic is not the result of the edit's string-matching operation.
    applied = bool(
        re.match(
            r"(?i)(?:Edit applied successfully|Successfully (?:replaced|wrote)|Success\. Updated|Created file\.|Updated memory file)",
            text,
        )
    )
    if applied and not re.search(
        r"No replacement was performed|String replacement failed", text, re.IGNORECASE
    ):
        f["record_failed"] = False
        f["wrappers"] = ["明确修改成功，附带诊断不改变该结果"]
        f["environment"] = False
    if (
        READ.fullmatch(tool)
        and rr
        and all(r.get("status") == "success" for r in rr)
        and not ERRORLINE.match(text)
        and not re.match(
            r"(?i)(?:ENOENT|Error|File not found|Offset .*beyond|Cannot|Could not)",
            text,
        )
    ):
        f["record_failed"] = False
        f["wrappers"] = ["读取成功；正文中的错误样例不是工具外壳"]
        f["environment"] = False
    if SHELL.fullmatch(tool):
        if re.search(
            r"(?im)^\s*fatal:\s*(?:pathspec|destination exists|bad source|not a git repository|cannot|could not|a branch|branch|path )",
            text,
        ) or re.search(
            r"ERR_PNPM_RECURSIVE_RUN_NO_SCRIPT|ERR_MODULE_NOT_FOUND|ERROR: file:.*does not appear to be a Python project|DIAGNOSTIC: \w+ is not set",
            text,
        ):
            f["record_failed"] = True
            if "内部诊断失败" not in f["wrappers"]:
                f["wrappers"].append("内部诊断失败")
        if re.search(r"(?i)nothing to commit, working tree clean", text) and re.search(
            r"\bgit\s+(?:[^\n;&]*\s)?commit\b", cmd
        ):
            f["record_failed"] = True
            f["wrappers"].append("提交外壳无可提交变更")
            f["reason"] = "state"
            f["form"] = "nothing_to_commit"
    # Any timeout/disconnection in an explicit tool error is environmental even
    # if it is not one of the shell's diagnostic prefixes.
    if re.search(
        r"(?i)(?:headers timeout error|extension disconnected|connection (?:reset|refused)|rate.?limit|too many requests|network timeout|model is not supported)",
        text,
    ):
        f["environment"] = True
    f["inner_failure"] = (
        f["record_failed"] is True
        and any(r.get("status") == "success" for r in rr)
        and not any(c != 0 for c in f["codes"])
    )
    return f


def _restriction_failure(e, rr, rawflag=None):
    f = _own_result_failure(e, rr, rawflag)
    body = f["body"]
    if f["reason"] == "restriction" and f["form"] == "tdd_guard":
        f["form"] = (
            "tdd_shell_mutation"
            if "shell-based source mutation" in body
            else "tdd_missing_red"
        )
    if "Read-only file system" in body:
        f["reason"] = "restriction"
        f["form"] = "readonly_filesystem"
    if "Permission denied" in body and not f["form"]:
        f["reason"] = "restriction"
        f["form"] = "permission_denied"
    m = re.search(r"Incorrect syntax near the keyword ['\"]([^'\"]+)", body)
    if m:
        f["reason"] = "form"
        f["form"] = "sql_keyword:" + m[1]
    m = re.search(r"Invalid column name ['\"]([^'\"]+)", body)
    if m:
        f["reason"] = "missing_resource"
        f["subject"] = "sql-column:" + m[1]
    if SHELL.fullmatch(e.get("tool_name_raw") or "") and re.search(
        r"(?i)cannot open .+\(No such file or directory\)", body
    ):
        f["record_failed"] = True
        f["wrappers"].append("内部诊断失败")
        f["reason"] = "missing_resource"
    return f


def _provenance_failure(e, rr, rawflag=None):
    f = _restriction_failure(e, rr, rawflag)
    tool = e.get("tool_name_raw") or ""
    cmd = command_of(e)
    text = f["text"]
    plain = strip_wrapper(text)
    if (
        SEARCH.search(tool)
        and rr
        and all(r.get("status") == "success" for r in rr)
        and re.match(
            r"(?is)(?:Found \d+ matches\b|No matches found\b|\d+ matches\b)", plain
        )
    ):
        f["record_failed"] = False
        f["wrappers"] = ["搜索正常返回匹配数量，非编辑唯一性错误"]
        f["environment"] = False
    if SHELL.fullmatch(tool) and is_source_display(cmd):
        # Trust completion envelopes and actual shell diagnostics, not arbitrary
        # JSON or "Error:" examples printed by a successful file/log viewer.
        native = [int(z[1]) for z in NATIVE_EXIT.finditer(text)]
        operational = []
        for line in text.splitlines():
            if re.match(
                r"(?im)^\s*(?:(?:/[^\n:]+/)?(?:ba|z|fi)?sh(?::\s*line \d+)?(?::\d+)?:|\(eval\):\d+:|(?:cat|sed|ls|rg|ugrep|grep|head|tail):|fatal:)",
                line,
            ) and re.search(
                r"(?i)not found|no such|cannot|could not|error|denied|invalid|no matches|not a git",
                line,
            ):
                operational.append(line)
        wraps = []
        if any(r.get("status") in ("error", "failed", "failure") for r in rr):
            wraps.append("状态error")
        if rawflag is False:
            wraps.append("Copilot完成外壳success=false")
        if any(c != 0 for c in native):
            wraps.append("非零退出码")
        if operational:
            wraps.append("内部诊断失败")
        f["codes"] = native
        if wraps:
            f["wrappers"] = wraps
            f["record_failed"] = True
        else:
            f["record_failed"] = (
                False
                if rr
                and (
                    any(r.get("status") == "success" for r in rr)
                    or 0 in native
                    or rawflag is True
                )
                else None
            )
            f["wrappers"] = ["源文件/日志/差异正文不作为失败外壳"]
    f["inner_failure"] = (
        f["record_failed"] is True
        and any(r.get("status") == "success" for r in rr)
        and not any(c != 0 for c in f["codes"])
    )
    return f


def operation_failure(e, rr, rawflag=None):
    f = _provenance_failure(e, rr, rawflag)
    if SHELL.fullmatch(e.get("tool_name_raw") or "") and re.search(
        r"(?im)^\s*(?:rg|grep|ugrep): (?:unrecognized|unknown|invalid) (?:flag|option)\b",
        f["text"],
    ):
        f["record_failed"] = True
        f["wrappers"] = [
            w for w in f["wrappers"] if w != "源文件/日志/差异正文不作为失败外壳"
        ] + ["内部诊断失败"]
    f["inner_failure"] = (
        f["record_failed"] is True
        and any(r.get("status") == "success" for r in rr)
        and not any(c != 0 for c in f["codes"])
    )
    if re.search(
        r"(?i)Script running with|Process running with session|background.*still running",
        f["text"],
    ):
        f["record_failed"] = False
    if re.fullmatch(r"(?i)\s*pending:\s*\d+\s*", strip_wrapper(f["text"])):
        f["record_failed"] = False
    diagnostic = "\n".join(
        line
        for line in f["text"].splitlines()
        if ERRORLINE.match(line) or DIAG.match(line)
    )
    if f["record_failed"] is True and re.search(
        r"(?i)timed?\s*out|timeout|user (?:cancel|interrupt)|extension disconnected",
        diagnostic,
    ):
        f["environment"] = True
    if not any(rawtext(result) for result in rr) and isinstance(rawflag, bool):
        f["record_failed"] = not rawflag
        f["wrappers"] = ["raw_completion_boolean"]
    return f


def ishuman(e):
    if not (
        e.get("kind") == "message"
        and e.get("role") == "user"
        and e.get("origin") == "human"
    ):
        return False
    txt = rawtext(e).lstrip()
    sr = e.get("source_ref") or {}
    if sr.get("operator") in ("client", "tool") or sr.get("message_class") in (
        "client_template",
        "hook_feedback",
        "client_metadata",
    ):
        return False
    return not txt.startswith(
        (
            "<ADDITIONAL_METADATA>",
            "[Terminal ",
            "[SYSTEM REMINDER:",
            "<local-command-caveat>",
            "<local-command-stdout>",
        )
    )


def statechanging(c):
    if c["failure"]["record_failed"] is True:
        return False
    if WRITE.search(c["tool"]):
        return True
    if c["tool"] == "memory" and c["args"].get("command") != "view":
        return True
    return bool(
        re.search(
            r"(?i)\b(?:git\s+(?:add|commit|checkout|switch|reset|merge|pull|fetch|push|branch|mv)|sed\s+-i|rm\s|mv\s|cp\s|mkdir\s|touch\s|write_text\(|writeFile|Set-Content|Add-Content|chmod\s|npm\s+install|pip\s+install|pnpm\s+install)\b|(?<![=>])>{1,2}(?![=>&])",
            c["command"],
        )
    )


def oldtexts(c):
    a = c["args"]
    out = []
    for k in [
        "oldString",
        "old_string",
        "oldText",
        "old_str",
        "TargetContent",
        "Target",
    ]:
        if isinstance(a.get(k), str):
            out.append(a[k])
    for edit in a.get("edits", []) or []:
        if isinstance(edit, dict):
            for k in ["oldText", "oldString", "old_string"]:
                if isinstance(edit.get(k), str):
                    out.append(edit[k])
    patch = (
        a.get("patchText")
        or a.get("patch")
        or (c["command"] if c["tool"] == "apply_patch" else "")
    )
    if patch:
        chunks = re.split(r"^@@.*$", patch, flags=re.MULTILINE)
        for ch in chunks[1:]:
            lines = [
                l[1:]
                for l in ch.splitlines()
                if l.startswith((" ", "-")) and not l.startswith("---")
            ]
            if lines:
                out.append("\n".join(lines))
    return out


json_values = root_json


def _base_read(c):
    a = c["args"]
    txt = c["failure"]["text"]
    tool = c["tool"]
    cmd = c["command"]
    if c["failure"]["record_failed"] or not txt or TRUNC.search(txt):
        return None
    read = bool(
        READ.fullmatch(tool) or (tool == "memory" and a.get("command") == "view")
    )
    if SHELL.fullmatch(tool) and re.fullmatch(r"\s*cat\s+[^|;<>]+\s*", cmd):
        read = True
    if not read:
        return None
    start = next(
        (
            a[k]
            for k in ["offset", "Offset", "startLine", "StartLine", "start_line"]
            if k in a
        ),
        1,
    )
    try:
        if int(start) > 1:
            return None
    except (ValueError, TypeError):
        return None
    explicit_limit = any(
        k in a
        for k in ["limit", "Limit", "endLine", "EndLine", "end_line", "view_range"]
    )
    eof = bool(
        re.search(
            r"(?i)end of file|\(end of file|total \d+ lines|total lines:|lines total|of \d+ lines",
            txt,
        )
    )
    if explicit_limit and not eof:
        return None
    # Preserve whitespace after the line-number gutter; do not normalize old text.
    out = []
    for line in txt.splitlines():
        if re.match(
            r"^(?:<file>|</file>|<path>|<type>|<content>|</content>|File:|Created At:|Completed At:|Total lines:|Showing lines |\(End of file)",
            line,
        ):
            continue
        m = re.match(r"^\s*\d+(?:→|\||:|\t) ?(.*)$", line)
        out.append(m[1] if m else line)
    return "\n".join(out)


def _numbered_read(c):
    a = c["args"]
    text = c["failure"]["text"]
    if c["failure"]["record_failed"] or not text or TRUNC.search(text):
        return None
    if not (
        READ.fullmatch(c["tool"])
        or (c["tool"] == "memory" and a.get("command") == "view")
    ):
        return _base_read(c)
    start = next(
        (
            a[k]
            for k in ["offset", "Offset", "startLine", "StartLine", "start_line"]
            if k in a
        ),
        1,
    )
    try:
        if int(start) > 1:
            return None
    except (ValueError, TypeError):
        return None
    line_numbers = [int(m[1]) for m in re.finditer(r"(?m)^\s*(\d+)(?:→|\||:|\t)", text)]
    lim = next(
        (a[k] for k in ["limit", "Limit", "endLine", "EndLine", "end_line"] if k in a),
        2000,
    )
    try:
        limit = int(lim)
    except (ValueError, TypeError):
        limit = 0
    eof = bool(
        re.search(r"(?i)end of file|lines total|total lines:|total \d+ lines", text)
    ) or bool(line_numbers and min(line_numbers) == 1 and max(line_numbers) < limit)
    if not eof and any(
        k in a
        for k in ["limit", "Limit", "endLine", "EndLine", "end_line", "view_range"]
    ):
        return None
    out = []
    for line in text.splitlines():
        if re.match(
            r"^(?:<file>|</file>|<path>|<type>|<content>|</content>|File:|Created At:|Completed At:|Total lines:|Showing lines |\(End of file)",
            line,
        ):
            continue
        m = re.match(r"^\s*\d+(?:→|\||:|\t) ?(.*)$", line)
        out.append(m[1] if m else line)
    return "\n".join(out)


def plain_read(c):
    txt = strip_wrapper(c["failure"]["text"])
    if (
        c["failure"]["record_failed"] is not False
        or not READ.fullmatch(c["tool"])
        or TRUNC.search(txt)
    ):
        return None
    lines = []
    for line in txt.splitlines():
        if re.match(
            r"^(?:<path>|<type>|<content>|</content>|<file>|</file>|\(Showing lines|\(End of file|\[\d+ more lines)",
            line,
        ):
            continue
        m = re.match(r"^\s*\d+→(.*)$", line)
        if not m:
            m = re.match(r"^\s*\d+[:|\t] ?(.*)$", line)
        lines.append(m[1] if m else line)
    return "\n".join(lines)


def full_read(c):
    text = plain_read(c)
    if text is None:
        return _numbered_read(c)
    a = c["args"]
    start = next(
        (
            a[k]
            for k in ["offset", "Offset", "startLine", "StartLine", "start_line"]
            if k in a
        ),
        1,
    )
    if start != 1:
        return None
    raw = c["failure"]["text"]
    limit = next(
        (a[k] for k in ["limit", "Limit", "endLine", "EndLine", "end_line"] if k in a),
        2000,
    )
    if re.search(
        r"\[\d+ more lines|Use offset=\d+ to continue|Showing lines \d+-\d+ of", raw
    ):
        return None
    if isinstance(limit, int) and len(text.splitlines()) < limit:
        return text
    return _numbered_read(c)


def completion_flag(results):
    """Copilot records sometimes keep the completion boolean only in the raw row."""
    for result in results:
        if rawtext(result):
            continue
        source = result.get("source_ref") or {}
        path = Path(source.get("path", ""))
        index = source.get("record_index")
        if (
            path.suffix != ".jsonl"
            or "Copilot CLI" not in str(path)
            or not isinstance(index, int)
        ):
            continue
        try:
            with path.open(encoding="utf-8-sig") as stream:
                for position, line in enumerate(stream):
                    if position == index:
                        row = json.loads(line)
                        flag = (row.get("data") or {}).get("success")
                        if row.get("type") == "tool.execution_complete" and isinstance(
                            flag, bool
                        ):
                            return flag
                        break
        except (OSError, ValueError):
            continue
    return None


def call_facts(event, results, cwd):
    """Extract facts, never redundancy verdicts, from one paired native operation."""
    args = args_of(event)
    tool = event.get("tool_name_raw") or ""
    command = command_of(event)
    raw = event.get("arguments_raw") or ""
    patch = _shell_apply_patch(command)
    argv = args.get("command")
    if (
        patch is None
        and SHELL.search(tool)
        and isinstance(argv, list)
        and all(isinstance(item, str) for item in argv)
    ):
        inner = (
            argv[-1]
            if len(argv) >= 3 and argv[1] in {"-lc", "-c"}
            else " ".join(argv)
        )
        patch = _shell_apply_patch(inner)
    if patch is not None and SHELL.search(tool or ""):
        # A lone apply_patch heredoc is the patch call it wraps.
        tool, args, command, raw = "apply_patch", {}, patch, patch
    cwd = (
        args.get("Cwd")
        or args.get("workdir")
        or args.get("cwd")
        or event.get("cwd")
        or cwd
        or ""
    )
    leading = re.match(r"\s*cd\s+[\"\']?([^\"\'\n;&]+)[\"\']?\s*(?:&&|;|\n)", command)
    if leading and "$" not in leading[1]:
        cwd = normalized_path(leading[1].strip(), cwd)
    cwd = normalized_path(cwd)
    failure = operation_failure(event, results, completion_flag(results))
    paths = [
        normalized_path(p, cwd)
        for p in explicit_paths(args, raw)
    ]
    subject = failure["subject"]
    if (
        subject
        and failure["reason"] != "missing_program"
        and not subject.startswith("sql-column:")
    ):
        subject = normalized_path(subject, cwd)
    record = {"tool": tool, "args": args, "command": command, "failure": failure}
    record["oldtexts"] = oldtexts(record)
    snapshot = full_read(record)
    region = plain_read(record)
    regions = [region] if region is not None else []
    changes = []
    for old, new in [
        ("old_string", "new_string"),
        ("oldString", "newString"),
        ("oldText", "newText"),
        ("old_str", "new_str"),
        ("TargetContent", "ReplacementContent"),
        ("Target", "Replacement"),
    ]:
        if isinstance(args.get(old), str) and isinstance(args.get(new), str):
            changes.append([args[old], args[new]])
    for edit in args.get("edits", []) or []:
        if (
            isinstance(edit, dict)
            and isinstance(edit.get("oldText"), str)
            and isinstance(edit.get("newText"), str)
        ):
            changes.append([edit["oldText"], edit["newText"]])
    if failure["record_failed"] is False:
        regions.extend(new for old, new in changes)
        if tool.lower() in ("write", "write_file", "write_to_file", "create_file"):
            value = next(
                (
                    args[k]
                    for k in ["Content", "content", "file_text", "FileContent"]
                    if isinstance(args.get(k), str)
                ),
                None,
            )
            if value is not None:
                snapshot = value
                regions.append(value)
    total = None
    match = re.search(
        r"(?i)(?:total\s+(\d+)\s+lines|total lines:\s*(\d+)|of\s+(\d+)\s+lines|\((\d+)\s+lines?\)|(\d+)\s+lines?\s+total)",
        failure["text"],
    )
    if match:
        total = int(next(group for group in match.groups() if group is not None))
    elif snapshot is not None:
        total = len(snapshot.splitlines())
    numbers = [
        int(m[1]) for m in re.finditer(r"(?m)^\s*(\d+)(?:→|\||:|\t)", failure["text"])
    ]
    start = args.get("offset", args.get("Offset", 1))
    end = None
    view = args.get("view_range")
    if isinstance(view, str):
        try:
            view = json.loads(view)
        except ValueError:
            view = None
    if isinstance(view, list) and len(view) == 2:
        start, end = view
    objects = [value for obj in root_json(failure["text"]) for value in walk(obj)]
    entries = next(
        (
            value["current_directory_content"]
            for value in objects
            if isinstance(value.get("current_directory_content"), list)
        ),
        None,
    )
    reason = failure["reason"]
    form = failure["form"]
    # Native tool names and refusal language stay in this semantic boundary.
    return {
        "tool_identity": tool,
        "arguments": args,
        "command": command,
        "request_signature": canon(
            [
                tool,
                args
                if isinstance(event.get("arguments"), dict)
                or event.get("argument_status") == "valid"
                else event.get("arguments_raw"),
            ]
        ),
        "resolved_cwd": cwd,
        # Native shell tools and explicit shell overrides have distinct executable
        # lookup environments; absence in one does not establish absence in another.
        "execution_scope": canon([tool, args.get("shell")]),
        "resource_key": paths,
        "missing_subject": subject,
        "record_failed": failure["record_failed"],
        "failure_evidence": failure["wrappers"],
        "environment_failure": failure["environment"],
        "error_kind": reason,
        "failure_cause": {"kind": reason, "form": form, "subject": subject},
        "culprit_form": form,
        "culprit_field": form.partition(":")[2],
        "error_normalized": failure["error_norm"],
        "error_focus": error_focus(failure["body"]),
        "rejected_elements": rejected_elements(args, command),
        # Named elements come from the wrapper-stripped focus, not the raw
        # body: command-output dumps and stack frames would otherwise turn
        # every identifier the command carried into fake shared evidence.
        "error_named": error_named(error_focus(failure["body"])),
        # Filenames anywhere in the full body serve the answering-write
        # check only; they never feed shared-element matching.
        "error_files": error_files(failure["body"]),
        "exit_codes": failure["codes"],
        "old_texts": record["oldtexts"],
        "changes": changes,
        "content_version": snapshot,
        "regions": regions,
        "complete": snapshot is not None,
        "total_lines": total,
        "range_start": min(numbers) if numbers else None,
        "range_end": max(numbers) if numbers else None,
        "requested_start": start,
        "requested_end": end,
        "entries": entries,
        "entries_complete": entries is not None and not TRUNC.search(failure["text"]),
        "objects": objects,
        "object_id": {k: v for k, v in args.items() if k.endswith("_id")},
        "object_type": next(
            (key.removesuffix("_id") for key in args if key.endswith("_id")), None
        ),
        "state": [obj["status"] for obj in objects if "status" in obj],
        "payment_method_ids": [
            identifier
            for obj in objects
            if isinstance(obj.get("payment_methods"), dict)
            for identifier in obj["payment_methods"]
        ],
        "passenger_count": [
            len(obj["passengers"])
            for obj in objects
            if isinstance(obj.get("passengers"), list)
        ],
        "exists": True
        if failure["record_failed"] is False
        and (snapshot is not None or tool == "list_dir")
        else None,
        "entry_type": "directory"
        if tool == "list_dir"
        else "file"
        if snapshot is not None
        else None,
        "syntax_context": tool,
        "premise_scope": cwd if reason == "capability" else tool,
        "affected_scope": subject
        if reason == "stale_read"
        else cwd
        if reason == "capability"
        else tool,
        "required_transition": "read_current_version"
        if reason in ("read_required", "stale_read")
        else form,
        "state_change": statechanging(record)
        or (tool == "cd" and failure["record_failed"] is False)
        or (
            failure["record_failed"] is False
            and bool(
                re.match(
                    r"(?i)^(?:modify_|update_|exchange_|resume_|book_|purchase_|cancel_|transfer_|pay_)",
                    tool,
                )
            )
        ),
        "repair_events": bool(
            re.search(
                r"(?i)install|upgrade|update.*(?:tool|runtime)|ExitPlanMode|exit.*worktree|login|logout|chmod",
                command + " " + tool,
            )
        ),
        "async_probe": tool in ("write_stdin", "wait", "command_status"),
        "fallback_probe": "||" in command,
        "creation": tool.lower() in ("create_file", "mkdir")
        or (tool == "memory" and args.get("command") == "create"),
        "creation_write": tool.lower() in ("write", "write_file", "create_file"),
        "directory_observation": tool == "list_dir",
        "file_observation": tool == "read_file",
        "directory_listing": tool == "ls",
        "cwd_transition": tool == "cd" and failure["record_failed"] is False,
        "next_cwd": normalized_path(args.get("folder", ""), cwd),
        "restriction_kind": form
        if reason in ("restriction", "read_required", "stale_read", "capability")
        else "",
        "excluded_form": form == "shell_equals" or form.startswith("shell_glob:"),
        "excluded_restriction": form
        in ("hook_failed", "tdd_shell_mutation", "worktree_guard"),
        "executed": reason != "restriction",
        "empty_result": not failure["text"],
        "state_error": state_error(failure["body"]),
    }


def state_error(text):
    """Business/native errors have distinct queryable facts, not a generic failure."""
    for key, pattern in [
        ("balance", r"not enough balance"),
        ("passenger_count", r"Number of passengers does not match"),
        ("payment_method", r"Payment method not found|Credit card not registered"),
        ("new_item", r"New item .{0,30}not found"),
        ("old_item", r"Number of .{0,30} not found"),
        ("same_item", r"new item id should be different"),
        ("order_status", r"Non-pending order"),
        ("line_status", r"Line must be suspended"),
        ("exists", r"already exists|File exists"),
    ]:
        if re.search(pattern, text, re.IGNORECASE):
            return key
    return ""


def schema_facts(schema, current):
    """Only capabilities actually declared in this trace may supply a premise."""
    rows = (
        [row.get("function", row) for row in schema or [] if isinstance(row, dict)]
        if isinstance(schema, list)
        else []
    )
    schemas = {row.get("name"): row for row in rows}
    tool = current["tool_identity"]
    own = schemas.get(tool)
    if own is None:
        return []
    args = current["arguments"]
    reason = current["error_kind"]
    out = []
    props = (own.get("parameters") or {}).get("properties", {})
    for field, description in props.items():
        value = args.get(field)
        if (
            reason in ("missing_resource", "form")
            and isinstance(value, str)
            and ("/" in value or "\\" in value)
            and re.search(
                r"(?i)(?:no|not|cannot).{0,25}(?:file )?paths?|must be local to the current directory",
                canon(description),
            )
        ):
            out.append(
                {
                    "premise_kind": "path_contract",
                    "premise_key": field,
                    "tool_contract": description,
                    "requires_prior_path_refusal": True,
                }
            )
    if (
        tool in ("cp", "mv", "rmdir", "echo")
        and reason == "missing_resource"
        and "ls" in schemas
    ):
        out.append(
            {
                "premise_kind": "existence_query",
                "premise_key": current["missing_subject"],
                "available_query": ["ls"],
                "query_returns_fact": "current_directory_content",
                "requires_prior_path_refusal": any(
                    x["premise_kind"] == "path_contract" for x in out
                ),
                "requires_prior_echo_refusal": tool == "echo",
                "premise_cost": 1,
            }
        )
    # Native business-tool records bind each error to the fact that its query returns.
    error = current["state_error"]
    queries = []
    fact = ""
    input_key = ""
    if tool == "book_reservation" and error == "balance":
        queries = ["get_user_details"]
        fact = "payment_methods.balance"
        input_key = "user_id"
    elif tool == "update_reservation_passengers" and error == "passenger_count":
        queries = ["get_reservation_details"]
        fact = "passengers"
        input_key = "reservation_id"
    elif tool in (
        "exchange_delivered_order_items",
        "modify_pending_order_items",
        "modify_pending_order_address",
    ):
        input_key = "order_id"
        if error in ("order_status", "old_item"):
            queries = ["get_order_details"]
            fact = "status" if error == "order_status" else "items.item_id"
        elif error == "payment_method":
            queries = ["get_order_details", "get_user_details"]
            fact = "user_id.payment_methods"
        elif error == "new_item":
            queries = ["get_order_details", "get_product_details"]
            fact = "items.product_id.variants.available"
        elif (
            error == "same_item"
            and args.get("item_ids") == args.get("new_item_ids")
            and args.get("item_ids")
        ):
            queries = ["get_order_details"]
            fact = "items.item_id; equal request ids"
    elif tool == "resume_line" and error == "line_status":
        queries = ["get_details_by_id"]
        fact = "status"
        input_key = "line_id"
    if queries and args.get(input_key) and all(query in schemas for query in queries):
        out.append(
            {
                "premise_kind": "fact_query",
                "premise_key": args[input_key],
                "available_query": queries,
                "query_inputs_available": True,
                "query_returns_fact": fact,
                "premise_cost": len(queries),
            }
        )
    if (
        tool == "get_details_by_id"
        and reason == "form"
        and current["culprit_form"] == "id_format:"
        and re.search(r"customer|line|device", canon(own), re.IGNORECASE)
        and re.search(r"check_|reboot_|network_status", str(args.get("id", "")))
    ):
        out.append(
            {
                "premise_kind": "entity_id_contract",
                "premise_key": "id",
                "tool_contract": own,
            }
        )
    return out


def object_violation(current, prior):
    """Return a state contradiction only for an observation bound to the requested object."""
    args = current["arguments"]
    tool = current["tool_identity"]
    error = current["state_error"]
    for obj in prior["objects"]:
        # The query input may bind a result without an explicit id (native API responses).
        bound = any(
            value is not None
            and (obj.get(key) == value or prior["arguments"].get(key) == value)
            for key, value in current["object_id"].items()
        )
        if (
            isinstance(obj.get("orders"), list)
            and args.get("order_id") in obj["orders"]
        ):
            bound = True
        if not bound:
            continue
        status = str(obj.get("status", "")).lower()
        if (
            tool == "resume_line"
            and error == "line_status"
            and status in ("active", "cancelled", "canceled")
        ):
            return "state"
        if (
            tool.startswith("modify_pending_")
            and error == "order_status"
            and status
            and status != "pending"
        ):
            return "state"
        if (
            tool == "update_reservation_passengers"
            and error == "passenger_count"
            and isinstance(obj.get("passengers"), list)
            and len(obj["passengers"]) != len(args.get("passengers", []))
        ):
            return "passenger_count"
        if (
            error == "payment_method"
            and isinstance(obj.get("payment_methods"), dict)
            and args.get("payment_method_id")
            and args["payment_method_id"] not in obj["payment_methods"]
        ):
            return "payment_method_ids"
        if (
            tool == "modify_pending_order_items"
            and error == "same_item"
            and args.get("item_ids")
            and args.get("item_ids") == args.get("new_item_ids")
        ):
            return "object_id"
    return ""
