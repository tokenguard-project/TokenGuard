"""File content shown before an edit (RQ1_P_G5C_SHOWN_CONTENT, on by default since rq1-algo-5).

The ledger keeps, per file, the content a trace has already displayed: reads
with their line-number ranges, successful writes, the new text of successful
edits, and shell output whose command names the file.  A later observation
overwrites an intersecting range, so the ledger is the *current* known text,
not the union of every version ever shown.

A failed edit is judged only when its result says the old text was not found
and the old text does not occur in the ledger as of the edit.  The ledger
never proves that the whole file lacks the text; it reports what was shown.
"""

from __future__ import annotations

import json
import ntpath
import posixpath
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

MAX_TEXT = 4_000_000

FAIL_PATTERNS = (
    ("claude_notfound", re.compile(r"String to replace not found in file", re.I)),
    ("alt_notfound", re.compile(r"String not found in file\. Failed to apply edit", re.I)),
    ("apply_patch_notfound",
     re.compile(r"apply_patch verification failed:\s*Failed to find expected lines", re.I)),
    ("apply_patch_bare_notfound",
     re.compile(r"(?:^|\n)\s*(?:error:\s*)?Failed to find expected lines in ", re.I)),
    ("cursor_notfound", re.compile(r"The string to replace was not found in the file", re.I)),
    ("mcp_notfound", re.compile(r"Could not find exact match for edit", re.I)),
)

_NUMBERED = (
    re.compile(r" *(\d+)(?:→|\t)(.*)"),
    re.compile(r" *(\d+)\s*\|\s?(.*)"),
    re.compile(r" *(\d+):\s?(.*)"),
)


@dataclass(frozen=True)
class ToolCall:
    """One recorded call, with the parameters the trace actually carried."""

    index: float
    call_id: str
    tool: str
    operation: str
    params: Any
    cwd: str | None = None
    family: str = ""


@dataclass(frozen=True)
class ToolResult:
    """One recorded result, already stripped of its transport wrapper."""

    index: float
    call_id: str
    text: str
    status: str = "unknown"


@dataclass(frozen=True)
class EditCheck:
    """The G5c result for one failed not-found edit."""

    unit: str
    hit: bool
    note: str
    source: str | None = None


def failure_kind(text: str | None) -> str | None:
    for name, pattern in FAIL_PATTERNS:
        if pattern.search(text or ""):
            return name
    return None


def _params_mapping(params: Any) -> Mapping[str, Any]:
    if isinstance(params, Mapping):
        return params
    if isinstance(params, str) and params.lstrip().startswith("{"):
        try:
            value = json.loads(params)
        except (TypeError, ValueError):
            return {}
        if isinstance(value, Mapping):
            return value
    return {}


def _norm_path(path: Any, cwd: str | None) -> str:
    """Absolute-ish normalized key; Windows drive paths are case-folded."""
    if not isinstance(path, str) or not path:
        return ""
    text = path.strip().strip("'\"")
    text = text.replace("\\", "/")
    if text.startswith("file://"):
        text = text[7:]
    absolute = text.startswith("/") or bool(re.match(r"^[A-Za-z]:/", text))
    if not absolute:
        if not cwd:
            return "rel:" + posixpath.normpath(text)
        cwd = cwd.replace("\\", "/")
        text = cwd.rstrip("/") + "/" + text
    text = posixpath.normpath(text)
    if re.match(r"^[A-Za-z]:/", text):
        return text.casefold()
    return text


def _same_path(first: str, second: str) -> bool:
    if not first or not second:
        return False
    if first == second:
        return True
    for short, long in ((first, second), (second, first)):
        if short.startswith("rel:") and not long.startswith("rel:"):
            rel = short[4:]
            if "/" in rel and long.endswith("/" + rel):
                return True
    return False


def _display_paths(key: str, cwd: str | None) -> list[str]:
    """Path spellings a shell command might use for this key."""
    if not key or key.startswith("rel:"):
        return [key[4:]] if key.startswith("rel:") else []
    out = [key, key.replace("/", "\\")]
    if cwd:
        c = cwd.replace("\\", "/")
        try:
            if re.match(r"^[A-Za-z]:/", key):
                rel = ntpath.relpath(key.replace("/", "\\"), c.replace("/", "\\"))
                rel = rel.replace("\\", "/")
            else:
                rel = posixpath.relpath(key, c)
            if rel and not rel.startswith(".."):
                out.extend([rel, "./" + rel])
        except (ValueError, OSError):
            pass
    return out


def _command_mentions(command: str, key: str, cwd: str | None) -> bool:
    if not command:
        return False
    text = command.replace("\\", "/")
    for variant in _display_paths(key, cwd):
        value = variant.replace("\\", "/")
        if not value:
            continue
        pattern = r"(?<![\w./-])" + re.escape(value) + r"(?![\w./-])"
        if re.search(pattern, text, re.I if re.match(r"^[A-Za-z]:/", key) else 0):
            return True
    return False


_SHELL_WRITE_SHAPE = re.compile(
    r"(?:^|[\s;&|])(?:touch|tee|cp|mv|rm)\b"
    r"|(?:^|[\s;&|])(?:sed|perl)\s+-i"
    r"|(?<![\d<>&])>{1,2}(?!&)",
    re.IGNORECASE,
)


def _shell_whole_file_read(command: str, body: str) -> str | None:
    """The file's whole text when a plain shell read provably hit EOF.

    Only a single fixed read starting at line 1 whose returned lines are
    fewer than its requested window proves the file ended there.  Numbered
    views and truncated transports prove nothing.
    """
    if not isinstance(command, str) or not command.strip() or not body:
        return None
    from src.engine.semantics.results import _TRUNCATION
    from src.engine.semantics.shell import parse_shell_read

    if _TRUNCATION.search(body) or _numbered(body) is not None:
        return None
    read = parse_shell_read(command)
    if read is None or len(read.targets) != 1:
        return None
    target = read.targets[0]
    if target.start != 1 or target.end is None:
        return None
    text = body.rstrip("\n")
    lines = text.split("\n") if text else []
    if not lines or len(lines) >= target.end:
        return None
    return text


def _command_cd(command: str, cwd: str | None) -> str | None:
    """Effective cwd after the last simple ``cd <dir>`` in the command."""
    if not command or not cwd:
        return cwd
    found = list(re.finditer(
        r"(?:^|[;&|]\s*)cd\s+(?:'([^']+)'|\"([^\"]+)\"|([^\s;&|]+))", command))
    if not found:
        return cwd
    value = next((group for group in found[-1].groups() if group), "")
    if not value:
        return cwd
    value = value.replace("\\", "/")
    if value.startswith("~"):
        return cwd
    if value.startswith("/") or re.match(r"^[A-Za-z]:/", value):
        return value
    return posixpath.normpath(cwd.replace("\\", "/").rstrip("/") + "/" + value)


@dataclass
class _Range:
    start: int
    text: str
    source: str
    seq: int

    @property
    def end(self) -> int:
        return self.start + self.text.count("\n")


@dataclass
class _Blob:
    text: str
    source: str
    seq: int


def _collapse_backslashes(text: str) -> str:
    """Compare escaping without treating repeated backslashes as content."""
    out: list[str] = []
    for char in text:
        if char == "\\" and out and out[-1] == "\\":
            continue
        out.append(char)
    return "".join(out)


@dataclass
class _FileState:
    ranges: list[_Range] = field(default_factory=list)
    blobs: list[_Blob] = field(default_factory=list)
    complete: bool = False

    def add_blob(self, text: str | None, source: str, seq: int) -> None:
        if not isinstance(text, str) or not text or len(text) > MAX_TEXT:
            return
        self.blobs.append(_Blob(text, source, seq))

    def add_range(self, start: int, text: str, source: str, seq: int) -> None:
        if not isinstance(text, str) or start < 1 or len(text) > MAX_TEXT:
            return
        if text == "":
            return
        end = start + text.count("\n")
        kept: list[_Range] = []
        for item in self.ranges:
            item_end = item.end
            if item_end < start or item.start > end:
                kept.append(item)
                continue
            if item.start < start:
                before = "\n".join(item.text.split("\n")[: start - item.start])
                kept.append(_Range(item.start, before, item.source, item.seq))
            if item_end > end:
                after = "\n".join(item.text.split("\n")[end - item.start + 1:])
                kept.append(_Range(end + 1, after, item.source, item.seq))
        kept.append(_Range(start, text, source, seq))
        kept.sort(key=lambda item: item.start)
        self.ranges = _join(kept)

    def set_full(self, text: str, source: str, seq: int) -> None:
        self.ranges = []
        self.add_range(1, text, source, seq)
        self.complete = True

    def apply(
        self, old: str, new: str, source: str, seq: int, replace_all: bool = False,
    ) -> bool:
        if not isinstance(old, str) or not old or not isinstance(new, str):
            return False
        self.ranges = _join(self.ranges)
        matches = [item for item in self.ranges if old in item.text]
        if not matches:
            return False
        chosen = matches if replace_all else [min(matches, key=lambda item: item.start)]
        for item in sorted(chosen, key=lambda item: item.start, reverse=True):
            times = item.text.count(old) if replace_all else 1
            if not times:
                continue
            pieces: list[_Range] = []
            cursor = 0
            line = item.start
            for _ in range(times):
                at = item.text.find(old, cursor)
                if at < 0:
                    break
                before = item.text[cursor:at]
                if before:
                    pieces.append(_Range(line, before, item.source, item.seq))
                    line += before.count("\n")
                if new:
                    pieces.append(_Range(line, new, source, seq))
                    line += new.count("\n")
                cursor = at + len(old)
            tail = item.text[cursor:]
            if tail:
                pieces.append(_Range(line, tail, item.source, item.seq))
            self.ranges = [other for other in self.ranges if other is not item]
            self.ranges.extend(pieces)
            self.ranges = _join(sorted(self.ranges, key=lambda other: other.start))
        return True

    def check(self, old: str) -> tuple[bool, str | None]:
        if not isinstance(old, str) or not old:
            return False, None
        found: list[tuple[int, str]] = []
        for item in self.ranges:
            if old in item.text:
                found.append((item.seq, item.source))
        for item in self.blobs:
            if old in item.text:
                found.append((item.seq, item.source))
        if not found:
            if not self.complete:
                # Absence needs a complete valid source; a partial excerpt
                # cannot establish that the text is not there.
                return True, "unknown-coverage"
            return False, None
        found.sort()
        return True, found[-1][1]

    def partial_absence(self, old: str) -> bool:
        """A narrow absence proof when the whole file was never shown.

        The exact old text is not in the ledger and the file is only partly
        known.  Two situations still make the absence checkable from what was
        shown before the edit (C.2's "known or cheaply checkable"):

        * a visible line differs from a missing old line only in runs of
          backslashes (the agent's own escaping differs from the file);
        * the old text is a single import line and the visible content already
          carries several imports from the same module prefix.
        """
        if self.complete or not isinstance(old, str) or not old:
            return False
        text = "\n".join(
            [item.text for item in self.ranges] + [item.text for item in self.blobs])
        if not text or old in text:
            return False
        lines = [line.rstrip() for line in old.split("\n") if line.strip()]
        if not lines:
            return False
        visible = {line.rstrip() for line in text.split("\n")}
        for line in lines:
            if line in visible:
                continue
            collapsed = _collapse_backslashes(line)
            if any(_collapse_backslashes(other) == collapsed for other in visible):
                return True
        if len(lines) == 1:
            match = (re.match(r"\s*from\s+([\w.]+)\s+import\b", lines[0])
                     or re.match(r"\s*import\s+([\w.]+)", lines[0]))
            if match:
                module = match.group(1)
                prefix = module.rsplit(".", 1)[0] if "." in module else module
                same = 0
                for other in visible:
                    other_match = re.match(r"\s*from\s+([\w.]+)\s+import\b", other)
                    if other_match:
                        other_module = other_match.group(1)
                        other_prefix = (other_module.rsplit(".", 1)[0]
                                        if "." in other_module else other_module)
                        if other_prefix == prefix:
                            same += 1
                if same >= 2:
                    return True
        return False


def _join(ranges: list[_Range]) -> list[_Range]:
    if not ranges:
        return []
    out = [ranges[0]]
    for item in ranges[1:]:
        last = out[-1]
        if item.start == last.end + 1:
            source, seq = (
                (item.source, item.seq) if item.seq >= last.seq
                else (last.source, last.seq)
            )
            out[-1] = _Range(last.start, last.text + "\n" + item.text, source, seq)
        else:
            out.append(item)
    return out


def _strip_reminder(text: str) -> str:
    return re.sub(
        r"^\s*<system-reminder>.*?</system-reminder>\s*", "", text or "", flags=re.S)


def _strip_wrapper(text: str) -> str:
    """Remove the Codex shell header and keep the command output."""
    for marker in ("\nOutput:\n", "\nOutput:\r\n"):
        if marker in text:
            return text.split(marker, 1)[1]
    return text


def _numbered(text: str) -> tuple[int, str] | None:
    """Return (first line, joined lines) when every line carries a display number."""
    body = _strip_reminder(text).split("\n<system-reminder>", 1)[0].rstrip("\n")
    if not body:
        return None
    lines = body.split("\n")
    for pattern in _NUMBERED:
        matches = [pattern.fullmatch(line) for line in lines]
        if all(matches):
            nums = [int(match.group(1)) for match in matches if match]
            if nums == list(range(nums[0], nums[0] + len(nums))):
                return nums[0], "\n".join(match.group(2) for match in matches if match)
    return None


def _fence_body(text: str) -> str | None:
    match = re.search(r"```[^\n]*\n(.*?)```", text or "", flags=re.S)
    return match.group(1) if match else None


def _ast_text(value: Any) -> str:
    """Best-effort text of a JSON AST read result (Cursor's read_file)."""
    out: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            text = node.get("text")
            if isinstance(text, str):
                out.append(text)
            for key, child in node.items():
                if key != "text":
                    walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(value)
    return "".join(out)


def extract_patch(text: Any) -> list[dict]:
    """Parse a Codex apply_patch envelope into per-file hunks."""
    if not isinstance(text, str):
        return []
    lines = text.strip().splitlines()
    if not lines or lines[0].strip() != "*** Begin Patch":
        return []
    sections: list[dict] = []
    current: dict | None = None
    hunk: dict | None = None
    for line in lines[1:]:
        if line.startswith("*** Update File: "):
            current = {"path": line[len("*** Update File: "):].strip(),
                       "kind": "update", "hunks": []}
            sections.append(current)
            hunk = None
        elif line.startswith("*** Add File: "):
            current = {"path": line[len("*** Add File: "):].strip(),
                       "kind": "add", "hunks": []}
            sections.append(current)
            # An Add File body has no ``@@`` marker: every following line is
            # content, so start one hunk here.  Without it the created text
            # was recorded as an empty-but-complete source.
            hunk = {"before": [], "after": []}
            current["hunks"].append(hunk)
        elif line.startswith("*** Delete File: "):
            current = {"path": line[len("*** Delete File: "):].strip(),
                       "kind": "delete", "hunks": []}
            sections.append(current)
            hunk = None
        elif line.startswith("*** Move to: "):
            if current is not None:
                current["move"] = line[len("*** Move to: "):].strip()
        elif line.startswith("@@") and current is not None:
            hunk = {"before": [], "after": []}
            current["hunks"].append(hunk)
        elif hunk is not None:
            if not line:
                hunk["before"].append("")
                hunk["after"].append("")
                continue
            tag, body = line[0], line[1:]
            if tag == " ":
                hunk["before"].append(body)
                hunk["after"].append(body)
            elif tag == "-":
                hunk["before"].append(body)
            elif tag == "+":
                hunk["after"].append(body)
            elif tag == "\\":
                continue
            elif current is not None and current["kind"] == "add" \
                    and not hunk["before"]:
                # Add File bodies in the wild sometimes lose their ``+``
                # prefixes; the line is still content of the new file.
                hunk["after"].append(line)
    return sections


def _extract_js_patch_text(raw: str) -> str:
    """Extract and unescape a JS string literal containing ``*** Begin Patch``."""
    if not isinstance(raw, str) or "*** Begin Patch" not in raw:
        return ""
    idx = raw.find("*** Begin Patch")
    if idx == 0 or raw[:idx].strip() == "":
        return raw
    qpos = idx - 1
    while qpos >= 0 and raw[qpos] in " \t\r\n":
        qpos -= 1
    if qpos < 0 or raw[qpos] not in ('"', "'", "`"):
        return ""
    quote = raw[qpos]
    i, n = qpos + 1, len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == quote:
            break
        i += 1
    if i >= n:
        return ""
    body = raw[qpos + 1:i]
    if quote == '"':
        try:
            return json.loads('"' + body + '"')
        except ValueError:
            pass
    out, j, m = [], 0, len(body)
    esc = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", '"': '"', "'": "'", "`": "`"}
    while j < m:
        if body[j] == "\\" and j + 1 < m and body[j + 1] in esc:
            out.append(esc[body[j + 1]])
            j += 2
        else:
            out.append(body[j])
            j += 1
    return "".join(out)


def _extract_js_shell_command(raw: str) -> str:
    """Extract shell command text from JS-wrapped ``tools.exec_command({cmd: ...})``."""
    if not isinstance(raw, str) or not raw:
        return ""
    cmds: list[str] = []
    for match in re.finditer(r'(?:["\'])?(?:cmd|command)(?:["\'])?\s*:\s*"((?:\\.|[^"\\])*)"', raw):
        try:
            cmds.append(json.loads('"' + match.group(1) + '"'))
        except ValueError:
            cmds.append(match.group(1))
    for match in re.finditer(r"(?:[\"'])?(?:cmd|command)(?:[\"'])?\s*:\s*`((?:\\.|[^`\\])*)`", raw):
        cmds.append(match.group(1))
    return "\n".join(cmds) if cmds else raw


def _patch_text(params: Any) -> str:
    if isinstance(params, Mapping):
        patch = params.get("patch")
        if isinstance(patch, str):
            return patch
        value = params.get("input")
        if isinstance(value, str) and value.lstrip().startswith("*** Begin Patch"):
            return value
        for key in ("code", "script", "command"):
            text = params.get(key)
            if isinstance(text, str) and "*** Begin Patch" in text:
                extracted = _extract_js_patch_text(text)
                if extracted:
                    return extracted
        return ""
    if not isinstance(params, str):
        return ""
    if params.lstrip().startswith("*** Begin Patch"):
        return params
    try:
        decoded = json.loads(params)
    except (TypeError, ValueError):
        decoded = None
    if isinstance(decoded, str):
        if decoded.lstrip().startswith("*** Begin Patch"):
            return decoded
        extracted = _extract_js_patch_text(decoded)
        return extracted or decoded
    if isinstance(decoded, Mapping) and isinstance(decoded.get("patch"), str):
        return str(decoded["patch"])
    extracted = _extract_js_patch_text(params)
    return extracted or params


def _patch_sections(params: Any, cwd: str | None) -> list[dict]:
    out = []
    for section in extract_patch(_patch_text(params)):
        hunks = []
        for hunk in section.get("hunks") or []:
            before = "\n".join(hunk["before"])
            after = "\n".join(hunk["after"])
            if before or after:
                hunks.append({"old": before, "new": after, "replace_all": False})
        out.append({
            "path": section.get("path"),
            "key": _norm_path(section.get("path"), cwd),
            "kind": section.get("kind"),
            "hunks": hunks,
        })
    return out


def _edit_segments(params: Any, tool: str) -> list[dict]:
    mapping = _params_mapping(params)
    segments: list[dict] = []
    edits = mapping.get("edits")
    if not (isinstance(edits, list) and edits):
        # Antigravity renders the same call with chunk entries.
        edits = mapping.get("ReplacementChunks")
    if isinstance(edits, list):
        for edit in edits:
            if not isinstance(edit, Mapping):
                continue
            old = edit.get("old_string", edit.get("oldText", edit.get("oldString")))
            new = edit.get("new_string", edit.get("newText", edit.get("newString")))
            if not isinstance(old, str) or not isinstance(new, str):
                alt_old = edit.get("old_str", edit.get("TargetContent", edit.get("Target")))
                alt_new = edit.get("new_str", edit.get("ReplacementContent", edit.get("Replacement")))
                if isinstance(alt_old, str) and isinstance(alt_new, str):
                    old, new = alt_old, alt_new
            if isinstance(old, str) and isinstance(new, str):
                segments.append({
                    "old": old, "new": new,
                    "replace_all": bool(edit.get("replace_all") or edit.get("replaceAll")
                                        or edit.get("AllowMultiple")),
                })
        return segments
    old = mapping.get("old_string", mapping.get("oldString", mapping.get("oldText")))
    new = mapping.get("new_string", mapping.get("newString", mapping.get("newText")))
    if not isinstance(old, str) or not isinstance(new, str):
        alt_old = mapping.get("old_str", mapping.get("TargetContent", mapping.get("Target")))
        alt_new = mapping.get("new_str", mapping.get("ReplacementContent", mapping.get("Replacement")))
        if isinstance(alt_old, str) and isinstance(alt_new, str):
            old, new = alt_old, alt_new
    if isinstance(old, str) and isinstance(new, str):
        segments.append({
            "old": old, "new": new,
            "replace_all": bool(mapping.get("replace_all") or mapping.get("replaceAll")
                                or mapping.get("AllowMultiple")),
        })
    elif isinstance(old, str):
        segments.append({"old": old, "new": "", "replace_all": False})
    return segments


def _failed_old_from_result(text: str) -> str | None:
    """The ``String: ...`` payload Claude puts in a not-found result."""
    match = re.search(r"String:\s*(.*)\Z", text or "", flags=re.S)
    if not match:
        return None
    value = match.group(1)
    value = re.sub(r"</?tool_use_error>\s*$", "", value.strip())
    return value or None


def _patch_failure_path(text: str) -> str | None:
    match = re.search(r"Failed to find expected lines in (.+?):\s*(?:\n|$)", text or "")
    return match.group(1).strip() if match else None


def _patch_expected_lines(text: str) -> list[str]:
    match = re.search(
        r"Failed to find expected lines in .+?:\r?\n(.*)\Z", text or "", flags=re.S)
    if not match:
        return []
    body = match.group(1).rstrip()
    body = re.sub(r"</?tool_use_error>\s*$", "", body)
    return body.split("\n") if body else []


def _patch_hunk_matches(expected: list[str], old: str) -> bool:
    if not expected or not old:
        return False
    want = [line.rstrip() for line in expected]
    have = [line.rstrip() for line in old.split("\n")]
    if len(have) >= len(want):
        return have[:len(want)] == want
    return want[:len(have)] == have


def _select_segment(
    segments: list[dict], failed_text: str | None, unresolved_any: bool,
) -> tuple[list[dict], bool]:
    if not unresolved_any or not failed_text:
        return segments, unresolved_any
    for segment in segments:
        if segment.get("old") == failed_text:
            return [segment], False
    for segment in segments:
        old = segment.get("old") or ""
        if old.startswith(failed_text) or failed_text.startswith(old):
            return [segment], False
    return segments, True


def _result_is_error(text: str) -> bool:
    if failure_kind(text):
        return True
    return bool(re.search(r"(?i)^\s*(?:Error|Failed|fatal):|Script failed\b|Script error:", text or ""))


def _result_is_success(text: str, status: str) -> bool:
    if _result_is_error(text):
        return False
    if status in {"success", "completed"}:
        return True
    if status in {"unknown", ""}:
        return bool(re.search(
            r"(?i)Success\.|has been updated successfully|Updated the following files|Done!|applied|Script completed\b",
            text or "",
        ))
    return False


def _candidate_paths(calls: Iterable[ToolCall]) -> dict[str, str]:
    candidates: dict[str, str] = {}
    for call in calls:
        mapping = _params_mapping(call.params)
        paths = [
            mapping.get(key)
            for key in ("file_path", "path", "target_file", "old_path", "new_path")
        ]
        if (call.operation == "patch" or call.tool == "apply_patch"
                or (isinstance(call.params, str) and "*** Begin Patch" in call.params
                    and "apply_patch" in call.params)):
            paths.extend(
                section.get("path") for section in extract_patch(_patch_text(call.params))
            )
        for path in paths:
            key = _norm_path(path, call.cwd)
            if key and key not in candidates:
                candidates[key] = str(path)
    return candidates


# ---------------------------------------------------------------------------
# fix1126-g N3-9: shown-content ledger for two shell forms that write or read
# a file in full — a heredoc write (`cat > file <<EOF`) and a `sed -n 1,Np`
# read that returned fewer than N lines (EOF proof).
# ---------------------------------------------------------------------------
def _ledger_heredoc_write(ledger: "_Ledger", pending: dict) -> bool:
    call: ToolCall = pending["call"]
    command = pending.get("command") or ""
    if not isinstance(command, str) or "<<" not in command or ">" not in command:
        return False
    lines = command.splitlines()
    for index, line in enumerate(lines):
        match = re.match(
            r"\s*cat\s*(?:<<-?\s*['\"]?([A-Za-z_][\w-]*)['\"]?\s*)?(?<!>)>(?!>)\s*(\S+)"
            r"\s*(?:<<-?\s*['\"]?([A-Za-z_][\w-]*)['\"]?)?\s*$", line)
        if not match:
            continue
        marker = match.group(1) or match.group(3)
        if not marker:
            continue
        body = []
        for following in lines[index + 1:]:
            if following.strip() == marker:
                break
            body.append(following)
        else:
            continue
        key = _norm_path(match.group(2).strip("'\""), call.cwd)
        if key:
            ledger.state(key).set_full("\n".join(body), call.call_id, ledger.seq)
            return True
    return False


def _ledger_sed_full_read(ledger: "_Ledger", pending: dict, result: ToolResult) -> bool:
    call: ToolCall = pending["call"]
    command = re.sub(r"^\s*rtk\s+", "", (pending.get("command") or "").strip())
    if not isinstance(command, str) or "sed" not in command:
        return False
    match = re.search(r"sed\s+-n\s+['\"]?1,(\d+)p", command)
    if not match:
        return False
    limit = int(match.group(1))
    effective = _command_cd(command, call.cwd)
    body = _strip_wrapper(result.text)
    parsed = _numbered(body)
    content = parsed[1] if parsed is not None else body
    if content.count("\n") + 1 >= limit:
        return False
    hit = False
    for key in ledger.candidates:
        if not _command_mentions(command, key, effective):
            continue
        ledger.state(key).set_full(content, call.call_id, ledger.seq)
        hit = True
    return hit


class _Ledger:
    def __init__(self, candidates: Mapping[str, str]):
        self.states: dict[str, _FileState] = {}
        self.pending: dict[str, dict] = {}
        self.candidates = dict(candidates)
        self.checks: dict[str, EditCheck] = {}
        self.seq = 0

    def state(self, key: str) -> _FileState:
        if key not in self.states:
            self.states[key] = _FileState()
        return self.states[key]

    def on_call(self, call: ToolCall) -> None:
        if not call.call_id:
            return
        params = call.params
        mapping = _params_mapping(params)
        tool = call.tool or ""
        operation = call.operation or ""
        if (operation == "patch" or tool == "apply_patch"
                or (isinstance(params, str) and "*** Begin Patch" in params
                    and "apply_patch" in params)):
            sections = _patch_sections(params, call.cwd)
            checked = []
            for section in sections:
                state = self.state(section["key"]) if section["key"] else _FileState()
                hunks = []
                for hunk in section["hunks"]:
                    shown, source = state.check(hunk["old"])
                    hunks.append({**hunk, "shown": shown, "source": source,
                                  "section_key": section["key"]})
                checked.append({**section, "hunks": hunks})
            self.pending[call.call_id] = {
                "kind": "edit", "mode": "apply_patch", "call": call,
                "sections": checked,
            }
            return
        if (operation in {"file_edit", "patch"} or tool in {"Edit", "MultiEdit"}
                or isinstance(mapping.get("edits"), list)):
            segments = _edit_segments(params, tool)
            key = _norm_path(mapping.get("file_path") or mapping.get("path"), call.cwd)
            state = self.state(key) if key else _FileState()
            checked = []
            for segment in segments:
                shown, source = state.check(segment["old"])
                checked.append({**segment, "shown": shown, "source": source})
            self.pending[call.call_id] = {
                "kind": "edit", "mode": "ok" if segments else "unavailable",
                "call": call, "segments": checked, "key": key,
            }
            return
        if operation == "file_write" or tool in {
            "Write", "write", "write_to_file", "create_file",
            "mcp__filesystem__write_file", "mcp__filesystem-mcp__write_file",
        }:
            content = mapping.get("content", mapping.get("file_text", mapping.get("text")))
            if content is None:
                content = mapping.get("CodeContent")
            key = _norm_path(mapping.get("file_path") or mapping.get("path"), call.cwd)
            self.pending[call.call_id] = {
                "kind": "write", "call": call, "key": key, "content": content,
            }
            return
        if operation in {"file_read", "search"} or tool in {
            "Read", "read_file", "read_file_v2", "copilot_readFile",
            "mcp__filesystem__read_file", "mcp__filesystem-mcp__read_file",
            "read", "view_file", "open_file", "Grep", "grep_search",
            "ripgrep_raw_search", "search", "copilot_findTextInFiles",
            "find_text_in_files", "Glob",
        }:
            self.pending[call.call_id] = {"kind": "read", "call": call}
            return
        if operation == "shell_command" or tool in {
            "Bash", "bash", "shell", "shell_command", "exec_command", "exec",
            "PowerShell", "powershell", "run_terminal_cmd", "run_in_terminal",
            "execute_command", "terminal", "cmd", "local_shell_call",
        }:
            command = mapping.get("command") or mapping.get("cmd") or mapping.get(
                "script") or ""
            if isinstance(command, list):
                command = " ".join(str(value) for value in command)
            if not command and isinstance(params, str):
                command = _extract_js_shell_command(params)
            self.pending[call.call_id] = {
                "kind": "shell", "call": call,
                "command": command if isinstance(command, str) else "",
            }

    def on_result(self, result: ToolResult) -> None:
        pending = self.pending.get(result.call_id)
        if pending is None:
            return
        if pending["kind"] == "shell" and not (result.text or "").strip():
            # Executor traces carry one empty result placeholder before the
            # body of the same call; keep the pending for the real result.
            return
        self.pending.pop(result.call_id, None)
        self.seq += 1
        kind = pending["kind"]
        if kind == "edit":
            self._finish_edit(pending, result)
        elif kind == "write":
            content = pending.get("content")
            key = pending["key"]
            if _result_is_success(result.text, result.status) and isinstance(content, str):
                if key:
                    self.state(key).set_full(content, result.call_id, self.seq)
            elif isinstance(content, str) and key:
                self.state(key).add_blob(content, result.call_id, self.seq)
        elif kind == "read":
            self._finish_read(pending, result)
        elif kind == "shell":
            self._finish_shell(pending, result)

    def _finish_edit(self, pending: dict, result: ToolResult) -> None:
        call: ToolCall = pending["call"]
        cid = call.call_id
        fail = failure_kind(result.text)
        if pending["mode"] == "apply_patch":
            hunks = [hunk for section in pending["sections"] for hunk in section["hunks"]]
            if fail:
                path = _patch_failure_path(result.text)
                pkey = _norm_path(path, call.cwd) if path else ""
                chosen = [
                    section for section in pending["sections"]
                    if pkey and section.get("key") and _same_path(section["key"], pkey)
                ]
                if not chosen:
                    chosen = pending["sections"]
                if not any(hunk.get("old") for section in chosen
                           for hunk in section["hunks"]):
                    self.checks[cid] = EditCheck(
                        unit=cid, hit=False, note="old_text_unavailable")
                    return
                expected = _patch_expected_lines(result.text)
                selected = [
                    hunk for section in chosen for hunk in section["hunks"]
                    if _patch_hunk_matches(expected, hunk.get("old") or "")
                ]
                if selected:
                    note = "apply_patch;hunk"
                else:
                    selected = [hunk for section in chosen for hunk in section["hunks"]]
                    note = ("apply_patch;multi_hunk_any_shown"
                            if len(selected) > 1 else "apply_patch")
                shown = []
                for hunk in selected:
                    if not hunk.get("shown"):
                        continue
                    section_key = hunk.get("section_key")
                    state = self.state(section_key) if section_key else None
                    if (hunk.get("source") == "unknown-coverage" and state is not None
                            and state.partial_absence(hunk.get("old") or "")):
                        note += ";partial-region"
                        continue
                    shown.append((hunk.get("source"), hunk.get("shown")))
                self.checks[cid] = EditCheck(
                    unit=cid, hit=not shown,
                    source=shown[-1][0] if shown else None, note=note,
                )
                for hunk in hunks:
                    key = hunk.get("section_key")
                    if key and hunk.get("new"):
                        self.state(key).add_blob(hunk["new"], cid, self.seq)
                return
            if _result_is_success(result.text, result.status):
                all_ok = True
                for section in pending["sections"]:
                    key = section.get("key")
                    if not key:
                        all_ok = False
                        continue
                    state = self.state(key)
                    if section.get("kind") == "add":
                        content = "\n".join(hunk["new"] for hunk in section["hunks"])
                        state.set_full(content, cid, self.seq)
                        continue
                    if section.get("kind") == "delete":
                        state.ranges = []
                        continue
                    for hunk in section["hunks"]:
                        if not hunk.get("old"):
                            state.add_blob(hunk.get("new") or "", cid, self.seq)
                            continue
                        if not state.apply(hunk["old"], hunk["new"], cid, self.seq):
                            all_ok = False
                            state.add_blob(hunk.get("new") or "", cid, self.seq)
                if not all_ok:
                    for section in pending["sections"]:
                        state = self.state(section["key"]) if section.get("key") else None
                        if state is None:
                            continue
                        for hunk in section["hunks"]:
                            if hunk.get("new"):
                                state.add_blob(hunk["new"], cid, self.seq)
            return
        segments = pending["segments"]
        if fail:
            key = pending["key"]
            if pending["mode"] == "unavailable" or not segments:
                self.checks[cid] = EditCheck(
                    unit=cid, hit=False, note="old_text_unavailable")
                return
            failed_text = _failed_old_from_result(result.text)
            chosen, unresolved = _select_segment(segments, failed_text, True)
            shown = [(segment.get("source"), segment.get("shown")) for segment in chosen
                     if segment.get("shown")]
            note = fail
            if unresolved and len(segments) > 1:
                note += ";multi_segment_any_shown"
            self.checks[cid] = EditCheck(
                unit=cid, hit=not shown,
                source=shown[-1][0] if shown else None, note=note,
            )
            for segment in segments:
                if segment.get("new") and key:
                    self.state(key).add_blob(segment["new"], cid, self.seq)
            return
        if _result_is_success(result.text, result.status):
            key = pending["key"]
            for segment in segments:
                if not key:
                    self.state("").add_blob(segment.get("new") or "", cid, self.seq)
                    continue
                if not self.state(key).apply(
                    segment["old"], segment["new"], cid, self.seq,
                    segment.get("replace_all", False),
                ):
                    self.state(key).add_blob(segment.get("new") or "", cid, self.seq)

    def _finish_read(self, pending: dict, result: ToolResult) -> None:
        if not result.text or _result_is_error(result.text):
            return
        call: ToolCall = pending["call"]
        mapping = _params_mapping(call.params)
        path = mapping.get("file_path") or mapping.get("path") or mapping.get(
            "target_file")
        if not isinstance(path, str) or not path:
            return
        key = _norm_path(path, call.cwd)
        cid = call.call_id
        body = _strip_reminder(result.text)
        if call.family == "specstory" and body.lstrip().startswith("{"):
            try:
                parsed = json.loads(body)
            except (TypeError, ValueError):
                parsed = None
            if parsed is not None:
                extracted = _ast_text(parsed)
                if extracted:
                    self.state(key).add_blob(extracted, cid, self.seq)
                    return
        if call.family == "specstory":
            fenced = _fence_body(body)
            if fenced is not None:
                body = fenced
        if call.tool == "copilot_readFile":
            self.state(key).add_blob(body, cid, self.seq)
            return
        parsed = _numbered(body)
        offset = mapping.get("offset")
        limit = mapping.get("limit")
        start = None
        if parsed is not None:
            start, content = parsed
        else:
            content = body
            if isinstance(offset, int):
                start = offset
            elif isinstance(offset, str) and offset.isdigit():
                start = int(offset)
            elif not mapping.get("offset") and not mapping.get("limit"):
                start = 1
        if not content:
            return
        limit = mapping.get("limit")
        if isinstance(limit, str) and limit.isdigit():
            limit = int(limit)
        if (parsed is not None and start == 1 and isinstance(limit, int) and limit > 0
                and content.count("\n") + 1 < limit):
            # A window starting at line 1 that returned fewer lines than it
            # asked for proves the file ends there: the whole file is known.
            self.state(key).set_full(content, cid, self.seq)
        elif start is not None:
            self.state(key).add_range(start, content, cid, self.seq)
        else:
            self.state(key).add_blob(content, cid, self.seq)

    def _finish_shell(self, pending: dict, result: ToolResult) -> None:
        if result.text and not _result_is_error(result.text):
            # fix1126-g N3-9: a heredoc write records the whole new file body.
            # (The sed "fewer lines than requested = EOF" part was dropped: a
            # shortened display made partial windows look like the whole file.)
            if _ledger_heredoc_write(self, pending):
                return
        if not result.text or _result_is_error(result.text):
            return
        call: ToolCall = pending["call"]
        cid = call.call_id
        command = pending.get("command") or ""
        effective = _command_cd(command, call.cwd)
        body = _strip_wrapper(result.text)
        variants = [body]
        parsed = _numbered(body)
        if parsed is not None:
            variants.append(parsed[1])
        lines = []
        for line in body.split("\n"):
            match = re.match(r"^(.*?)[:-](\d+)[:-](.*)$", line)
            if match and ("/" in match.group(1) or "\\" in match.group(1)
                          or "." in match.group(1)):
                lines.append(match.group(3))
                continue
            match = re.match(r"^\s*\d+[:-](.*)$", line)
            if match:
                lines.append(match.group(1))
            elif line.startswith(("+", "-", " ")) and not line.startswith(("+++", "---")):
                lines.append(line[1:])
            else:
                lines.append(line)
        variants.append("\n".join(lines))
        whole = _shell_whole_file_read(command, body)
        for key in self.candidates:
            if not _command_mentions(command, key, effective):
                continue
            if _SHELL_WRITE_SHAPE.search(command):
                # The command may have rewritten the file; its prior full
                # content no longer proves anything about the current text.
                state = self.state(key)
                state.ranges = []
                state.complete = False
            if whole is not None:
                self.state(key).set_full(whole, cid, self.seq)
                continue
            for variant in variants:
                self.state(key).add_blob(variant, cid, self.seq)


def analyse_shown_content(
    events: Iterable[ToolCall | ToolResult],
) -> dict[str, EditCheck]:
    """Return the G5c check for every failed not-found edit in *events*."""
    ordered = sorted(
        enumerate(events),
        key=lambda item: (item[1].index, 0 if isinstance(item[1], ToolCall) else 1,
                          item[0]),
    )
    calls = [event for _, event in ordered if isinstance(event, ToolCall)]
    ledger = _Ledger(_candidate_paths(calls))
    for _, event in ordered:
        if isinstance(event, ToolCall):
            ledger.on_call(event)
        else:
            ledger.on_result(event)
    return ledger.checks
