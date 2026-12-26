"""Compare completed tool output without client transport metadata."""

from __future__ import annotations

import json
import re
from bisect import bisect_left

from src.engine.modeling.graph.queries import GraphIndex
from src.engine.modeling.tool_result import TOOL_CALL_CANCELLED


_TRANSPORT = re.compile(
    r"\A(?:[ \t]*(?:Created At:|Completed At:)[^\n]*\n){1,2}"
    r"[\s]*(?:(?:The command|Command) exited with code \d+\.[\s]*)?"
    r"[ \t]*(?:Command output:|Output:)[ \t]*\n"
)
_CHUNK = re.compile(
    r"\A(?:[ \t]*(?:Chunk ID:|Wall time:|Original token count:|Process exited with code )[^\n]*\n)+"
    r"[ \t]*(?:Final output:|Output:)[ \t]*\n"
)
# The same terminal envelope when the recorder kept the leading ``Command:``
# line as well: every header line is fixed-format and must be present in this
# order, so body text that merely mentions ``Command:``/``Output:`` is not cut.
_COMMAND_ENVELOPE = re.compile(
    r"\ACommand: [^\n]*\n"
    r"Chunk ID: [^\n]*\n"
    r"Wall time: [^\n]*\n"
    r"Process exited with code -?\d+[^\n]*\n"
    r"(?:Original token count: [^\n]*\n)?"
    r"(?:Final output:|Output:)[ \t]*\r?\n"
)
_NUMBERED = re.compile(r"^\s*(\d+)(?:: |\. |\t|→)(.*)$")
_NUMBERED_DOT = re.compile(r"^\s*\d+\. ")
_TOTAL_LINES = re.compile(r"^Total Lines: (\d+)[ \t]*\r?(?:\n|\Z)", re.M)
_CLOCK = re.compile(
    r"\A[ \t]*Created At:[^\n]*\n[ \t]*Completed At:[^\n]*\n"
)


def result_envelope_output(text: str) -> str:
    """Return the payload of a ``{"output": <str>, "metadata"/"exit_code": …}``
    result envelope — the shape executor harnesses serialize outcomes as —
    or *text* itself when the whole body is not such an envelope."""
    stripped = text.lstrip()
    if not stripped.startswith("{"):
        return text
    import json
    try:
        decoded = json.loads(stripped)
    except ValueError:
        return text
    if not isinstance(decoded, dict) or not isinstance(decoded.get("output"), str):
        return text
    if "exit_code" not in decoded and not isinstance(decoded.get("metadata"), dict):
        return text
    return decoded["output"]


def result_body(text: str) -> str:
    """Strip only a complete, fixed-format transport header, preserving the body."""
    if re.fullmatch(r"\s*\([^()\n]+ completed with no output\)\s*", text) or re.fullmatch(
        r"\s*<system-reminder>\s*Warning: the file exists but the contents are empty\.?\s*</system-reminder>\s*", text
    ):
        return ""
    match = _TRANSPORT.match(text) or _CHUNK.match(text) or _COMMAND_ENVELOPE.match(text)
    if match:
        return text[match.end():]
    # A serialized executor envelope may wrap a terminal result whose own
    # body starts with the same fixed header; decode it before giving up.
    decoded = result_envelope_output(text)
    if decoded is not text:
        match = (_TRANSPORT.match(decoded) or _CHUNK.match(decoded)
                 or _COMMAND_ENVELOPE.match(decoded))
        if match:
            return decoded[match.end():]
    from src.engine import settings
    if settings.enabled("RQ1_A1_CLOCK_HEADER"):
        clock = _CLOCK.match(text)
        if clock:
            return text[clock.end():]
    return decoded


def _outputs(idx, call, before=float("inf")):
    results = sorted((node for node in idx.results_for(call) if node.when_start < before),
                     key=lambda node: (node.when_start, node.node_id))
    if not results or any(not node.entity_keys.get("result_hash") for node in results):
        return None
    return [(node.status, result_body((node.what or "").removeprefix("tool result: ")))
            for node in results]


def _numbered(outputs):
    rows = {int(match[1]): match[2] for _, text in outputs for line in text.splitlines()
            if (match := _NUMBERED.match(line))}
    if rows:
        from src.engine import settings
        if settings.enabled("RQ1_A1_MD_LIST"):
            for _, text in outputs:
                visible = [line for line in text.splitlines() if line.strip()]
                hits = [line for line in visible if _NUMBERED.match(line)]
                # A real numbering tool numbers every line.  Sparse ``N. ``
                # lines among unnumbered ones are ordered-list items in the
                # file's own text, not the tool's line numbers.
                if len(hits) < len(visible) and any(
                        _NUMBERED_DOT.match(line) for line in hits):
                    return {}
    return rows


def _file_lines(outputs, ranges):
    numbered = _numbered(outputs)
    if numbered:
        return numbered
    if len(ranges) != 1 or len(outputs) != 1:
        return {}
    span = next(iter(ranges.values()))
    if not isinstance(span, list) or len(span) != 2 or not isinstance(span[0], int):
        return {}
    text = outputs[0][1]
    lines = text.splitlines()
    # A native continuation receipt lies outside the requested file lines.
    # Require the next offset and the body length to agree with the full slice;
    # the remaining-line count is not an EOF or whole-file proof.
    footer = re.search(r"\r?\n\r?\n\[([1-9]\d*) more lines in file\. Use offset=(\d+) to continue\.\]\s*\Z", text)
    if footer and isinstance(span[1], int) and int(footer[2]) == span[1] + 1:
        body = text[:footer.start()]
        content_lines = body.splitlines()
        if body.endswith(("\n", "\r")):
            content_lines.append("")
        if len(content_lines) == span[1] - span[0] + 1:
            lines = content_lines
    if span[1] is not None and (not isinstance(span[1], int) or len(lines) > span[1] - span[0] + 1):
        return {}
    return {span[0] + index: line for index, line in enumerate(lines)}


def _same_hashes(idx, first, second):
    def hashes(call, before):
        return [(node.status, node.entity_keys.get("result_hash"))
                for node in sorted(idx.results_for(call), key=lambda node: (node.when_start, node.node_id))
                if node.when_start < before]
    earlier, own = hashes(first, second.when_start), hashes(second, float("inf"))
    return bool(earlier) and earlier == own and all(value for _, value in own)


def _scoped_file_lines(outputs, ranges, call):
    """Line numbers are local to a file, including explicit Python sections."""
    from src.engine.semantics.python_reads import python_read_output, python_read_ranges
    from src.engine.modeling.observation.evidence import may_be_same_file
    from src.engine.semantics.read_coverage import numbered_shell_output, segmented_shell_output

    if len(outputs) > 1:
        # Executor traces carry an empty result placeholder before the body of
        # the same shell call (the ledger has the same rule).  The placeholder
        # is transport, not a second output: compare the real bodies only.
        nonempty = [row for row in outputs if row[1].strip()]
        if nonempty and all(status != "error" for status, _ in nonempty):
            outputs = nonempty

    try:
        parameters = json.loads((call.entity_keys or {}).get('action_detail') or '{}')
    except (TypeError, ValueError):
        parameters = {}
    command = (parameters.get('command') or parameters.get('cmd') or parameters.get('CommandLine')) if isinstance(parameters, dict) else None
    if python_read_ranges(command) is not None:
        if len(outputs) != 1:
            return {}
        lines = python_read_output(command, outputs[0][1])
        if lines is None:
            return {}
        result = {}
        for (path, number), value in lines.items():
            matches = [known for known in ranges if may_be_same_file(path, known)]
            if len(matches) != 1:
                return {}
            result[matches[0], number] = value
        return result
    if len(ranges) != 1:
        return {}
    path = next(iter(ranges))
    formatted = numbered_shell_output(command, outputs[0][1]) if len(outputs) == 1 else None
    if formatted is None and len(outputs) == 1:
        formatted = segmented_shell_output(command, outputs[0][1])
    lines = formatted if formatted is not None else _file_lines(outputs, ranges)
    return {(path, number): value for number, value in lines.items()}


def returned_read_ranges(results, ranges):
    """Clip an overlong request only to complete lines proven by its result."""
    from src.engine.semantics.results import _TRUNCATION

    if (not results or not ranges or len(ranges) != 1
            or any(event.status == "error" or event.result_status != "complete"
                   or not event.content or _TRUNCATION.search(event.content) for event in results)):
        return ranges
    path, span = next(iter(ranges.items()))
    if (not isinstance(span, list) or len(span) != 2
            or not all(isinstance(value, int) for value in span)):
        return ranges
    outputs = [(event.status, result_body(event.content)) for event in results]
    lines = _numbered(outputs)
    if lines:
        end = max(lines)
    else:
        totals = [int(match[1]) for _, text in outputs for match in _TOTAL_LINES.finditer(text)]
        if not totals:
            return ranges
        end = min(totals)
        lines = _file_lines([(status, _TOTAL_LINES.sub("", text))
                             for status, text in outputs], ranges)
    if span[0] <= end < span[1] and all(i in lines for i in range(span[0], end + 1)):
        return {path: [span[0], end]}
    return ranges


def _project_read_lines(lines, command):
    """Apply only the current read's proven line-preserving colour filter."""
    from src.engine.semantics.shell import parse_shell_read
    from src.engine.semantics.shell_words import _segments

    if not isinstance(command, str):
        return lines
    read, segments = parse_shell_read(command), _segments(command)
    if (read is None or len(read.targets) != 1 or not segments or len(segments) != 1
            or ["sed", r"s/\x1b\[[0-9;]*m//g"] not in segments[0][1:]):
        return lines
    return {key: re.sub(r"\x1b\[[0-9;]*m", "", value) for key, value in lines.items()}


def _call_path_lines(outputs, ranges, command):
    """``{(registered path, line): text}`` for one read call's output.

    Single-path calls reuse the existing decoders; multi-path reads decode
    through the per-path segmented/numbered partitions or explicit Python
    sections.  ``{}`` means the output could not be bound to lines.
    """
    from src.engine.semantics.python_reads import python_read_output, python_read_ranges
    from src.engine.modeling.observation.evidence import may_be_same_file
    from src.engine.semantics.read_coverage import (
        find_path_lines, numbered_path_lines, numbered_shell_output,
        segmented_path_lines, segmented_shell_output)

    if not ranges or len(outputs) != 1:
        return {}
    found = find_path_lines(command, outputs[0][1])
    if found is not None:
        result = {}
        for path, lines in found.items():
            matches = [known for known in ranges if may_be_same_file(path, known)]
            if len(matches) != 1:
                return {}
            for number, value in lines.items():
                result[matches[0], number] = value
        return result
    if python_read_ranges(command) is not None:
        lines = python_read_output(command, outputs[0][1])
        if lines is None:
            return {}
        result = {}
        for (path, number), value in lines.items():
            matches = [known for known in ranges if may_be_same_file(path, known)]
            if len(matches) != 1:
                return {}
            result[matches[0], number] = value
        return result
    if len(ranges) == 1:
        path = next(iter(ranges))
        formatted = numbered_shell_output(command, outputs[0][1])
        if formatted is None:
            formatted = segmented_shell_output(command, outputs[0][1])
        lines = formatted if formatted is not None else _file_lines(outputs, ranges)
        return {(path, number): value for number, value in lines.items()}
    decoded = segmented_path_lines(command, outputs[0][1])
    if decoded is None:
        decoded = numbered_path_lines(command, outputs[0][1])
    if not decoded:
        return {}
    result = {}
    for path, lines in decoded.items():
        matches = [known for known in ranges if may_be_same_file(path, known)]
        if len(matches) != 1:
            return {}
        for number, value in lines.items():
            result[matches[0], number] = value
    return result


def same_read_paths(earlier, own, earlier_ranges=None, own_ranges=None, *,
                    earlier_command=None, own_command=None) -> bool:
    """Per-path variant of :func:`same_read_result` for multi-path reads.

    The earlier observation is confirmed only on the paths it shares with the
    pending request: every shared path must show identical overlapping lines.
    A stale shared path fails the whole prior; paths only one side read are
    not evidence either way.
    """
    from src.engine.semantics.results import _TRUNCATION
    from src.engine.modeling.observation.evidence import may_be_same_file

    if any(not results or any(event.status == "error" or event.result_status != "complete"
                             or not event.content or _TRUNCATION.search(event.content)
                             for event in results) for results in (earlier, own)):
        return False
    first = [(event.status, result_body(event.content)) for event in earlier]
    second = [(event.status, result_body(event.content)) for event in own]
    if earlier_ranges is None and own_ranges is None:
        return [text for _, text in first] == [text for _, text in second]
    if not earlier_ranges or not own_ranges:
        return False
    left = _call_path_lines(first, earlier_ranges, earlier_command)
    right = _call_path_lines(second, own_ranges, own_command)
    if left and not right and len(second) == 1:
        from src.engine import settings
        if not settings.enabled("RQ1_A1_FIND_READ"):
            return False
        # Whole-body containment: the pending's output cannot be split into
        # per-path sections (every segment underflowed), but the earlier
        # side already proved each pending path's shown lines.  If the
        # pending's body equals those proven sections concatenated in the
        # pending's own target order, every line it returned was already
        # shown — stronger than an overlap check, it also proves the
        # otherwise undecidable section boundary.
        from src.engine.semantics.shell import parse_shell_read
        read = parse_shell_read(own_command)
        targets = (read.targets if read is not None and read.targets
                   and len(read.targets) == len(own_ranges) else None)
        if targets is not None:
            left_lines: dict[str, dict[int, str]] = {}
            for (path, number), value in left.items():
                left_lines.setdefault(path, {})[number] = value
            body: list[str] = []
            for target in targets:
                match = next((path for path in left_lines
                              if may_be_same_file(target.path, path)), None)
                if match is None:
                    return False
                lines = left_lines[match]
                body.extend(lines[number] for number in sorted(lines))
            return body == second[0][1].splitlines()
    if not left or not right:
        return False
    left_paths = {path for path, _ in left}
    right_paths = {path for path, _ in right}
    shared = []
    for path in left_paths:
        match = path if path in right_paths else next(
            (candidate for candidate in right_paths if may_be_same_file(path, candidate)),
            None)
        if match is not None:
            shared.append((path, match))
    if not shared:
        return False
    for left_path, right_path in shared:
        overlap = {number for path, number in left if path == left_path} & {
            number for path, number in right if path == right_path}
        if overlap and all(left[left_path, number] == right[right_path, number]
                           for number in overlap):
            continue
        if _tail_anchored(left_path, right_path, earlier_ranges, right,
                          first, earlier_command):
            continue
        return False
    return True


def _tail_anchored(left_path, right_path, earlier_ranges, own_lines,
                   first_outputs, earlier_command) -> bool:
    """The earlier read's last target is proven by the output's own suffix.

    A compound read may underflow on an earlier file, making the split point
    undecidable.  The final target's section is still always the output's
    tail: if its last ``t`` lines equal the pending's proven lines starting
    at the target's declared first line, the earlier call showed exactly
    that content for that file.
    """
    from src.engine.semantics.shell import parse_shell_read
    from src.engine.modeling.observation.evidence import may_be_same_file

    if len(first_outputs) != 1:
        return False
    read = parse_shell_read(earlier_command)
    if read is None or not read.targets:
        return False
    if not may_be_same_file(read.targets[-1].path, left_path):
        return False
    span = earlier_ranges.get(left_path)
    if not isinstance(span, list) or len(span) != 2 or not isinstance(span[0], int):
        return False
    start, end = span
    numbers = sorted(number for path, number in own_lines if path == right_path
                     and number >= start and (end is None or number <= end))
    if not numbers or numbers != list(range(start, start + len(numbers))):
        return False
    tail = first_outputs[0][1].splitlines()[-len(numbers):]
    return len(tail) == len(numbers) and all(
        tail[index] == own_lines[right_path, number]
        for index, number in enumerate(numbers))


def same_read_result(earlier, own, earlier_ranges=None, own_ranges=None, *,
                     earlier_command=None, own_command=None) -> bool:
    """Complete visible read results confirm only the range they both show."""
    from src.engine.semantics.results import _TRUNCATION
    from src.engine.semantics.read_coverage import numbered_shell_output, segmented_shell_output
    from src.engine.modeling.observation.evidence import may_be_same_file

    if any(not results or any(event.status == "error" or event.result_status != "complete"
                             or not event.content or _TRUNCATION.search(event.content)
                             for event in results) for results in (earlier, own)):
        return False
    first = [(event.status, result_body(event.content)) for event in earlier]
    second = [(event.status, result_body(event.content)) for event in own]
    if earlier_ranges is None and own_ranges is None:
        return [text for _, text in first] == [text for _, text in second]
    if not earlier_ranges or not own_ranges or len(earlier_ranges) != 1 or len(own_ranges) != 1:
        return False
    path = next(iter(earlier_ranges))
    own_path = path if path in own_ranges else next(
        (candidate for candidate in own_ranges
         if may_be_same_file(path, candidate)), None)
    if own_path is None:
        return False
    first_ranges = returned_read_ranges(earlier, earlier_ranges)
    second_ranges = returned_read_ranges(own, own_ranges)
    if first_ranges != earlier_ranges or second_ranges != own_ranges:
        first = [(status, _TOTAL_LINES.sub("", text)) for status, text in first]
        second = [(status, _TOTAL_LINES.sub("", text)) for status, text in second]
    earlier_ranges, own_ranges = first_ranges, second_ranges
    a, b = earlier_ranges[path], own_ranges[own_path]
    if any(not isinstance(span, list) or len(span) != 2 or not isinstance(span[0], int)
           for span in (a, b)):
        return False
    if a == b and [text for _, text in first] == [text for _, text in second]:
        return True
    left = numbered_shell_output(earlier_command, first[0][1]) if len(first) == 1 else None
    right = numbered_shell_output(own_command, second[0][1]) if len(second) == 1 else None
    if left is None and len(first) == 1:
        left = segmented_shell_output(earlier_command, first[0][1])
        if left:
            a = [min(left), max(left)]
    if right is None and len(second) == 1:
        right = segmented_shell_output(own_command, second[0][1])
        if right:
            b = [min(right), max(right)]
    if left is None:
        left = _file_lines(first, earlier_ranges)
    if right is None:
        right = _file_lines(second, own_ranges)
    if not left or not right:
        return False
    left = _project_read_lines(left, own_command)
    start = max(a[0], b[0])
    end = min(a[1] if a[1] is not None else max(left),
              b[1] if b[1] is not None else max(right))
    return start <= end and all(i in left and i in right and left[i] == right[i]
                                for i in range(start, end + 1))


def changed_result(graph, call, *, idx=None) -> bool:
    """Whether this call's own complete result disproves an earlier observation.

    A missing/incomplete result proves no difference. File reads compare the
    literal overlapping lines; other observations use the nearest identical
    request in this session, never a future call or result.
    """
    if idx is None:
        idx = GraphIndex(graph)
    own = _outputs(idx, call)
    if own is None:
        return False
    keys = call.entity_keys or {}
    if (keys.get("evidence_observation") == "read_only_command" and graph.facts is not None
            and graph.facts.repeated_command_view(keys.get("call_id")) is not None):
        return False
    if keys.get("evidence_observation") == "file_read":
        if graph.facts is not None and graph.facts.unchanged_read(keys.get("call_id")) is not None:
            # A verified native version receipt replaces transport text, not
            # the file's content. Reuse exactly the detector's provenance gate.
            return False
        request = json.loads(keys.get("evidence_request_ranges") or "{}")
        lines = _scoped_file_lines(own, request, call)
        try:
            parameters = json.loads(keys.get("action_detail") or "{}")
        except (TypeError, ValueError):
            parameters = {}
        command = (parameters.get("command") or parameters.get("cmd") or parameters.get("CommandLine")) if isinstance(parameters, dict) else None
        if lines:
            entries = json.loads(keys.get("evidence_valid_observations") or "[]")
            executions = idx.executions_by_tool_use_id()
            compared = set()
            entries.sort(key=lambda entry: executions[entry["tool_use_id"]].when_start
                         if entry.get("tool_use_id") in executions else float("-inf"), reverse=True)
            for entry in entries:
                prior = executions.get(entry.get("tool_use_id"))
                output = _outputs(idx, prior, call.when_start) if prior is not None else None
                if output is None:
                    continue
                if _same_hashes(idx, prior, call):
                    compared.update(_scoped_file_lines(output, entry.get("ranges") or {}, prior))
                    continue
                earlier = _scoped_file_lines(output, entry.get("ranges") or {}, prior)
                earlier = _project_read_lines(earlier, command)
                overlap = (lines.keys() & earlier.keys()) - compared
                if any(lines[i] != earlier[i] for i in overlap):
                    return True
                compared.update(overlap)
            if compared:
                return False

    def groups():
        found = {}
        for node in idx.protocol_executions("rq1-v1"):
            signature = node.entity_keys.get("request_signature")
            if signature:
                key = (node.session_id, node.entity_keys.get("tool_name"), signature)
                found.setdefault(key, []).append((node.when_start, node.node_id))
        return found

    signature = keys.get("request_signature")
    if not signature:
        return False
    candidates = idx.memo(("completed-output-groups",), groups).get(
        (call.session_id, keys.get("tool_name"), signature), [])
    position = bisect_left(candidates, (call.when_start, call.node_id))
    prior = None
    for _, node_id in reversed(candidates[:position]):
        candidate = idx.require(node_id)
        results = [result for result in idx.results_for(candidate) if result.when_start < call.when_start]
        if results and all(
            "result_excerpt" in result.entity_keys
            and result.entity_keys.get("result_excerpt_truncated") != "true"
            and TOOL_CALL_CANCELLED.search(result.entity_keys["result_excerpt"])
            for result in results
        ):
            continue
        prior = candidate
        break
    if prior is None:
        return False
    if _same_hashes(idx, prior, call):
        return False
    earlier = _outputs(idx, prior, call.when_start)
    if earlier is None:
        return False
    return ([text for _, text in own] != [text for _, text in earlier]
            or (all(status == "failed" for status, _ in earlier)
                and any(status == "completed" for status, _ in own)))


_ECHO_PARTIAL = re.compile(
    r"does NOT show the entire|\[\d+ more lines", re.IGNORECASE)
_ECHO_NUMBER = re.compile(r"^\s*\d+\s*[→\t|:]\s?")
_ECHO_WRAPPER = re.compile(
    r"^\s*(?:<file>|</file>|<path>|<type>|<content>|</content>|File:|"
    r"Created At:|Completed At:|Total lines:|Showing lines |\(End of file|"
    r"\[\d+ more lines)")


def _denumbered(lines: list[str]) -> list[str]:
    """Strip a leading ``N→``/``N:``/``N<TAB>`` gutter when it is consistent."""
    solid = [line for line in lines if line.strip()]
    marked = sum(1 for line in solid if _ECHO_NUMBER.match(line))
    if solid and marked * 5 >= len(solid) * 4:
        lines = [_ECHO_NUMBER.sub("", line) for line in lines]
    while lines and not lines[0].strip():
        lines = lines[1:]
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    return lines


def result_covers(earlier, own) -> bool:
    """Earlier complete results already show everything the repeat shows.

    Line numbering is stripped on both sides (``N→``/``N:``/``N<TAB>``
    gutters), so a numbered read is covered by an unnumbered ``tail``/echo
    that returned the same text. The repeated result must appear as an
    ordered subsequence of the earlier output.
    """
    from src.engine.semantics.results import _TRUNCATION

    if any(not results or any(event.status == "error" or event.result_status != "complete"
                             or not event.content or _TRUNCATION.search(event.content)
                             for event in results) for results in (earlier, own)):
        return False
    if any(_ECHO_PARTIAL.search(event.content or "") for event in own):
        # A self-declared partial view may hide state the earlier read never
        # showed; containment of a truncated window proves nothing.
        return False
    if any(_ECHO_PARTIAL.search(event.content or "") for event in earlier):
        # An earlier read that admits more unseen lines cannot prove it
        # observed everything the repeat shows.
        return False
    earlier_lines = _denumbered(
        [line for event in earlier for line in result_body(event.content).splitlines()
         if not _ECHO_WRAPPER.match(line)])
    own_lines = _denumbered(
        [line for event in own for line in result_body(event.content).splitlines()
         if not _ECHO_WRAPPER.match(line)])
    if not own_lines:
        return False
    it = iter(earlier_lines)
    return all(any(line == candidate for candidate in it) for line in own_lines)


def result_dependent(verdict, call=None) -> bool:
    """Only the A.1/C.1 rules whose premise is an unchanged observation."""
    observation = (call.entity_keys or {}).get("evidence_observation") if call is not None else None
    if verdict.get("decided_by") == "rule1" or verdict.get("kind") == "repetition_read:v1":
        return observation not in {"web", "search"}
    return verdict.get("kind") in {
        "repetition_read:v1", "blind_retry:v1", "idle_loop:v1", "poll_repeat:v1",
    }
