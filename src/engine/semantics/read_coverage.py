"""Visible read ranges and unions, independent of labels and unit identities."""

import math
import re


def _read_segments(command):
    from src.engine import settings
    from src.engine.semantics.shell_words import _segments

    segments = _segments(command)
    if segments is None and settings.enabled("RQ1_A1_SEGMENT_READS"):
        segments = _segments(command, semicolons=True)
    return segments


def segmented_shell_output(command, content):
    """Decode adjacent plain sed ranges of one file, including one shared line.

    Every non-final segment must be full. A short final segment can reach EOF;
    wider overlaps, gaps and extra commands cannot establish these boundaries.
    Callers must separately require complete, successful output.
    """
    from src.engine.semantics.shell import _nl_all_lines, parse_shell_read

    if not isinstance(command, str) or not isinstance(content, str):
        return None
    segments, read = _read_segments(command), parse_shell_read(command)
    if (not read or read.numbered or len(read.targets) < 2 or not segments
            or len(segments) != len(read.targets)
            or any(len(segment) != 1 or segment[0][0] != 'sed' for segment in segments)):
        return None
    targets = read.targets
    if any(target.path != targets[0].path or target.end is None for target in targets):
        return None
    if any(right.start not in {left.end, left.end + 1}
           for left, right in zip(targets, targets[1:])):
        return None
    lines, offset, result = content.splitlines(), 0, {}
    for index, target in enumerate(targets):
        count = target.end - target.start + 1
        part = lines[offset:offset + count]
        if not part or index < len(targets) - 1 and len(part) != count:
            return None
        for number, line in enumerate(part, target.start):
            if number in result and result[number] != line:
                return None
            result[number] = line
        offset += len(part)
    return result if offset == len(lines) else None


def segmented_path_lines(command, content):
    """Per-path line maps for a compound of bounded sed reads.

    Like :func:`segmented_shell_output`, but the segments may name different
    files: range adjacency is required only between two segments of the same
    path.  Every non-final segment must still produce its full declared count,
    so each file boundary in the concatenated output is proven.
    """
    from src.engine.semantics.shell import _nl_all_lines, parse_shell_read

    if not isinstance(command, str) or not isinstance(content, str):
        return None
    segments, read = _read_segments(command), parse_shell_read(command)
    if (not read or read.numbered or len(read.targets) < 2 or not segments
            or len(segments) != len(read.targets)
            or any(len(segment) != 1 or segment[0][0] != 'sed' for segment in segments)):
        return None
    targets = read.targets
    if any(target.end is None for target in targets):
        return None
    if any(left.path == right.path and right.start not in {left.end, left.end + 1}
           for left, right in zip(targets, targets[1:])):
        return None
    lines, offset, result = content.splitlines(), 0, {}
    for index, target in enumerate(targets):
        count = target.end - target.start + 1
        part = lines[offset:offset + count]
        if not part or index < len(targets) - 1 and len(part) != count:
            return None
        path_map = result.setdefault(target.path, {})
        for number, line in enumerate(part, target.start):
            if number in path_map and path_map[number] != line:
                return None
            path_map[number] = line
        offset += len(part)
    return result if offset == len(lines) else None


_NUMBERED_SPLIT = re.compile(r"^\s*(\d+)(?:: |\. |\t|→)(.*)$")


def numbered_path_lines(command, content):
    """Per-path line maps for a compound of numbered (``nl|sed``) reads.

    The returned line numbers are self-describing: each target's section must
    start at its declared first line and run consecutively.  A target may
    underflow only as the final section (a short file ends the output); a
    zero-line section mid-compound is ambiguous and fails the decode.
    """
    from src.engine.semantics.shell import _nl_all_lines, parse_shell_read

    if not isinstance(command, str) or not isinstance(content, str):
        return None
    segments, read = _read_segments(command), parse_shell_read(command)
    if (not read or not read.numbered or len(read.targets) < 2 or not segments
            or len(segments) != len(read.targets)):
        return None
    lines, result = content.splitlines(), {}
    offset = 0
    for index, target in enumerate(read.targets):
        declared = None if target.end is None else target.end - target.start + 1
        path_map = {}
        expected = target.start
        while offset < len(lines):
            match = _NUMBERED_SPLIT.match(lines[offset])
            if match is None or int(match[1]) != expected:
                break
            path_map[expected] = match[2]
            expected += 1
            offset += 1
        if not path_map:
            return None
        if index < len(read.targets) - 1 and declared is not None and len(path_map) != declared:
            return None
        existing = result.setdefault(target.path, {})
        if any(number in existing and existing[number] != line for number, line in path_map.items()):
            return None
        existing.update(path_map)
    return result if offset == len(lines) else None


def numbered_shell_output(command, content):
    """Decode a proven whole-file awk numbering format, not arbitrary colons.

    The command fixes NR and $0; sequential returned numbers and successful,
    complete transport (checked by callers) then prove the file's last line.
    """
    from src.engine.semantics.shell import _nl_all_lines, parse_shell_read

    if not isinstance(command, str) or not isinstance(content, str):
        return None
    segments = _read_segments(command)
    read = parse_shell_read(command)
    if (not segments or len(segments) != 1 or len(segments[0]) != 1
            or read is None or len(read.targets) != 1
            or (read.targets[0].start, read.targets[0].end) != (1, None)):
        return None
    words = segments[0][0]
    if words[0] == 'nl' and _nl_all_lines(words[1:]):
        # ``nl -ba F`` numbers every returned line; sequential numbers from 1
        # with a successful, complete receipt prove the file's last line.
        if read.numbered and len(words) >= 2:
            result = {}
            pattern = re.compile(r'^\s*(\d+)\t(.*)$')
            for expected, line in enumerate(content.splitlines(), 1):
                match = pattern.fullmatch(line)
                if match is None or int(match[1]) != expected:
                    return None
                result[expected] = match[2]
            return result or None
        return None
    if len(words) != 3 or words[0] != 'awk':
        return None
    form = re.fullmatch(r'\{\s*printf\s+"%\d*d:( ?)%s\\n"\s*,\s*NR\s*,\s*\$0\s*\}', words[1])
    if form is None:
        return None
    result = {}
    pattern = re.compile(r'^\s*(\d+):' + re.escape(form[1]) + r'(.*)$')
    for expected, line in enumerate(content.splitlines(), 1):
        match = pattern.fullmatch(line)
        if match is None or int(match[1]) != expected:
            return None
        result[expected] = match[2]
    return result


def read_extent(requested, content, *, complete):
    """Separate transport completeness, observed range and whole-file evidence.

    Native Antigravity receipts give Total Lines/Showing lines; OpenCode gives
    an end-of-file total. A short returned tail is not a complete short file.
    Truncation cannot turn a long request into an edit-alignment exemption.
    """
    result = {'range': None, 'total_lines': None, 'whole_file': None,
              'alignment_fragment': False}
    if (not isinstance(requested, (list, tuple)) or len(requested) != 2
            or not isinstance(requested[0], int)
            or requested[1] is not None and not isinstance(requested[1], int)
            or not content or content.startswith('File unchanged since last read.')):
        return result
    start, end = requested
    truncated = not complete or bool(re.search(r'(?i)output truncated|lines omitted|bytes omitted', content))
    total_match = re.search(r'(?m)^Total Lines:\s*(\d+)\s*$|^\(End of file - total (\d+) lines\)\s*$', content)
    total = int(next(v for v in total_match.groups() if v is not None)) if total_match else None
    shown = re.search(r'(?m)^Showing lines (\d+)\s*(?:to|-)\s*(\d+)(?:\s+of\s+(\d+))?\s*$', content)
    if total is None and shown and shown.group(3):
        total = int(shown.group(3))
    numbers = []
    for line in content.splitlines():
        match = re.match(r'^\s*(\d+)(?:\t|→|:)', line)
        if match:
            number = int(match.group(1))
            if numbers and number != numbers[-1] + 1:
                break
            numbers.append(number)
        elif numbers:
            break
    if truncated:
        result['whole_file'] = False
        if not numbers:
            return result
        start = max(start, numbers[0])
        end = min(end if end is not None else math.inf, numbers[-1])
    elif shown:
        start = max(start, int(shown.group(1)))
        end = min(end if end is not None else math.inf, int(shown.group(2)))
    if total is not None and not truncated:
        end = min(end if end is not None else total, total)
        result['total_lines'] = total
        result['whole_file'] = start == 1 and end == total
    if end is not None and start > end:
        return result
    result['range'] = [start, end]
    result['alignment_fragment'] = bool(
        not truncated and end is not None and 1 <= end - start + 1 <= 5
        and result['whole_file'] is not True
    )
    return result


def covered_by(request, observations):
    """Every requested range must be covered by valid ranges of that same file.

    None as an endpoint means a proven unbounded range, not missing evidence.
    Missing ranges must be omitted by the caller. Validity is established by
    the graph's time/resource/version checks before invoking this function.
    """
    if not request:
        return False
    for path, wanted in request.items():
        if not wanted or len(wanted) != 2:
            return False
        cursor, end = wanted[0], wanted[1] if wanted[1] is not None else math.inf
        spans = [row[path] for row in observations if row.get(path) and len(row[path]) == 2]
        for left, right in sorted(spans, key=lambda span: span[0]):
            right = math.inf if right is None else right
            if left > cursor:
                break
            if right >= end:
                break
            cursor = max(cursor, right + 1)
        else:
            return False
        if left > cursor or right < end:
            return False
    return True


def find_path_lines(command, content):
    """``{printed path: {line: text}}`` for a ``find -print -exec`` read.

    Each ``-print`` line opens a section; the exec'd read then emits the
    file's lines starting at its declared first line, so section line N maps
    to ``start + N - 1``.  Two boundary shapes exist: a clean ``DIR/NAME``
    line, and a *glued* one — when a file's last line has no trailing
    newline, ``-print`` continues on the same line, leaving ``<tail>DIR/NAME``.
    A glued boundary is split only when ``DIR/`` directly follows an
    alphanumeric character (``build`` + ``commands/x``); content that merely
    contains a path mention — ``./commands/x``, ``cat commands/x`` — keeps
    ``/``, whitespace or a quote before ``DIR/`` and stays content.

    Output before the first boundary cannot be attributed and makes the
    whole decode abstain.
    """
    from src.engine.semantics.shell import find_read

    if not isinstance(command, str) or not isinstance(content, str):
        return None
    found = find_read(command)
    if found is None:
        return None
    directories, target = found
    if target.start is None:
        return None

    def boundary_of(line: str) -> tuple[str, str] | None:
        """``(head, printed path)`` when ``line`` opens a section."""
        for directory in directories:
            prefix = directory.rstrip("/") + "/"
            if line.startswith(prefix) and len(line) > len(prefix):
                return "", line
            index = line.rfind(prefix)
            if (index > 0 and line[index - 1].isalnum()
                    and len(line) > index + len(prefix)):
                return line[:index], line[index:]
        return None

    result: dict[str, dict[int, str]] = {}
    current: str | None = None
    expected = 0
    for line in content.splitlines():
        boundary = boundary_of(line)
        if boundary is not None:
            head, path = boundary
            if current is not None and head:
                result[current][expected] = head
            current = path
            expected = target.start
            result[current] = {}
            continue
        if current is None:
            return None
        result[current][expected] = line
        expected += 1
    return result if current is not None and any(result.values()) else None
