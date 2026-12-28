"""Literal head/tail views without resolving dynamic file expressions."""

import re

from src.engine.semantics.shell_words import (
    _tokenize_command,
    classify_command,
    command_effect,
    remote_scoped_path,
    ssh_remote_command,
)

_PROCESS_STATE_VIEW = re.compile(
    r"(?:^|[\s;&|>])(?:ps|pgrep|lsof|netstat|ss|top|htop|jobs|df|du|free|uptime|tasklist|systemctl\s+status|journalctl)\b",
    re.IGNORECASE,
)
_CLOCK_STATE_VIEW = re.compile(r"\bdate\b|\$\(\s*date\b", re.IGNORECASE)
_GIT_FETCH_PULL_VIEW = re.compile(r"(?:^|[\s;&|])git\s+(?:fetch|pull)\b", re.IGNORECASE)
_REMOTE_QUERY_VIEW = re.compile(
    r"^\s*gh\s+(?:(?:pr|issue|release|repo)\s+view\b|api\s+(?!-X\s*(?:POST|PUT|PATCH|DELETE)\b)\S+)",
    re.IGNORECASE,
)


def _words_view(words):
    if not words or words[0] not in {'head', 'tail'}:
        return None
    bound = index = None
    if (len(words) == 4 and words[1] == '-n'
            and words[2].isdigit() and int(words[2]) >= 1):
        bound, index = int(words[2]), 3
    elif (len(words) == 3 and words[1].startswith('-')
            and words[1][1:].isdigit() and int(words[1][1:]) >= 1):
        bound, index = int(words[1][1:]), 2
    if bound is None:
        return None
    path = words[index]
    if (not path or path.startswith('-')
            or any(char in path for char in '$*?[]')):
        return None
    return words[0], path, bound


def _filter_bound(words):
    """A trailing ``tail -n N`` / ``head -N`` pipeline stage (no path)."""
    if not words or words[0] not in {'head', 'tail'}:
        return None
    if len(words) == 3 and words[1] == '-n' and words[2].isdigit() and int(words[2]) >= 1:
        return words[0], int(words[2])
    if (len(words) == 2 and words[1].startswith('-')
            and words[1][1:].isdigit() and int(words[1][1:]) >= 1):
        return words[0], int(words[1][1:])
    return None


def _local_view(command):
    tokens = _tokenize_command(command)
    if tokens is None:
        return None
    pipes = [index for index, (value, operator) in enumerate(tokens)
             if operator and value == '|']
    if pipes:
        # fix1126-d: ``tail -n A FILE | tail -n B`` is the tail of the same
        # file with bound B; ``head ... | head ...`` keeps the smaller bound.
        if len(pipes) != 1:
            return None
        left = [value for value, operator in tokens[:pipes[0]] if not operator]
        right = [value for value, operator in tokens[pipes[0] + 1:] if not operator]
        first, second = _words_view(left), _filter_bound(right)
        if first is None or second is None or first[0] != second[0]:
            return None
        bound = min(first[2], second[1]) if first[0] == 'head' else second[1]
        return first[0], first[1], bound
    if any(operator for _, operator in tokens):
        return None
    return _words_view([value for value, _ in tokens])


def _git_status_view(command):
    tokens = _tokenize_command(command)
    if tokens is None or any(operator for _, operator in tokens):
        return None
    words = [value for value, _ in tokens]
    if not words or words[0].rsplit('/', 1)[-1].casefold() != 'git':
        return None
    index = 1
    root = None
    while index < len(words):
        word = words[index]
        if word == '-C' and index + 1 < len(words):
            root = words[index + 1]
            index += 2
            continue
        if word.startswith('--git-dir='):
            root = word.split('=', 1)[1].removesuffix('/.git') or word.split('=', 1)[1]
            index += 1
            continue
        if word in {'--no-pager', '--no-optional-locks'}:
            index += 1
            continue
        break
    if index >= len(words) or words[index] != 'status':
        return None
    arguments = tuple(words[index + 1:])
    detail = ' '.join(arguments) if arguments else 'default'
    return 'git-status', root or '.', detail


def _exact_local_view(command):
    """A full-output view for a provably local, non-moving read-only command."""
    if not isinstance(command, str) or not command.strip():
        return None
    if command_effect(command) != 'read_only':
        return None
    if _PROCESS_STATE_VIEW.search(command) or _CLOCK_STATE_VIEW.search(command):
        return None
    if _GIT_FETCH_PULL_VIEW.search(command):
        return None
    return 'exact-local', ' '.join(command.split()), 0


def compound_command_views(command):
    """Proven views for each top-level segment of a read-only compound command."""
    views = []
    for segment in split_compound_segments(command):
        view = command_view(segment)
        if view is not None:
            views.append(view)
    return views


def _remote_query_pipeline_view(command):
    """A bounded view of a read-only remote query piped through head/tail."""
    if not isinstance(command, str) or "|" not in command:
        return None
    base = pipeline_base_text(command)
    if not base or not _REMOTE_QUERY_VIEW.search(base):
        return None
    rest = command[len(base):].lstrip()
    if not rest.startswith("|") or rest.startswith("||"):
        return None
    suffix = rest[1:].strip()
    if not suffix or "|" in suffix or any(op in suffix for op in ("&&", ";", "\n")):
        return None
    tokens = _tokenize_command(suffix)
    if tokens is None or any(operator for _, operator in tokens):
        return None
    bound = _filter_bound([value for value, _ in tokens])
    if bound is None:
        return None
    return bound[0], " ".join(base.split()), bound[1]


def command_view(command):
    if not isinstance(command, str):
        return None
    remote_query = _remote_query_pipeline_view(command)
    if remote_query is not None:
        return remote_query
    # fix1126-d (attr-pri2 P2-7): view an ssh-wrapped head/tail on the remote
    # path, keeping the host in the identity.
    remote = ssh_remote_command(command)
    if remote is not None:
        host, inner = remote
        view = _local_view(inner)
        if view is None:
            return None
        return view[0], remote_scoped_path(host, view[1]), view[2]
    if classify_command(command) != 'read_only':
        return None
    query = '$(git rev-parse --git-common-dir)'
    marker = '__rq1_git_directory_query__'
    if marker in command or '\\' in command or query in command and "'" in command:
        return None
    view = _local_view(command.replace(query, marker))
    if view is not None:
        return view[0], view[1].replace(marker, query), view[2]
    git_view = _git_status_view(command)
    if git_view is not None:
        return git_view
    return _exact_local_view(command)


def split_compound_segments(command):
    """Raw ``;``/newline/``&&``-separated segments, quote/escape/paren aware.

    Returns the literal segment texts (stripped), preserving inner quotes —
    a segment is the smallest recorded sub-observation of a compound call.
    Unparseable input yields an empty list rather than a partial guess.
    """
    if not isinstance(command, str) or not command.strip():
        return []
    parts = []
    start = 0
    quote = None
    escaped = False
    depth = 0
    index = 0
    while index < len(command):
        char = command[index]
        if escaped:
            escaped = False
            index += 1
            continue
        if char == '\\' and quote != "'":
            escaped = True
            index += 1
            continue
        if quote:
            if char == quote:
                quote = None
            index += 1
            continue
        if char in "\"'":
            quote = char
            index += 1
            continue
        if char == '(':
            depth += 1
        elif char == ')':
            depth = max(depth - 1, 0)
        elif depth == 0 and (char in ';\n' or command[index:index + 2] == '&&'):
            parts.append(command[start:index].strip())
            index += 2 if command[index:index + 2] == '&&' else 1
            start = index
            continue
        index += 1
    if quote is not None:
        return []
    parts.append(command[start:].strip())
    return [part for part in parts if part]


def pipeline_base_text(command):
    """The command text before the first top-level ``|`` (quotes/escapes aware)."""
    if not isinstance(command, str):
        return None
    quote = None
    escaped = False
    depth = 0
    for index, char in enumerate(command):
        if escaped:
            escaped = False
            continue
        if char == '\\' and quote != "'":
            escaped = True
            continue
        if quote:
            if char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
            continue
        if char == '(':
            depth += 1
        elif char == ')':
            depth = max(depth - 1, 0)
        elif char == '|' and depth == 0 and command[index:index + 2] != '||':
            return command[:index].strip()
    return command.strip()


def view_payload_covered(earlier, current, prior_view, own_view):
    if not prior_view or not own_view or prior_view[:2] != own_view[:2]:
        return False
    if prior_view[0] in {'exact-local', 'git-status'}:
        return prior_view == own_view and earlier == current
    if prior_view[2] < own_view[2]:
        return False
    before, after = earlier.splitlines(), current.splitlines()
    if not after or len(after) > own_view[2] or len(before) > prior_view[2]:
        return False
    expected = before[:own_view[2]] if own_view[0] == 'head' else before[-own_view[2]:]
    return after == expected
