"""What the text of a tool result means.

Refusals, validation errors, truncation and partial-view notices, environment
failures and exit status.  These are pure text patterns, not graph facts.
"""

import json
import re


TOOL_CALL_CANCELLED = re.compile(
    r"\A\s*(<tool_use_error>)?\s*"
    r"(?:Sibling tool call errored|Cancelled: parallel tool call [\s\S]*? errored"
    r"|Tool \[[A-Za-z_][\w-]*\] was not executed because a tool has already been used "
    r"in this message\.(?: Only one tool may be used per message\. You must assess "
    r"the first tool's result before proceeding to use the next tool\.)?"
    r"|Skipping tool \[[A-Za-z_][\w-]*(?: for '[^\n]*')?\] due to user rejecting a previous tool\.)"
    r"\s*(?(1)</tool_use_error>)\s*\Z",
    re.IGNORECASE,
)

TOOL_CALL_USER_REJECTED = re.compile(
    r"\A\s*The user doesn't want to proceed with this tool use", re.IGNORECASE,
)
TOOL_CALL_USER_INTERRUPTED = re.compile(
    r"\[Request interrupted by user for tool use\]", re.IGNORECASE,
)

# Cline's own wrapper opens a denied call's result with this sentence.
TOOL_CALL_USER_DENIED = re.compile(r"\A\s*The user denied this operation", re.IGNORECASE)
_TOOL_CALL_INTERRUPTED_RESULT = re.compile(
    r"\A\s*(?:Error:\s*)?\[Request interrupted by user for tool use\]", re.IGNORECASE,
)


def tool_result_refusal(content: str) -> str | None:
    """``"rejected"`` or ``"interrupted"`` when the user refused this call."""
    if TOOL_CALL_USER_REJECTED.search(content) or TOOL_CALL_USER_DENIED.search(content):
        return "rejected"
    if _TOOL_CALL_INTERRUPTED_RESULT.search(content):
        return "interrupted"
    return None


def tool_result_refusal_comment(content: str) -> str | None:
    """The user's own words attached to a refusal, never the tool envelope (G05)."""
    match = re.search(r"the user said:\s*(.*)", content or "", re.IGNORECASE | re.DOTALL)
    if match and match.group(1).strip():
        return match.group(1).strip()
    return None


_PLAN_APPROVED = re.compile(
    r"\A\s*User has approved your plan\b|"
    r"\A\s*The user has approved (?:your|the) plan\b",
    re.IGNORECASE,
)
_PLAN_REJECTED = re.compile(
    r"\A\s*(?:The user doesn't want to proceed with this tool use|"
    r"The user rejected (?:your|the) plan|Plan rejected)",
    re.IGNORECASE,
)


def tool_result_plan_decision(content: str) -> tuple[str, str | None] | None:
    """Plan approval/denial and an optional user comment (G18)."""
    text = content or ""
    if _PLAN_APPROVED.search(text):
        return "approve", tool_result_refusal_comment(text)
    if _PLAN_REJECTED.search(text):
        return "deny", tool_result_refusal_comment(text)
    return None


def tool_result_answer_kind(content: str, tool_name: str | None = None) -> str | None:
    """The recorded answer carrier (G02): selection, freeform, or JSON."""
    if not _ask_result_tool(tool_name):
        return None
    text = content or ""
    if re.search(r"\b(?:user selected|user has answered|your questions have been answered"
                 r"|the user answered|user answered)\b", text, re.IGNORECASE):
        return "selection"
    if re.search(r"the user said:", text, re.IGNORECASE):
        return "freeform"
    stripped = text.lstrip()
    if stripped.startswith(("{", "[")):
        return "json"
    if re.search(r"\b(?:Created At|Completed At):", text):
        return "text"
    return "text"


def tool_result_async_accepted(content: str, tool_name: str | None = None) -> bool:
    """An async ask's accepted-only receipt, not a completed user answer (G04)."""
    if (tool_name or "").casefold() != "request_user_input_async":
        return False
    text = (content or "").strip()
    if not text.startswith("{"):
        return False
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return False
    if not isinstance(value, dict) or value.get("accepted") is not True:
        return False
    return not any(key in value for key in (
        "answers", "selected", "custom", "text", "response", "user_input"))


_ASK_RESULT_TOOLS = frozenset({
    "askuserquestion", "ask_user_question", "ask_user", "ask_question", "question",
    "ask_me", "request_user_input", "request_user_input_async", "vscode_askquestions",
})
_ANSWER_NEGATIVE = re.compile(
    r"\b(?:cancelled|canceled|dismissed|timed out|timeout|did not answer|didn't answer"
    r"|no answer|not answer|without answering)\b"
    r"|\b(?:aborted|skipped) by user\b|\buser (?:aborted|skipped)\b"
    r"|\buser\b[^\n]{0,80}\bnot\b[^\n]{0,80}\banswers?\b",
    re.IGNORECASE,
)


def _ask_result_tool(tool_name: str | None) -> bool:
    return (tool_name or "").casefold() in _ASK_RESULT_TOOLS


def _json_objects(text: str):
    decoder = json.JSONDecoder()
    position = 0
    objects = []
    while position < len(text):
        while position < len(text) and text[position].isspace():
            position += 1
        if position >= len(text) or text[position] not in "[{":
            break
        try:
            value, end = decoder.raw_decode(text, position)
        except (TypeError, ValueError):
            break
        objects.append(value)
        position = end
    return objects, text[position:].strip()


def _strings_of(value):
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        out = []
        for item in value:
            out.extend(_strings_of(item))
        return out
    return []


def _json_answer_strings(value):
    """Answer fields of the fixed ask-user JSON envelopes, never question text."""
    out = []
    if isinstance(value, list):
        for item in value:
            out.extend(_json_answer_strings(item))
        return out
    if not isinstance(value, dict):
        return out
    if value.get("isError") is True or value.get("is_error") is True:
        return out
    keys = {str(key).casefold() for key in value}
    if keys <= {"text", "type"} and isinstance(value.get("text"), str):
        out.extend(_strings_of(value.get("text")))
    for key, item in value.items():
        low = str(key).casefold()
        if low in {"selected", "selectedoptionids", "custom", "answers", "answer", "user_input", "response", "value", "freetext"}:
            if isinstance(item, dict):
                out.extend(_json_answer_strings(item))
            elif isinstance(item, list):
                for element in item:
                    if isinstance(element, (dict, list)):
                        out.extend(_json_answer_strings(element))
                    else:
                        out.extend(_strings_of(element))
            else:
                out.extend(_strings_of(item))
        elif low == "content" and isinstance(item, list):
            for part in item:
                if isinstance(part, dict) and part.get("type") in (None, "text"):
                    out.extend(_strings_of(part.get("text")))
        elif isinstance(item, (dict, list)):
            out.extend(_json_answer_strings(item))
    return out


def _dedupe(items):
    out = []
    for item in items:
        item = item.strip()
        if item and item not in out:
            out.append(item)
    return out


def _json_user_text(text: str) -> str | None:
    if not text.lstrip().startswith(("{", "[")):
        return None
    objects, trailing = _json_objects(text)
    if not objects:
        return None
    answers = _dedupe(answer for value in objects for answer in _json_answer_strings(value))
    if answers:
        return "\n".join(answers)
    if re.search(r"User[^\n:]*:\s*\*\*accepted\*\*", trailing, re.IGNORECASE) and not _ANSWER_NEGATIVE.search(trailing):
        return "accepted"
    return None


def _after_colon_answer(text: str, pattern: str) -> str | None:
    match = re.match(pattern + r"\s*(.*)", text, re.IGNORECASE | re.DOTALL)
    if match and not _ANSWER_NEGATIVE.search(match.group(1)):
        return match.group(1).strip() or None
    return None


def _antigravity_answer(text: str) -> str | None:
    lines = []
    for line in text.strip().splitlines():
        if re.match(r"\s*(?:Created At|Completed At):", line, re.IGNORECASE):
            continue
        if line.strip():
            lines.append(line.rstrip())
    body = "\n".join(lines).strip()
    if body and not _ANSWER_NEGATIVE.search(body):
        return body
    return None


def _bullet_arrow_answers(text: str) -> str | None:
    answers = []
    for line in text.splitlines():
        if "→" not in line or not line.lstrip().startswith(("·", "-", "*", "•")):
            continue
        answer = line.rsplit("→", 1)[1].strip()
        if answer:
            answers.append(answer)
    answers = _dedupe(answers)
    return "\n".join(answers) if answers else None


def tool_result_user_answer(content: str, tool_name: str | None = None) -> str | None:
    """Extract a valid affirmative answer, excluding refusal/cancel/timeout markers."""
    if not _ask_result_tool(tool_name):
        return None
    if TOOL_CALL_USER_REJECTED.search(content) or _ANSWER_NEGATIVE.search(content):
        return None
    return tool_result_user_text(content, tool_name)


def tool_result_user_text(content: str, tool_name: str | None = None) -> str | None:
    """Extract user words from a refusal or an answered ask-user result."""
    if TOOL_CALL_USER_REJECTED.search(content):
        match = re.search(r"the user said:\s*(.*)", content, re.IGNORECASE | re.DOTALL)
        return (match.group(1).strip() or None) if match else None
    if _ANSWER_NEGATIVE.search(content):
        return None
    match = re.match(r"\s*User has answered your questions:\s*(.*)", content, re.IGNORECASE | re.DOTALL)
    if match and re.search(r'"[^"\n]+"\s*=\s*"[^"\n]*[^"\s][^"\n]*"', match.group(1)):
        return match.group(1).strip()
    # The shapes below belong to ask-user results only.  A plain tool result
    # that happens to be JSON (a shell/read result, an MCP envelope) is not
    # the user speaking; without this gate every such result became an
    # intent turn (4,413 false hits across the 116 ask traces).
    if not _ask_result_tool(tool_name):
        return None
    for pattern in (
        r"\s*Your questions have been answered:",
        r"\s*The user answered:",
        r"\s*User answered:",
        r"\s*User selected:",
    ):
        answer = _after_colon_answer(content, pattern)
        if answer:
            return answer
    selected = []
    for line in content.splitlines():
        match = re.match(r"\s*[^\n:]{1,100}:\s*user selected:\s*(.+?)\s*$", line, re.IGNORECASE)
        if match:
            selected.append(match.group(1))
    if selected:
        return "\n".join(_dedupe(selected))
    answer = _json_user_text(content.strip())
    if answer:
        return answer
    if content.lstrip().casefold().startswith("analyzing your answers"):
        answer = _json_user_text(content[content.find("{"):]) if "{" in content else None
        if answer:
            return answer
    if _ask_result_tool(tool_name):
        if re.match(r"\s*(?:Created At|Completed At):", content, re.IGNORECASE):
            answer = _antigravity_answer(content)
            if answer:
                return answer
        answer = _bullet_arrow_answers(content)
        if answer:
            return answer
    return None


TOOL_WRITE_VALIDATION_REJECTED = re.compile(
    r"\A\s*(?:<tool_use_error>)?\s*"
    r"(?:String to replace not found|Found \d+ matches of the string to replace"
    r"|No changes to make|File has not been read yet|InputValidationError"
    r"|The [^\r\n]+ tool was called with invalid arguments: SchemaError"
    r"|Could not find oldString|Found multiple matches|No changes to apply"
    r"|The string to replace was not found in the file\.)"
    # fix1126-d (attr-pri2 P2-2): an apply_patch rejection is a rejected write.
    r"|apply_patch verification failed|failed to find expected lines"
    r"|failed to find context|invalid patch hunk",
    re.IGNORECASE,
)


TOOL_WRITE_READ_REQUIRED = re.compile(
    r"\A\s*(?:<tool_use_error>)?\s*File has not been read yet",
    re.IGNORECASE,
)


def tool_write_no_effect(content: str) -> bool:
    """Antigravity's own failed-edit receipt explicitly says no edit applied.

    This is an executed failure with no file mutation, not input rejection.
    Partial failures or text quoting the receipt do not establish no effect.
    """
    text = re.sub(r'\A(?:(?:Created At:|Completed At:)[^\r\n]*\r?\n)+', '', content or '')
    if re.match(
        r'\AEncountered error in step execution: Could not successfully apply any edits\.',
        text,
    ):
        return True
    from src.engine import settings
    if not settings.enabled("RQ1_A1_NOEFFECT_WRITE"):
        return False
    # A target-not-found edit replaced nothing; a patch whose verification
    # failed was rejected atomically before any of its files were written.
    return bool(re.match(
        r'\A(?:Encountered error in step execution: target content not found in the file\b'
        r'|apply_patch verification failed:)',
        text,
    ))


# Parameter-validation rejections: a result that opens with an error sentence
# saying this call's arguments are missing or invalid, or is only a JSON error
# object whose single field names the missing parameter — the tool refused the
# input and did not run.  Anchored at the result's start like the patterns
# above: the same words inside a normal output are not a rejection.
_TOOL_INPUT_ARGUMENT_ERROR = re.compile(
    r"\A\s*(?:<tool_use_error>)?\s*"
    r"(?:SchemaError|InputValidationError"
    r"|invalid arguments?"
    r"|missing (?:required )?(?:key|field|parameter|argument)"
    r"|required (?:key|field|parameter|argument)"
    r"|\{\s*\"error\"\s*:\s*\"missing [^\"]*\"\s*\}\s*\Z)",
    re.IGNORECASE,
)


def tool_input_rejected(content: str) -> bool:
    """True when the result shows the tool refused this call's input, not run.

    The write tools' own validation wording (``TOOL_WRITE_VALIDATION_REJECTED``),
    or a result that opens with a parameter-validation error: a schema error, an
    invalid-arguments or missing-required-parameter sentence, or a JSON error
    object whose only field names the missing parameter.
    """
    if TOOL_WRITE_VALIDATION_REJECTED.search(content):
        return True
    return bool(_TOOL_INPUT_ARGUMENT_ERROR.match(content))


# A session's execution restriction refuses a command by what the command
# names, not by the call's arguments: it stays in force whatever a retry
# changes, so a changed retry is the same refusal again.
_SESSION_RESTRICTION_REFUSAL = re.compile(
    r"is isolated in the worktree|refusing to run it",
    re.IGNORECASE,
)


def session_restriction_refusal(content: str) -> bool:
    """True when the result is the session's execution restriction refusing the call."""
    return bool(_SESSION_RESTRICTION_REFUSAL.search(content))


_A3_PERMISSION_DENIED = re.compile(
    r"\A\s*(?:<tool_use_error>)?\s*Permission (?:to use|denied)", re.IGNORECASE)
EVIDENCE_A3_USER_REJECTED = re.compile(
    r"\A\s*The user doesn't want to "
    r"(?:proceed with this tool use|take this action right now)",
    re.IGNORECASE,
)

# Transport truncation notices seen in recorded outputs (Claude, Codex, SpecStory);
# content carrying one is not a complete observation even if marked complete.
_TRUNCATION = re.compile(r"\d+ tokens truncated|Warning: truncated output|\[\d+ (?:lines|characters) truncated\]"
                         r"|… \(output truncated\)|<persisted-output>|Output too large")
# Claude Code's Read notice for a capped view; only the lines shown are proven (§4.2).
_PARTIAL_VIEW = re.compile(r"\[Truncated: PARTIAL view — showing lines (\d+)-(\d+) of ")
# Claude Code answers a re-read of an unchanged file with this placeholder instead
# of the content; it proves nothing about the file's text (§4.2).
_UNCHANGED_STUB = re.compile(
    r"^\s*(?:Wasted call\s*[—–-]\s*)?(?:the )?file (?:is )?unchanged since "
    r"(?:your )?last [Rr]ead\b"
    r"|^\s*file has not been modified since (?:it was )?last read\b",
    re.IGNORECASE,
)

# Environment failures (expansion 2.0 C, common exclusion). Phrases, not bare
# words: identifiers such as ``period_timeout`` in test output must not match.
_ENVIRONMENT_FAILURE = re.compile(
    r"timed out|ETIMEDOUT|ESOCKETTIMEDOUT|deadline exceeded|ECONNRESET|ECONNREFUSED"
    r"|bwrap|bubblewrap|creating namespace|namespace setup failed"
    r"|connection (?:reset|refused|aborted)|socket hang up|Could not resolve host|getaddrinfo"
    r"|ENOTFOUND|EAI_AGAIN|Temporary failure in name resolution|network is unreachable"
    r"|\bENOENT\b[^\r\n]*\bposix_spawn\b"
    r"|Unable to download data from https?://\S+ - no such name\b"
    r"|i/o timeout|the remote end hung up unexpectedly|send disconnect: Broken pipe"
    r"|unexpected disconnect while reading sideband packet"
    r"|The requested URL returned error: 5\d\d\b|error: 1Password:"
    r"|sign_and_send_pubkey: signing failed"
    r"|Unable to connect\. Is the computer able to access the url"
    r"|Streamable HTTP error: Error POSTing to endpoint"
    r"|rate.?limit|Too Many Requests|Service Unavailable|Bad Gateway|Gateway Timeout"
    r"|model is not supported"
    r"|(?:status(?: code)?|HTTP(?:/[\d.]+)?|error)[ :]+(?:429|502|503|504)\b",
    re.IGNORECASE,
)
# A3: Claude Code's auto-mode classifier reports a transient service outage in
# this wording; it is an environment failure, not an Agent-controlled failure.
_ENVIRONMENT_UNAVAILABLE = re.compile(r"temporarily unavailable", re.IGNORECASE)


# A tool result's own envelope states the operation failed, even when the
# transport status field is missing. These are tool-reported failure headers,
# not free text: matching the same markers the not-found ledger knows keeps a
# bare ``Failed to find expected lines`` result from reading as unknown.
TOOL_RESULT_FAILURE = re.compile(
    r"Failed to find expected lines in .+?:"
    r"|String to replace not found in file"
    r"|String not found in file\. Failed to apply edit"
    r"|The string to replace was not found in the file"
    r"|Could not find exact match for edit"
    r"|failed in sandbox[^\n]*exit code:\s*-?[1-9]\d*",
    re.IGNORECASE,
)

_READ_PRECONDITION_FAILURE = re.compile(
    r"File has not been read yet|File has been modified since read", re.IGNORECASE,
)
_STALE_READ_FAILURE = re.compile(r"File has been modified since read", re.IGNORECASE)
_SAME_PREMISE_PARAMETER_ERROR = re.compile(
    r"parameters? (?:is|are) empty|unknown tool|invalid[_ ]?json|invalid parameters?"
    r"|missing (?:required )?parameter|required parameter|tool \S+ not found",
    re.IGNORECASE,
)
_SAME_PREMISE_WEB_STATUS = re.compile(
    r"\b(?:HTTP(?:/[\d.]+)?\s*)?(?:status(?:\s*code)?\s*[:=]?\s*)?"
    r"(?:4\d\d|5\d\d)\b|not found|forbidden|too many requests|unauthorized",
    re.IGNORECASE,
)
STRUCTURAL_FACTS_A3_USER_REJECTED = re.compile(
    r"\A\s*The user doesn't want to "
    r"(?:proceed with this tool use|take this action right now)",
    re.IGNORECASE,
)
_EXIT_STATUS = re.compile(r"\b(?:exit(?:ed)?(?:\s+with)?(?:\s+(?:code|status))?)\s*[:=]?\s*-?\d+\b", re.I)
_A3_CLIENT_PLACEHOLDER = re.compile(r"\(\s*no content\s*\)", re.IGNORECASE)
