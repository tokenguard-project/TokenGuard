"""Stable completed check output, preserving outcome counts and diagnostic data."""

import re


_HEADER = re.compile(
    r"\A(?:[ \t]*(?:Created At:|Completed At:)[^\n]*\n){1,2}"
    r"\s*(?:(?:The command|Command) exited with code -?\d+\.\s*)?"
    r"[ \t]*(?:Command output:|Output:)[ \t]*\n"
)
_CHUNK = re.compile(
    r"\A(?:[ \t]*(?:Chunk ID:|Wall time:|Original token count:|Process exited with code )[^\n]*\n)+"
    r"[ \t]*(?:Final output:|Output:)[ \t]*\n"
)


def stable_check_result(text: str) -> str:
    """Ignore transport and explicit test-run elapsed time, never arbitrary numbers."""
    text = text.replace("\r\n", "\n")
    match = _HEADER.match(text) or _CHUNK.match(text)
    if match:
        text = text[match.end():]
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    text = re.sub(
        r"(?m)(\b\d+ (?:passed|failed|skipped|deselected|warnings?|errors?|xfailed|xpassed)"
        r"(?:, \d+ (?:passed|failed|skipped|deselected|warnings?|errors?|xfailed|xpassed))*)"
        r" in \d+(?:\.\d+)?(?:s| seconds)(?=\s*(?:=|$))",
        r"\1 in <elapsed>", text,
    )
    rows = re.findall(r"(?m)^test result: (?:ok|FAILED)\. .*$", text)
    if rows:
        summaries = [re.sub(r"finished in [0-9.]+s", "finished in <elapsed>", s) for s in rows]
        tests = sorted(re.findall(r"(?m)^test [^\n]+ \.\.\. (?:ok|FAILED|ignored)[^\n]*$", text))
        # A tail-filtered receipt is a summary, not a proof of the whole test set.
        return "\n".join(summaries + tests)
    return text.strip()
