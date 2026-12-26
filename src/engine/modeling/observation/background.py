"""Shared background lifecycle evidence, without rewriting result events."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from src.engine import settings

_EXIT = re.compile(r"(?m)^\s*(?:Process exited with code|Exit code:)\s*(-?\d+)\s*$")
_CLAUDE_EXIT = re.compile(r"<exit_code>\s*-?\d+\s*</exit_code>")
_POLL_TOOLS = {"write_stdin", "TaskOutput", "BashOutput", "KillShell", "wait"}


def receipt_identity(content: str, tool_name: str) -> tuple[str, str] | None:
    match = re.search(r"(?m)^Tool is running as a background task with task id:[ \t]*([^\r\n]+)", content)
    if match and match.group(1).strip():
        return "antigravity", match.group(1).strip()
    if tool_name.rsplit(".", 1)[-1] in _POLL_TOOLS:
        return None
    for pattern, kind in (
        (r"^Command running in background with ID:\s*([\w-]+)", "claude_bash"),
        (r"^Async agent launched successfully[\s\S]*?agentId:\s*([\w-]+)", "claude_agent"),
    ):
        match = re.search(pattern, content)
        if match:
            return kind, match.group(1)
    header = re.split(r"(?m)^(?:Output:|Final output:)\s*$", content, maxsplit=1)[0]
    match = re.search(r"(?m)^Process running with session ID (\d+)\s*$", header)
    if match and not _EXIT.search(header):
        return "codex", match.group(1)
    return None


def antigravity_completion(content: str) -> tuple[str | None, str] | None:
    """Only the client's result header proves a task ended; logs do not."""
    body = re.sub(r"\A(?:(?:Created|Completed) At:[^\r\n]*\r?\n)*", "", content.strip()).strip()
    match = re.match(r"Task:\s*([^\r\n]+)\r?\nStatus:\s*DONE(?:\r?\n|$)", body)
    if match:
        return match.group(1).strip(), "unknown"
    match = re.fullmatch(r'Task "([^"]+)" cancelled\.', body)
    if match:
        return match.group(1), "error"
    match = re.fullmatch(
        r'Encountered error in step execution: cannot kill task "([^"]+)": task is not running \(status: DONE\)', body)
    if match:
        return match.group(1), "unknown"
    if body in {"No background tasks are currently running.", "No background tasks are currently running"}:
        return None, "unknown"
    return None


def arguments_dict(value: Any) -> Mapping[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, Mapping) else {}


def command_background(arguments: Any) -> bool:
    args = arguments_dict(arguments)
    if args.get("run_in_background") is True:
        return True
    command = args.get("command", args.get("cmd", ""))
    if isinstance(command, list):
        command = " ".join(str(item) for item in command)
    if not isinstance(command, str):
        return False
    return bool(re.search(
        r"(?<![&|>])&(?![&])\s*(?:$|[);])|(?:^|[\s;&|])(?:nohup|setsid|disown)(?:\s|$)|\bStart-Process\b",
        command, re.IGNORECASE | re.MULTILINE,
    ))


def _pair_notification(ref: Mapping[str, Any], launches: Mapping[tuple[str, str], list[str]]):
    """Both keys must agree; missing/redacted call IDs may use one prior receipt."""
    tool_id = ref.get("notification_tool_use_id")
    if tool_id and str(tool_id).strip("[]<> ").casefold() == "redacted":
        tool_id = None
    task_id = ref.get("notification_task_id")
    receipts = [(call_id, kind, identifier) for (kind, identifier), call_ids in launches.items()
                if kind.startswith("claude_") for call_id in call_ids]
    by_task = [receipt for receipt in receipts if receipt[2] == task_id] if task_id else []
    by_tool = [receipt for receipt in receipts if receipt[0] == tool_id] if tool_id else []
    if len(by_task) > 1:
        return None, None, "ambiguous_task_id"
    if len(by_tool) > 1:
        return None, None, "ambiguous_tool_use_id"
    if by_tool and by_task and by_tool[0][0] != by_task[0][0]:
        return None, None, "conflicting_pairing_keys"
    if tool_id:
        if not by_tool:
            return None, None, "unmatched_tool_use_id"
        if task_id and not by_task:
            return None, None, "unmatched_task_id"
        return by_tool[0], "tool-use-id", None
    if task_id:
        if by_task:
            return by_task[0], "task-id", None
        return None, None, "unmatched_task_id"
    return None, None, "missing_pairing_keys"


def append_background_ends(raw_calls: Sequence[Mapping[str, Any]],
                           events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Associate only already-arrived launches and append proof at poll arrival."""
    calls = {tuple((call["message_index"], call.get("call_index", 0))): call for call in raw_calls}
    visible = {}
    launches: dict[tuple[str, str], list[str]] = {}
    closed = set()
    output = []
    for source in sorted(events, key=lambda event: tuple(event["order_key"])):
        event = dict(source)
        output.append(event)
        original_id = event.get("original_call_id")
        if event["kind"] == "tool_call":
            call = calls.get(tuple(event.get("call_location", ())))
            if call is not None and original_id:
                visible[original_id] = call
            continue
        if event["kind"] == "background_end":
            ref = dict(event.get("source_ref") or {})
            receipt, method, reason = _pair_notification(ref, launches)
            event["original_call_id"] = receipt[0] if receipt is not None else None
            ref["pairing_status"] = "matched" if receipt is not None else "unmatched"
            if method is not None:
                ref["pairing_method"] = method
            if reason is not None:
                ref["pairing_reason"] = reason
            if receipt is not None:
                ref.update(background_kind=receipt[1], background_id=receipt[2])
                closed.add(receipt[0])
            event["source_ref"] = ref
            continue
        if event["kind"] != "tool_result":
            continue
        content = str(event.get("content") or "")
        completion = antigravity_completion(content)
        if completion is not None:
            identifier, status = completion
            targets = [key for key in launches if key[0] == "antigravity"
                       and (identifier is None or key[1] == identifier)]
            for target in targets:
                for launched in dict.fromkeys(launches[target]):
                    if launched in closed:
                        continue
                    closed.add(launched)
                    output.append({"kind":"background_end", "order_key":(*event["order_key"], 1),
                                   "original_call_id":launched, "status":status,
                                   "number_after_existing":True,
                                   "source_ref":{**event["source_ref"], "background_kind":target[0],
                                                 "background_id":target[1], "pairing_method":"result-body",
                                                 "pairing_status":"matched"}})
        if original_id not in visible:
            continue
        call = visible[original_id]
        name = str(call.get("tool_name") or "").rsplit(".", 1)[-1]
        content = str(event.get("content") or "")
        identity = receipt_identity(content, name)
        if identity:
            launches.setdefault(identity, []).append(original_id)
            continue
        args = arguments_dict(call.get("arguments"))
        target = None
        status = None
        if name == "write_stdin" and args.get("session_id") is not None:
            match = _EXIT.search(content)
            if match:
                target = ("codex", str(args["session_id"]))
                status = "success" if int(match.group(1)) == 0 else "error"
        elif name in {"TaskOutput", "BashOutput", "KillShell"}:
            task_id = args.get("task_id", args.get("shell_id"))
            match = re.search(r"<status>\s*(completed|failed|killed)\s*</status>", content)
            if task_id is not None and match:
                target = ("claude_bash", str(task_id))
                if target not in launches:
                    target = ("claude_agent", str(task_id))
                status = "success" if match.group(1) == "completed" else "error"
            elif name == "KillShell" and task_id is not None and re.search(
                r"(?i)\b(?:successfully killed|successfully stopped)\b", content
            ):
                target, status = ("claude_bash", str(task_id)), "error"
        if target is None:
            continue
        for launched in dict.fromkeys(launches.get(target, ())):
            if launched in closed:
                continue
            closed.add(launched)
            output.append({"kind": "background_end", "order_key": (*event["order_key"], 1),
                           "original_call_id": launched, "status": status,
                           "source_ref": {**event["source_ref"], "background_kind": target[0],
                                          "background_id": target[1], "pairing_method": "session_id" if target[0] == "codex" else "task-id",
                                          "pairing_status": "matched"}})
    return output


def poll_target(tool_name: str, arguments: Any, family: str) -> tuple[str, str] | None:
    args = arguments_dict(arguments)
    name = tool_name.rsplit(".", 1)[-1]
    if family == "claude" and name in {"BashOutput", "TaskOutput"}:
        identifier = next((args[key] for key in ("bash_id", "task_id", "shell_id") if args.get(key)), None)
        return ("claude", str(identifier)) if identifier is not None else None
    if (family in {"codex", "specstory"} and name == "write_stdin"
            and args.get("chars") in (None, "") and args.get("session_id") is not None):
        return "codex", str(args["session_id"])
    return None


def poll_shows_end(target_kind: str, content: str) -> bool:
    if target_kind == "claude":
        if re.search(r"<status>\s*(completed|failed|killed)\s*</status>", content):
            return True
        # RQ1_A3_POLL_ENDED: some recordings carry only the exit code.
        return (settings.enabled("RQ1_A3_POLL_ENDED")
                and bool(_CLAUDE_EXIT.search(content) or _EXIT.search(content)))
    return target_kind == "codex" and bool(_EXIT.search(content))


def background_log_path(content: str | None) -> str | None:
    """The native launch receipt binds its producer to this output file."""
    from urllib.parse import unquote, urlsplit

    body = re.sub(r"\A(?:(?:Created|Completed) At:[^\r\n]*\r?\n)*", "", content or "")
    if not re.match(r"Tool is running as a background task with task id:[^\r\n]+", body):
        if settings.enabled("RQ1_A1_LOG_PATH"):
            return _background_output_path(body)
        return None
    match = re.search(r"(?m)^Task logs are available at: (file:///[^\r\n]+)\s*$", body)
    if match is None:
        return None
    path = unquote(urlsplit(match[1].strip()).path)
    return path[1:] if re.match(r"^/[A-Za-z]:/", path) else path


def _background_output_path(body: str) -> str | None:
    """The output file named by other background-launch receipt shapes.

    A receipt like ``Command running in background with ID: b7lt6hapc.
    Output is being written to: <path>`` binds its still-running producer
    to that file the same way the task-id receipt does: reads of it are
    polls, not confirmations.
    """
    from urllib.parse import unquote, urlsplit

    if not re.search(r"running in background|background task", body, re.IGNORECASE):
        return None
    match = re.search(
        r"(?im)^.*\boutput\b[^\r\n]{0,60}?written to:\s*(?P<path>[^\r\n]+?)\s*$",
        body)
    if match is None:
        return None
    path = match.group("path").strip().strip("\"'")
    # The path can be followed by sentence boilerplate on the same line
    # (``...output. You will be notified when it completes.``); keep only
    # up to the first sentence boundary.
    boundary = re.search(r"\.\s+(?=[A-Z])", path)
    if boundary is not None:
        path = path[:boundary.start()]
    path = path.strip().strip("\"'").rstrip(".")
    if not path:
        return None
    if "://" in path:
        path = unquote(urlsplit(path).path)
        return path[1:] if re.match(r"^/[A-Za-z]:/", path) else path
    return path
