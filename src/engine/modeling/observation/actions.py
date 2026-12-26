"""Shared action semantics for recorded tool calls."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from src.engine import settings
from src.engine.balance.shell_forms import ShellRead, classify_command, parse_shell_read
from src.engine.modeling.observation.formats import (
    _FormatCall,
    _adapt_antigravity,
    _adapt_claude,
    _adapt_cline,
    _adapt_codex,
    _adapt_copilot_cli,
    _adapt_opencode,
    _adapt_pi,
    _adapt_specstory,
    _argv_command,
    _first_string,
    _patch_targets,
    _patch_text,
    _source_family,
    _targets,
    codex_exec_single_call,
)
from src.engine.modeling.observation.records import PendingCall
from src.engine.modeling.observation.registered_actions import REGISTERED_ACTIONS
from src.engine.semantics.shell_effects import command_write_facts, git_operation_facts
from src.engine.semantics.shell_words import _shell_apply_patch
from src.engine.modeling.observation.request_format import (
    _cline_xml_parameters,
    _get,
    _mapping,
    _parameters,
    _text,
)
from src.engine.modeling.tool_action_identity import (
    ToolActionIdentity,
    extract_tool_action,
)
from src.engine.semantics.tools import (
    ACTION_EXECUTE,
    ACTION_EXTERNAL,
    ACTION_LIST,
    ACTION_READ,
    ACTION_READ_ONLY_COMMAND,
    ACTION_SEARCH,
    ACTION_UNKNOWN,
    ACTION_WRITE,
    _ANTIGRAVITY_TOOLS,
    _BFCL_READ_TOOLS,
    _CLAUDE_TOOLS,
    _COPILOT_CLI_TOOLS,
    _EXTERNAL_TOOL_NAMES,
    _LIST_TOOL_NAMES,
    _LOCAL_SEARCH_ARGUMENT_KEYS,
    _MCP_READ_VERBS,
    _OPENCODE_TOOLS,
    _PATCH_MARKERS,
    _PATCH_PATH,
    _PI_TOOLS,
    _READ_PATH_KEYS,
    _READ_TOOL_NAMES,
    _SEARCH_ARGUMENT_KEYS,
    _SEARCH_TOOL_NAMES,
    _SHELL_TOOL_NAMES,
    _SPECSTORY_TOOLS,
    _TAU2_READ_TOOLS,
    _WRITE_TOOL_NAMES,
)


@dataclass(frozen=True)
class AdaptedCall:
    """A recorded call plus the minimum semantics used by replay and detection."""

    call: PendingCall | Mapping[str, Any]
    operation: str
    parameters: Any
    parameter_status: str
    tool_action: ToolActionIdentity
    identity_key: tuple[str | None, ...]
    cwd: str | None
    path_platform: str | None
    read_targets: tuple[str, ...]
    write_targets: tuple[str, ...] | None
    source: str
    channel: str
    shell_read: ShellRead | None = None
    """A shell command in one of the fixed file-read forms (A5)."""
    request_complete: bool = True
    """False when the export lacks a result-shaping parameter (A1)."""
    family: str = ""
    nested_calls: tuple[tuple[str, dict[str, str]], ...] = ()
    provider: str = ""
    """Normalized provider/harness identifier for the call (G09)."""
    extra_facts: tuple[tuple[str, str], ...] = ()
    """Additional registered fact keys; never consumed by the frozen rules."""
    registered_action: str = ""
    """Canonical registered action token for the exact endpoint (G09)."""


def is_mcp_tool(tool_name: str | None) -> bool:
    """Whether *tool_name* uses an MCP naming form."""
    if not isinstance(tool_name, str):
        return False
    name = tool_name.strip()
    return name.casefold().startswith("mcp") and ("__" in name or "_" in name)


def is_read_only_mcp_tool(tool_name: str | None) -> bool:
    """Whether an MCP tool name starts or ends with a read-only verb (A5)."""
    if not is_mcp_tool(tool_name):
        return False
    tail = re.split(r"__|[.\-/\s]+", str(tool_name).strip().casefold())[-1]
    tail = re.sub(r"[^a-z0-9_]+", "_", tail).strip("_")
    tokens = [token for token in tail.split("_") if token]
    return bool(tokens) and (tokens[0] in _MCP_READ_VERBS or tokens[-1] in _MCP_READ_VERBS)


def _command_parameter(parameters: Any) -> str | None:
    if isinstance(parameters, str):
        text = parameters.strip()
        # Raw Cline XML and JSON envelopes are request formats, not commands.
        if not text or text.startswith(("<", "{", "[")):
            return None
        return text
    value = _mapping(parameters) or {}
    for key in ("command", "cmd", "script"):
        raw = value.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw
        if isinstance(raw, list):
            argv = _argv_command(raw)
            if argv is not None and argv.strip():
                return argv
    return None


def _has_argument(parameters: Any, *keys: str) -> bool:
    value = _mapping(parameters) or {}
    return any(value.get(key) not in (None, "", [], {}) for key in keys)


def action_role(tool_name: str | None, parameters: Any) -> str:
    """Classify one non-MCP tool call by what it does (RQ1_A3_ACTION_MAP).

    The name table decides the role; the argument shape only distinguishes an
    ambiguous name (``search`` vs external search, ``run`` vs a shell command).
    Anything not in the table is ``unknown`` and keeps the current treatment.
    """
    name = (tool_name or "").strip().casefold()
    name = name.rsplit(".", 1)[-1] if name else ""
    if not name or is_mcp_tool(name):
        return ACTION_UNKNOWN

    if name in _READ_TOOL_NAMES:
        return ACTION_READ
    if name in _SEARCH_TOOL_NAMES:
        return ACTION_SEARCH
    if name in _LIST_TOOL_NAMES:
        return ACTION_LIST
    if name in _WRITE_TOOL_NAMES:
        return ACTION_WRITE
    if name in _EXTERNAL_TOOL_NAMES:
        return ACTION_EXTERNAL
    if name == "exec":
        # Codex renders a whole code-mode program as this tool; its text is
        # not a shell command, and an unrecognised wrapper stays unknown.
        return ACTION_UNKNOWN
    if name == "search":
        if _has_argument(parameters, *_SEARCH_ARGUMENT_KEYS):
            return ACTION_EXTERNAL
        return (ACTION_SEARCH
                if _has_argument(parameters, *_LOCAL_SEARCH_ARGUMENT_KEYS)
                else ACTION_UNKNOWN)
    if name == "run":
        if _has_argument(parameters, *_SEARCH_ARGUMENT_KEYS):
            return ACTION_EXTERNAL
        return _command_role(parameters)
    if name in _SHELL_TOOL_NAMES:
        return _command_role(parameters)
    return ACTION_UNKNOWN


def _command_role(parameters: Any) -> str:
    command = _command_parameter(parameters)
    if command is None:
        return ACTION_UNKNOWN
    return (ACTION_READ_ONLY_COMMAND
            if classify_command(command) in {"read_only", "check"}
            else ACTION_EXECUTE)


def _action_map_targets(parameters: Any) -> tuple[str, ...]:
    return _targets(_mapping(parameters), *_READ_PATH_KEYS)


def _apply_action_map(
    *,
    raw_name: str,
    parameters: Any,
    params_map: Mapping[str, Any] | None,
    trace_cwd: str | None,
) -> dict[str, Any]:
    """Return the canonical operation fields for one mapped call."""
    role = action_role(raw_name, parameters)
    targets = _action_map_targets(parameters)
    if role == ACTION_READ:
        return {"operation": "file_read", "action_tool_name": "Read", "read_targets": targets}
    if role == ACTION_SEARCH:
        return {"operation": "search", "action_tool_name": "Grep", "read_targets": targets}
    if role == ACTION_LIST:
        return {"operation": "list_files", "action_tool_name": "LS", "read_targets": targets}
    if role in {ACTION_READ_ONLY_COMMAND, ACTION_EXECUTE}:
        command = _command_parameter(parameters)
        if command is None:
            return {}
        return {
            "operation": "shell_command",
            "action_tool_name": "Bash",
            "command": command,
            "cwd": _first_string(params_map, "workdir", "cwd") or trace_cwd,
        }
    if role == ACTION_WRITE:
        if not targets:
            # A write whose target the export lost stays an unknown effect.
            return {}
        if (raw_name or "").strip().casefold().rsplit(".", 1)[-1] in {"multiedit", "multi_edit"}:
            return {
                "operation": "file_edit",
                "action_tool_name": "MultiEdit",
                "write_targets": targets,
            }
        return {
            "operation": "file_write",
            "action_tool_name": "Write",
            "write_targets": targets,
        }
    if role == ACTION_EXTERNAL:
        if _has_argument(parameters, "url", "urls"):
            return {"operation": "remote_fetch", "action_tool_name": raw_name, "write_targets": None}
        if _has_argument(parameters, *_SEARCH_ARGUMENT_KEYS):
            return {"operation": "remote_search", "action_tool_name": raw_name, "write_targets": None}
    return {}


_NEWH_DIALECTS = frozenset({"claude-zcode", "claude-dsh", "claude-workbuddy", "claude-mimo"})
_NEWH_PREFIXES = ("newh-zcode-", "newh-dsh-", "newh-workbuddy-", "newh-mimo-")


def _is_newh_trace_context(trace_context: Any) -> bool:
    dialect = str(_get(trace_context, "dialect", "") or "").casefold()
    trace_id = str(_get(trace_context, "trace_id", "") or "")
    return dialect in _NEWH_DIALECTS or trace_id.startswith(_NEWH_PREFIXES)


def _adapt_newh(raw_name, normalized_name, parameters, params_map, trace_cwd):
    """Domestic-harness input aliases; no detection rule lives here."""
    params = _mapping(parameters) or {}
    result = _FormatCall(raw_name or "unknown", parameters, trace_cwd)
    if normalized_name in {"powershell", "pwsh", "execute_command"}:
        command = _first_string(params_map, "command", "cmd", "script")
        if command is None:
            return None
        result.operation = "shell_command"
        result.action_tool_name = "Bash"
        result.command = command
        result.cwd = _first_string(params_map, "workdir", "cwd") or trace_cwd
        result.action_parameters = {"command": command}
        result.write_targets = None
        return result
    if normalized_name == "str_replace_editor":
        mode = str(params.get("command") or "").casefold()
        targets = _targets(params_map, "path", "file_path", "filePath", "notebook_path")
        if mode == "view":
            result.operation, result.action_tool_name, result.read_targets = "file_read", "Read", targets
            return result
        if mode in {"create", "str_replace", "insert"}:
            result.operation = "file_write" if mode == "create" else "file_edit"
            result.action_tool_name = "Write" if mode == "create" else "Edit"
            result.write_targets = targets or None
            return result
        return None
    if normalized_name == "replace_in_file":
        result.operation, result.action_tool_name = "file_edit", "Edit"
        result.write_targets = _targets(params_map, "filePath", "file_path", "path") or None
        return result
    if normalized_name == "write_to_file":
        result.operation, result.action_tool_name = "file_write", "Write"
        result.write_targets = _targets(params_map, "filePath", "file_path", "path") or None
        return result
    if normalized_name in {"search_content", "session_search", "session_event_search"}:
        result.operation, result.action_tool_name = "search", "Grep"
        result.read_targets = _targets(params_map, "path", "file_path", "filePath")
        return result
    if normalized_name == "readsessioncontext":
        result.operation, result.action_tool_name = "file_read", "Read"
        result.read_targets = _targets(params_map, "path", "file_path", "filePath")
        return result
    if normalized_name in {"ask_user_question", "question", "ask_question"}:
        result.operation, result.action_tool_name = "agent_meta", "AskUserQuestion"
        return result
    if normalized_name in {"subagent", "sendmessage", "send_message"}:
        if normalized_name == "subagent":
            result.operation, result.action_tool_name = "subagent", raw_name or "subagent"
        else:
            result.operation, result.action_tool_name = "agent_message", "SendMessage"
        return result
    if normalized_name == "actor":
        operation = params.get("operation")
        action = str(operation.get("action") or "").casefold() if isinstance(operation, Mapping) else ""
        if action == "spawn":
            result.operation, result.action_tool_name = "subagent", "Task"
            return result
    return None


_MCP_EXACT_OPERATIONS = {
    "mcp__filesystem__read_file": ("file_read", "Read", ("path", "file_path")),
    "mcp__filesystem__list_directory": ("list_files", "LS", ("path",)),
    "mcp__filesystem__directory_tree": ("list_files", "LS", ("path",)),
    "mcp__filesystem__search_files": ("search", "Grep", ("path",)),
}
_MCP_READ_ONLY_QUERIES = frozenset({
    "mcp__claude_browser__read_console_messages",
    "mcp__claude_browser__read_network_requests",
    "mcp__claude_browser__read_page",
    "mcp__claude-in-chrome__read_console_messages",
    "mcp__claude-in-chrome__read_page",
    "mcp__claude-in-chrome__get_page_text",
    "mcp__linear-server__get_issue",
    "mcp__serena__list_memories",
    "mcp__serena__read_memory",
})
_LOCAL_READ_ONLY_QUERIES = frozenset({"list_plugin_accounts", "list_resources"})


def _adapt_exact_readonly(raw_name, normalized_name, params_map, trace_cwd):
    """Exact read/list/diagnostic mappings approved in the 11-30 form matrix."""
    if normalized_name in _MCP_EXACT_OPERATIONS:
        operation, tool, keys = _MCP_EXACT_OPERATIONS[normalized_name]
        result = _FormatCall(raw_name or tool, (params_map or {}), trace_cwd)
        result.operation = operation
        result.action_tool_name = tool
        result.read_targets = _targets(params_map, *keys)
        return result
    if normalized_name in _MCP_READ_ONLY_QUERIES or normalized_name in _LOCAL_READ_ONLY_QUERIES:
        result = _FormatCall(raw_name or "unknown", (params_map or {}), trace_cwd)
        result.operation = "read_only_query"
        result.action_tool_name = raw_name or "unknown"
        return result
    return None


_ASK_USER_TOOLS = frozenset({
    "askuserquestion", "ask_user_question", "ask_user", "ask_me", "ask_question",
    "question", "request_user_input", "request_user_input_async",
    "vscode_askquestions", "user_input", "askuserquestion",
})
_ASYNC_ASK_TOOL = "request_user_input_async"
_ACTOR_OPERATIONS = {
    "spawn": "subagent",
    "run": "subagent",
    "status": "agent_status_query",
    "wait": "wait_subagent",
    "send": "agent_message",
    "cancel": "agent_cancel",
}
_DEFER_TOOLS = frozenset({"deferexecutetool", "defer_execute_tool", "deferred_execute_tool"})


def _first_registered_target(params_map: Mapping[str, Any] | None,
                             keys: tuple[str, ...]) -> str | None:
    if params_map is None:
        return None
    for key in keys:
        value = params_map.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, list):
            for item in value:
                if isinstance(item, str) and item.strip():
                    return item.strip()
    return None


def _ask_user_facts(
    call: PendingCall | Mapping[str, Any],
    normalized_name: str,
    params_map: Mapping[str, Any] | None,
    parameter_status: str,
) -> tuple[dict[str, str], str]:
    """Registered ask-user identity and question ids (G01/G22)."""
    if normalized_name not in _ASK_USER_TOOLS:
        return {}, parameter_status
    call_id = str(_get(call, "call_id") or "")
    facts: dict[str, str] = {
        "registered_action": "ask_user",
        "request_id": call_id,
        "ask_tool_name": str(_get(call, "tool_name_raw") or normalized_name),
    }
    questions = (params_map or {}).get("questions")
    if isinstance(questions, list):
        ids: list[str] = []
        for index, question in enumerate(questions):
            if isinstance(question, Mapping):
                value = question.get("id") or question.get("question_id")
                ids.append(str(value) if value not in (None, "") else str(index))
            else:
                ids.append(str(index))
        facts["question_count"] = str(len(questions))
        facts["question_ids"] = json.dumps(ids, ensure_ascii=False)
        if ids:
            facts["question_id"] = ids[0]
    else:
        single = (params_map or {}).get("question")
        if isinstance(single, str) and single.strip():
            facts["question_id"] = "0"
            facts["question_count"] = "1"
        elif normalized_name in {"question", "ask_user_question", "vscode_askquestions"}:
            # MiMo's question tool requires a questions array; an empty object
            # is valid JSON but not a complete tool request (G22).
            parameter_status = "missing_required"
            facts["argument_status"] = "missing_required"
            facts["question_count"] = "0"
    if normalized_name == _ASYNC_ASK_TOOL:
        facts["ask_mode"] = "async"
    return facts, parameter_status


def _actor_facts(
    normalized_name: str,
    params_map: Mapping[str, Any] | None,
) -> tuple[str | None, dict[str, str]]:
    """Split MiMo actor's operation.action into distinct actions (G20)."""
    if normalized_name != "actor":
        return None, {}
    operation = (params_map or {}).get("operation")
    action = ""
    if isinstance(operation, Mapping):
        action = str(operation.get("action") or "").casefold()
    token = _ACTOR_OPERATIONS.get(action)
    if token is None:
        return None, {}
    facts = {
        "registered_action": token,
        "actor_action": action,
    }
    for key in ("id", "agent", "agent_id", "session_id", "target"):
        value = (operation or {}).get(key) if isinstance(operation, Mapping) else None
        if value not in (None, ""):
            facts[f"actor_{key}"] = str(value)
    return token, facts


def _defer_facts(
    normalized_name: str,
    params_map: Mapping[str, Any] | None,
) -> dict[str, str]:
    """Keep both identities of WorkBuddy's DeferExecuteTool wrapper (G21)."""
    if normalized_name not in _DEFER_TOOLS:
        return {}
    inner = (params_map or {}).get("toolName")
    facts = {
        "registered_action": "deferred_tool",
        "wrapper_tool_name": "DeferExecuteTool",
    }
    if isinstance(inner, str) and inner.strip():
        facts["inner_tool_name"] = inner.strip()
    inner_params = (params_map or {}).get("params")
    if isinstance(inner_params, Mapping):
        facts["inner_parameter_keys"] = json.dumps(
            sorted(str(key) for key in inner_params), ensure_ascii=False)
    elif inner_params is not None:
        facts["inner_parameter_status"] = "invalid"
    return facts


_MESSAGE_TOOLS = frozenset({"sendmessage", "send_message"})


def _message_facts(
    call: PendingCall | Mapping[str, Any],
    normalized_name: str,
    params_map: Mapping[str, Any] | None,
) -> dict[str, str]:
    """Stable agent-message identity (G17): recipient and body are separate keys.

    ``send_message_to_user_async`` is a different action and is not in the
    exact set.  A missing recipient leaves the key absent instead of merging
    the message with another scope's call.
    """
    if normalized_name not in _MESSAGE_TOOLS:
        return {}
    facts: dict[str, str] = {
        "message_id": str(_get(call, "call_id") or ""),
    }
    recipient = _first_string(params_map, "recipient", "Recipient", "to", "target")
    if recipient:
        facts["recipient"] = recipient
    body = _first_string(params_map, "message", "content", "text", "Message")
    if body:
        facts["content_hash"] = hashlib.sha256(
            body.encode("utf-8", errors="replace")).hexdigest()[:16]
        facts["content_chars"] = str(len(body))
    run_id = _first_string(params_map, "run_id", "agent_run", "session_id")
    if run_id:
        facts["run_id"] = run_id
    return facts


def _registered_action_facts(
    normalized_name: str,
    params_map: Mapping[str, Any] | None,
) -> tuple[str | None, dict[str, str]]:
    """Exact G09 endpoint registration; the table itself names no effect."""
    entry = REGISTERED_ACTIONS.get(normalized_name)
    if entry is None:
        return None, {}
    token, keys = entry
    facts = {
        "registered_action": token,
        "registered_keys": json.dumps(list(keys), ensure_ascii=False),
    }
    target = _first_registered_target(params_map, keys)
    if target:
        facts["registered_target"] = target
    return token, facts


def _tool_action(
    *,    tool_name: str,
    parameters: Any,
    command: str | None = None,
) -> ToolActionIdentity:
    if command is not None:
        tool_input = json.dumps({"command": command}, ensure_ascii=False)
    elif isinstance(parameters, str):
        tool_input = parameters
    else:
        try:
            tool_input = json.dumps(parameters, ensure_ascii=False)
        except (TypeError, ValueError):
            tool_input = ""
    return extract_tool_action({"tool_name": tool_name, "tool_input": tool_input})


def adapt_call(
    call: PendingCall | Mapping[str, Any], trace_context: Any, *, cwd: str | None = None
) -> AdaptedCall:
    """Map one source call without resolving paths or interpreting arbitrary code.

    ``cwd`` is the working directory the raw record gave for this request
    (A6); it overrides the trace-level value, and a call's own ``workdir``
    overrides both.
    """

    raw_name = _text(_get(call, "tool_name_raw")) or _text(_get(call, "tool_name"))
    normalized_name = (raw_name or "").casefold()
    parameters, parameter_status = _parameters(call)
    params_map = _mapping(parameters)
    source = str(_get(trace_context, "source", "") or "").casefold()
    channel = str(_get(trace_context, "channel", "") or "")
    dialect = str(_get(trace_context, "dialect", "") or "")
    family = _source_family(source, dialect)
    trace_cwd = _text(cwd) or _text(_get(trace_context, "cwd"))
    path_platform = _text(_get(trace_context, "path_platform"))

    operation = "generic_tool"
    action_tool_name = raw_name or "unknown"
    action_parameters: Any = parameters
    command: str | None = None
    cwd = trace_cwd
    read_targets: tuple[str, ...] = ()
    write_targets: tuple[str, ...] | None = None
    formatted: _FormatCall | None = None
    extra_facts: dict[str, str] = {}
    registered_action = ""
    provider = dialect or family or source

    if normalized_name in {"question", "ask_question"} and source != "apb":
        formatted = _FormatCall(raw_name or "AskUserQuestion", parameters, trace_cwd)
        formatted.operation = "agent_meta"
        formatted.action_tool_name = "AskUserQuestion"
    elif normalized_name in {"sendmessage", "send_message"}:
        formatted = _FormatCall(raw_name or "SendMessage", parameters, trace_cwd)
        formatted.operation = "agent_message"
        formatted.action_tool_name = "SendMessage"
    elif source == "apb" and parameter_status != "valid":
        pass  # A8: bad arguments may do anything; a broken name is already generic
    elif source == "apb":
        channel_key = channel.casefold()
        if normalized_name == "search" and channel_key in {
            "hotpotqa",
            "gaia",
            "gaia_dev",
        }:
            operation = "remote_search"
        elif normalized_name == "fetch_url" and channel_key in {"gaia", "gaia_dev"}:
            operation = "remote_fetch"
        elif normalized_name == "read_file" and channel_key in {"gaia", "gaia_dev"}:
            operation = "remote_read"
        elif channel_key == "bfcl" and normalized_name in _BFCL_READ_TOOLS:
            operation = "remote_read"
        elif channel_key == "tau2" and normalized_name in _TAU2_READ_TOOLS:
            # These APIs query the simulated environment, not an external web resource.
            operation = "pure_computation" if normalized_name == "calculate" else "read_only_query"
    elif normalized_name in {"shell", "local_shell_call"} and _argv_command((params_map or {}).get("command")):
        # Codex's argv shell tool.
        operation = "shell_command"
        action_tool_name = "Bash"
        command = _argv_command(params_map["command"])
        cwd = _first_string(params_map, "workdir", "cwd") or trace_cwd
        action_parameters = {"command": command}
        write_targets = None
    elif family == "claude" and normalized_name in _CLAUDE_TOOLS:
        formatted = _adapt_claude(raw_name, normalized_name, parameters, params_map, trace_cwd)
    elif family == "pi" and normalized_name in _PI_TOOLS:
        formatted = _adapt_pi(raw_name, normalized_name, parameters, params_map, trace_cwd)
    elif family == "antigravity" and normalized_name in _ANTIGRAVITY_TOOLS:
        formatted = _adapt_antigravity(raw_name, normalized_name, parameters, params_map, trace_cwd)
    elif family == "copilot_cli" and (
        normalized_name in _COPILOT_CLI_TOOLS or normalized_name == "memory"
    ):
        formatted = _adapt_copilot_cli(raw_name, normalized_name, parameters, params_map, trace_cwd)
    elif family == "opencode" and (normalized_name in _OPENCODE_TOOLS or normalized_name.startswith("context7_")):
        formatted = _adapt_opencode(raw_name, normalized_name, parameters, params_map, trace_cwd)
    elif family == "codex":
        formatted = _adapt_codex(
            raw_name, normalized_name, parameters, params_map, trace_cwd,
            _get(call, "arguments_raw") if normalized_name == "apply_patch" else None,
        )
    elif family == "cline":
        formatted = _adapt_cline(raw_name, normalized_name, parameters, params_map, trace_cwd)
    elif family == "specstory" and raw_name in _SPECSTORY_TOOLS:
        formatted = _adapt_specstory(raw_name, normalized_name, parameters, params_map, trace_cwd)

    if formatted is None and _is_newh_trace_context(trace_context):
        formatted = _adapt_newh(raw_name, normalized_name, parameters, params_map, trace_cwd)
    if formatted is None:
        formatted = _adapt_exact_readonly(raw_name, normalized_name, params_map, trace_cwd)

    if formatted is not None:
        operation = formatted.operation
        action_tool_name = formatted.action_tool_name
        action_parameters = formatted.action_parameters
        command = formatted.command
        cwd = formatted.cwd
        read_targets = formatted.read_targets
        write_targets = formatted.write_targets

    # G01/G22: exact ask-user identity and question ids.
    ask_facts, parameter_status = _ask_user_facts(
        call, normalized_name, params_map, parameter_status)
    if ask_facts:
        extra_facts.update(ask_facts)
        if operation == "generic_tool":
            operation = "agent_meta"
            action_tool_name = raw_name or "AskUserQuestion"

    # G17: exact SendMessage tools keep recipient, body hash and run scope.
    message_facts = _message_facts(call, normalized_name, params_map)
    if message_facts:
        extra_facts.update(message_facts)

    # G20: MiMo actor sub-actions are distinct operations, not one wrapper.
    actor_action, actor_facts = _actor_facts(normalized_name, params_map)
    if actor_action is not None:
        operation = actor_action
        extra_facts.update(actor_facts)
        registered_action = actor_action

    # G21: WorkBuddy DeferExecuteTool keeps outer and inner identities.
    defer_facts = _defer_facts(normalized_name, params_map)
    if defer_facts:
        extra_facts.update(defer_facts)
        registered_action = "deferred_tool"
        if operation == "generic_tool":
            operation = "deferred_tool"

    if (
        operation == "generic_tool"
        and settings.enabled("RQ1_A3_ACTION_MAP")
        # BFCL and tau2 calls are a simulated environment's API: a shared name
        # such as ls or cat does not make them the file tool of the same name.
        and not (
            source == "apb"
            and channel.strip().casefold().replace("-", "_")
            in {"bfcl", "apb_bfcl", "tau2", "apb_tau2"}
        )
    ):
        mapped = _apply_action_map(
            raw_name=raw_name or "",
            parameters=parameters,
            params_map=params_map,
            trace_cwd=trace_cwd,
        )
        if mapped:
            operation = mapped["operation"]
            action_tool_name = mapped["action_tool_name"]
            read_targets = mapped.get("read_targets", ())
            write_targets = mapped.get("write_targets")
            if "command" in mapped:
                command = mapped["command"]
                action_parameters = {"command": command}
                cwd = mapped.get("cwd") or trace_cwd
            if operation.startswith("remote_"):
                action_parameters = parameters

    if operation == "generic_tool" and not ask_facts and not defer_facts:
        token, registered_facts = _registered_action_facts(normalized_name, params_map)
        if token is not None:
            operation = token
            registered_action = token
            extra_facts.update(registered_facts)

    # G23: a Codex MCP namespace is part of the endpoint identity.  The
    # reader supplies the compound name; keep its two halves visible and do
    # not let a short name inherit another provider's contract.
    if normalized_name.startswith("mcp__") and "." in normalized_name:
        namespace, short_name = normalized_name.rsplit(".", 1)
        extra_facts.setdefault("namespace", namespace)
        extra_facts.setdefault("short_tool_name", short_name)

    # G24: Codex Code Mode's exec carries a freeform program string, not JSON.
    if (normalized_name == "exec" and isinstance(parameters, str)
            and parameters.strip() and not parameters.lstrip().startswith(("{", "["))):
        extra_facts["input_kind"] = "freeform"
        extra_facts["argument_status"] = "freeform"
        extra_facts["input_chars"] = str(len(parameters))

    # G07/G08: literal shell writes, with append/replace mode, stay facts on
    # the execution node and never rewrite the frozen call's write_targets.
    if operation == "shell_command" and command:
        extra_facts.update(git_operation_facts(command))
        writes = command_write_facts(command)
        if writes:
            extra_facts["write_targets"] = json.dumps(
                [item["path"] for item in writes], ensure_ascii=False)
            extra_facts["write_modes"] = json.dumps(
                {item["path"]: item["mode"] for item in writes}, ensure_ascii=False)
            extra_facts["write_forms"] = json.dumps(
                sorted({item["form"] for item in writes}), ensure_ascii=False)
            extra_facts["effect"] = "files"

    if operation == "shell_command":
        patch = _shell_apply_patch(command)
        if patch is not None:
            operation = "patch"
            action_tool_name = "Edit"
            parameters = patch
            action_parameters = patch
            command = None
            write_targets = _patch_targets(patch) or None

    if (family == "specstory" and normalized_name == "texteditgroup" and write_targets
            and all("/" not in path and "\\" not in path for path in write_targets)):
        cwd = None
    if operation.startswith("remote_"):
        action_tool_name = raw_name or "unknown"
        action_parameters = parameters
        tool_action = _tool_action(
            tool_name=action_tool_name, parameters=action_parameters
        )
    else:
        tool_action = _tool_action(
            tool_name=action_tool_name,
            parameters=action_parameters,
            command=command,
        )

    if operation not in {"file_write", "file_edit", "file_delete", "notebook_edit", "patch"}:
        write_targets = None
    shell_read = parse_shell_read(command) if operation == "shell_command" else None
    if shell_read is not None:
        read_targets = tuple(target.path for target in shell_read.targets)
    identity_key = (
        operation,
        source,
        channel if operation.startswith("remote_") else None,
        raw_name,
        tool_action.action_identity,
        tool_action.tool_input_hash,
        cwd,
        path_platform,
    )
    request_complete = _get(call, "request_complete") is not False
    if any("REDACTED" in path.replace("\\", "/").rsplit("/", 1)[-1]
           for path in (*read_targets, *(write_targets or ()))):
        read_targets = ()
        write_targets = None
        request_complete = False
    return AdaptedCall(
        call=call,
        operation=operation,
        parameters=parameters,
        parameter_status=parameter_status,
        tool_action=tool_action,
        identity_key=identity_key,
        cwd=cwd,
        path_platform=path_platform,
        nested_calls=formatted.nested_calls if formatted is not None else (),
        read_targets=read_targets,
        write_targets=write_targets,
        source=source,
        channel=channel,
        shell_read=shell_read,
        request_complete=request_complete,
        family=family,
        provider=provider,
        extra_facts=tuple(extra_facts.items()),
        registered_action=registered_action,
    )
