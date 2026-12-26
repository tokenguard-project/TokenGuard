"""The actions and proven user-visible text covered by E.1."""

from types import SimpleNamespace

from src.engine.balance.graph_replay import _FILE_READ_TOOLS
from src.engine.semantics.tools import _META_TOOLS
from .e_commands import e_command_class

_OBSERVATIONS = frozenset({"file_read", "search", "read_only_command", "check_command", "web"})
_SKIPPED = _OBSERVATIONS | {"no_change", "not_user_visible", "empty_model_text"}


def e_scope_class(node) -> str:
    keys = node.entity_keys or {}
    if node.kind == "llm_decision":
        if keys.get("text_visibility_protocol") == "rq1-v1":
            if "visible_text" not in keys:
                return "not_user_visible"
            if not keys["visible_text"].strip():
                return "empty_model_text"
        return "user_visible_text"
    if node.kind != "tool_execution":
        return "other"
    if keys.get("evidence_protocol") == "rq1-v1":
        observation = keys.get("evidence_observation")
        if observation in _OBSERVATIONS:
            return observation
        change = {"none": "no_change", "files": "write"}.get(keys.get("evidence_change"))
        if change:
            return change
        if keys.get("operation") == "shell_command" and keys.get("call_background") != "true":
            command_class = e_command_class(keys.get("action_command"))
            if command_class:
                return {"read_only": "read_only_command", "check": "check_command"}[command_class]
        if keys.get("tool_name", "").casefold() in _META_TOOLS:
            return "no_change"
        if keys.get("action_detail") in {None, "null", "{}"}:
            return "no_action_detail"
        return "unknown_change"
    tool = keys.get("tool_name", "")
    if tool in _FILE_READ_TOOLS:
        return "file_read" if tool == "Read" else "search"
    if tool in {"WebFetch", "WebSearch"}:
        return "web"
    if tool.casefold() in {"todowrite", "update_plan", "manage_todo_list"} | _META_TOOLS:
        return "no_change"
    if tool == "Bash":
        command_class = e_command_class(keys.get("action_command"))
        if command_class:
            return {"read_only": "read_only_command", "check": "check_command"}[command_class]
    if "action_detail" in keys and keys["action_detail"] in {None, "null", "{}"}:
        return "no_action_detail"
    if tool in {"Write", "Edit", "MultiEdit", "NotebookEdit"}:
        return "write"
    return "unknown_change"


def e_scope_reason(node) -> str | None:
    scope = e_scope_class(node)
    if scope in {"empty_model_text", "no_action_detail"}:
        return scope
    return f"outside_e_scope:{scope}" if scope in _SKIPPED else None


def candidate_scope_reason(candidate, chain=None) -> str | None:
    target = getattr(chain, "target", None)
    return e_scope_reason(SimpleNamespace(
        kind=candidate.evidence.get("kind") or getattr(target, "kind", ""),
        entity_keys=candidate.evidence.get("entity_keys") or getattr(target, "entity_keys", {}),
    ))
