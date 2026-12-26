"""OpenClaw tool input normalization: host fields in, shared identity out.

Only host fields are handled here; no redundancy rule lives in this module.
The field names are the ones the pinned OpenClaw 2026.9.2 host advertises
and hooks (``test/openclaw_intervention_host_contract.test.mjs``):

- ``exec`` with a local shell command, and the plugin's supervised tool
  (``supervised_execute``, or ``<server>__supervised_execute`` over native
  MCP), map to the existing Bash input: the command is kept verbatim and the
  action identity is the one ``extract_tool_action`` computes for the Claude
  route.  The host call id never enters it -- a call id is attribution, not
  a repeat identity.
- Code-mode exec, another execution host, elevated runs, env overrides,
  background/pty runs and a working directory outside the session workspace
  cannot be proven equivalent to a local shell command in this session: they
  abstain with an explicit reason instead of borrowing a similar identity.
- ``read`` keeps path/offset/limit/cursor (resolved against the workspace) as
  evidence only; the shared matcher has no read identity or range field, so
  it is ``unsupported`` for strong intervention.
- Any other tool is ``unsupported``.
"""

from __future__ import annotations

import ntpath
import os.path as _path
from dataclasses import dataclass, field
from typing import Literal

from src.engine.modeling.tool_action_identity import extract_tool_action

_SUPERVISED_TOOL = "supervised_execute"
_CODE_MODE_INPUT_KINDS = frozenset({"javascript", "typescript"})
_LOCAL_EXEC_HOSTS = frozenset({None, "auto"})


@dataclass(frozen=True)
class OpenClawToolInput:
    """One normalized OpenClaw tool call."""

    status: Literal["supported", "unsupported"]
    reason_code: str | None
    tool_name: str | None = None
    command: str | None = None
    action_identity: str | None = None
    evidence: dict = field(default_factory=dict)


def _unsupported(reason: str, host_tool_name: str, *, tool_name: str | None = None,
                 evidence: dict | None = None) -> OpenClawToolInput:
    return OpenClawToolInput(
        status="unsupported",
        reason_code=reason,
        tool_name=tool_name,
        evidence=evidence if evidence is not None else {"host_tool_name": host_tool_name},
    )


def _normalized_dir(path: str) -> str:
    # os.path keeps the Windows flattening of case and separators while a
    # Linux host keeps case-sensitive directory identities: /home/u/proj and
    # /home/u/Proj are different directories there.
    return _path.normcase(_path.normpath(path))


def _is_supervised(host_tool_name: str) -> bool:
    return host_tool_name == _SUPERVISED_TOOL or host_tool_name.endswith(
        "__" + _SUPERVISED_TOOL
    )


def _shell_input(host_tool_name: str, command: object) -> OpenClawToolInput:
    if not isinstance(command, str) or not command.strip():
        return _unsupported("OPENCLAW_EXEC_COMMAND_INVALID", host_tool_name)
    action = extract_tool_action({"tool_name": "Bash", "full_command": command})
    return OpenClawToolInput(
        status="supported",
        reason_code=None,
        tool_name="Bash",
        command=command,
        action_identity=action.action_identity,
        evidence={"host_tool_name": host_tool_name, "command": command},
    )


def _exec_input(params: dict, *, tool_kind: str | None, tool_input_kind: str | None,
                workspace_dir: str | None) -> OpenClawToolInput:
    if tool_kind == "code_mode_exec" or tool_input_kind in _CODE_MODE_INPUT_KINDS:
        return _unsupported("OPENCLAW_EXEC_CODE_MODE", "exec")
    if (
        params.get("host") not in _LOCAL_EXEC_HOSTS
        or params.get("node") not in (None, "")
        or params.get("elevated") is True
    ):
        return _unsupported("OPENCLAW_EXEC_HOST_UNSUPPORTED", "exec")
    if params.get("env"):
        return _unsupported("OPENCLAW_EXEC_ENV_UNSUPPORTED", "exec")
    if params.get("background") is True or params.get("pty") is True:
        return _unsupported("OPENCLAW_EXEC_MODE_UNSUPPORTED", "exec")
    workdir = params.get("workdir")
    if workdir not in (None, ""):
        if (
            not isinstance(workdir, str)
            or workspace_dir is None
            or _normalized_dir(workdir) != _normalized_dir(workspace_dir)
        ):
            return _unsupported("OPENCLAW_EXEC_SCOPE_UNSUPPORTED", "exec")
    return _shell_input("exec", params.get("command"))


def _read_input(params: dict, *, workspace_dir: str | None) -> OpenClawToolInput:
    path = params.get("path")
    if not isinstance(path, str) or not path.strip():
        return _unsupported("OPENCLAW_READ_PATH_INVALID", "read", tool_name="Read")
    evidence: dict = {"host_tool_name": "read", "path": path}
    if workspace_dir is not None:
        evidence["resolved_path"] = ntpath.normpath(
            ntpath.join(workspace_dir, path.replace("/", "\\"))
        )
    for key in ("offset", "limit", "cursor"):
        value = params.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            evidence[key] = value
    return _unsupported("OPENCLAW_READ_IDENTITY_UNSUPPORTED", "read", tool_name="Read",
                        evidence=evidence)


def normalize_openclaw_tool_call(
    host_tool_name: str,
    params: object,
    *,
    workspace_dir: str | None,
    tool_kind: str | None = None,
    tool_input_kind: str | None = None,
) -> OpenClawToolInput:
    """Normalize one host tool call (``event.toolName``/``event.params``)."""
    if not isinstance(params, dict):
        return _unsupported("OPENCLAW_TOOL_PARAMS_INVALID", str(host_tool_name))
    if host_tool_name == "exec":
        return _exec_input(params, tool_kind=tool_kind, tool_input_kind=tool_input_kind,
                           workspace_dir=workspace_dir)
    if isinstance(host_tool_name, str) and _is_supervised(host_tool_name):
        return _shell_input(host_tool_name, params.get("command"))
    if host_tool_name == "read":
        return _read_input(params, workspace_dir=workspace_dir)
    return _unsupported("OPENCLAW_TOOL_UNSUPPORTED", str(host_tool_name))


__all__ = ["OpenClawToolInput", "normalize_openclaw_tool_call"]
