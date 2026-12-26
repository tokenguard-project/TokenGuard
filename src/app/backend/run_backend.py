"""PyInstaller entry point for the FastAPI backend.

Starts uvicorn with the FastAPI app, configurable via CLI args or env vars.
Designed to be compiled into a standalone .exe by PyInstaller.
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
from collections.abc import Sequence
from pathlib import Path, PureWindowsPath
from typing import TextIO

# When run as a plain script (e.g. `python run_backend.py` from src/app/backend),
# ensure <repo> — the repo root, where the top-level `src` package lives — is importable.
# Skipped in a frozen PyInstaller build, where `src.engine` is bundled and __file__ points
# into a temp extraction dir. run_backend.py is at <repo>/src/app/backend/ -> parents[3] == <repo>.
if not getattr(sys, "frozen", False):
    _REPO_ROOT = Path(__file__).resolve().parents[3]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
) -> int:
    parser = argparse.ArgumentParser(description="TokReduce Backend Server")
    parser.add_argument(
        "--host",
        default=os.environ.get("TOKEN_TOOL_BACKEND_HOST", "127.0.0.1"),
        help="Bind host (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("TOKEN_TOOL_BACKEND_PORT", "8000")),
        help="Bind port (default: 8000)",
    )
    parser.add_argument(
        "--db-url",
        default=os.environ.get("TOKEN_TOOL_DATABASE_URL", ""),
        help="Database URL override (default: use app config or env TOKEN_TOOL_DATABASE_URL)",
    )
    hook_modes = parser.add_mutually_exclusive_group()
    hook_modes.add_argument(
        "--hook-evaluate",
        action="store_true",
        help="Evaluate one native hook event over stdin instead of starting uvicorn",
    )
    hook_modes.add_argument(
        "--hook-emit-context",
        action="store_true",
        help="Emit the rendered constraint prompt as hook additionalContext",
    )
    hook_modes.add_argument(
        "--hook-register-live",
        action="store_true",
        help="Forward one native hook event for live observation only",
    )
    hook_modes.add_argument(
        "--mcp-supervised-execute",
        action="store_true",
        help="Serve persistent targeted command execution over MCP stdio",
    )
    parser.add_argument(
        "--backend-url",
        default=os.environ.get("TOKEN_TOOL_BACKEND_URL", "http://127.0.0.1:8000"),
        help="Backend base URL used by --hook-register-live",
    )
    parser.add_argument("--profile-session-id")
    parser.add_argument("--level")
    parser.add_argument("--finding-id", action="append", default=[])
    parser.add_argument("--category", action="append", default=[])
    parser.add_argument("--audit-log")
    parser.add_argument(
        "--max-chars",
        type=int,
        default=None,
        help="Per-injection character cap forwarded to --hook-emit-context",
    )
    parser.add_argument("--session-id")
    parser.add_argument("--cwd")
    parser.add_argument("--bash-path")
    parser.add_argument("--balance-rule1", action="store_true")
    parser.add_argument("--balance-batch2", action="store_true")
    parser.add_argument(
        "--balance-batch2-mode",
        choices=("shadow", "enforce"),
        default="shadow",
    )
    parser.add_argument(
        "--balance-identity",
        choices=("strict", "core", "effective"),
        default="effective",
    )
    parser.add_argument(
        "--balance-readonly-head",
        action="append",
        default=[],
    )
    parser.add_argument(
        "--adapter-variant",
        choices=("modern", "legacy"),
        default=None,
        help="Explicit Claude runtime route (required for hook/MCP modes)",
    )
    parser.add_argument("--policy-revision", default=None)
    parser.add_argument(
        "--balance-followup",
        choices=("off", "observe", "guide"),
        default="off",
        help="Balance followup observation (host side only; default off)",
    )
    parser.add_argument(
        "--followup-state-path",
        default=None,
        help="Absolute session-scoped followup state file (required when on)",
    )
    parser.add_argument(
        "--safety-gate",
        choices=("off", "observe", "apply"),
        default="off",
        help="Stage-1 safety gate on the modern Claude carriers (default off)",
    )
    parser.add_argument(
        "--gate-audit-log",
        default=None,
        help="Absolute gate record file of the supervised MCP (required when on)",
    )
    parser.add_argument(
        "--route",
        choices=("claude", "openclaw/default"),
        default="claude",
        help="Host route of --mcp-supervised-execute (default: claude)",
    )
    args = parser.parse_args(argv)

    if args.db_url:
        os.environ["TOKEN_TOOL_DATABASE_URL"] = args.db_url

    _validate_claude_runtime_route(args, parser)

    if (
        args.hook_evaluate
        or args.hook_emit_context
        or args.hook_register_live
        or args.mcp_supervised_execute
    ):
        _speak_utf8(stdin, stdout)

    if args.hook_evaluate:
        hook_cli = importlib.import_module("src.harness.hooks.cli")
        followup_kwargs = (
            {
                "balance_followup": args.balance_followup,
                "followup_state_path": args.followup_state_path,
            }
            if args.balance_followup != "off"
            else {}
        )
        gate_kwargs = (
            {"safety_gate": args.safety_gate} if args.safety_gate != "off" else {}
        )
        return hook_cli.main(
            stdin,
            stdout,
            profile_session_id=args.profile_session_id,
            level=args.level,
            finding_ids=args.finding_id,
            categories=args.category,
            audit_log=args.audit_log,
            balance_rule1=args.balance_rule1,
            balance_batch2=args.balance_batch2,
            balance_batch2_mode=args.balance_batch2_mode,
            balance_identity=args.balance_identity,
            balance_readonly_heads=frozenset(args.balance_readonly_head),
            adapter_variant=args.adapter_variant,
            policy_revision=args.policy_revision,
            **followup_kwargs,
            **gate_kwargs,
        )

    if args.hook_emit_context:
        missing = [
            name
            for name, value in (
                ("--db-url", args.db_url),
                ("--profile-session-id", args.profile_session_id),
            )
            if not isinstance(value, str) or not value.strip()
        ]
        if missing:
            parser.error("--hook-emit-context requires " + ", ".join(missing))
        if args.level:
            # The modern context route renders plan text only; a level is a
            # legacy DB-mode render knob and never crosses this boundary.
            parser.error("--hook-emit-context (modern) rejects --level")
        context_emitter = importlib.import_module(
            "src.harness.hooks.context_emitter"
        )
        forwarded = [
            "--db-url",
            args.db_url,
            "--profile-session-id",
            args.profile_session_id,
            "--adapter-variant",
            "modern",
            "--policy-revision",
            args.policy_revision,
        ]
        for finding_id in args.finding_id:
            forwarded.extend(["--finding-id", finding_id])
        if args.audit_log:
            forwarded.extend(["--audit-log", args.audit_log])
        if args.max_chars is not None:
            forwarded.extend(["--max-chars", str(args.max_chars)])
        return context_emitter.run(forwarded, stdin_text=stdin.read())

    if args.hook_register_live:
        hook_registration = importlib.import_module(
            "src.harness.hooks.live_registration"
        )
        return hook_registration.main(
            stdin,
            stdout,
            backend_url=args.backend_url,
        )

    if args.mcp_supervised_execute:
        missing = [
            name
            for name, value in (
                ("--db-url", args.db_url),
                ("--session-id", args.session_id),
                ("--cwd", args.cwd),
                ("--bash-path", args.bash_path),
            )
            if not isinstance(value, str) or not value.strip()
        ]
        if missing:
            parser.error(
                "--mcp-supervised-execute requires " + ", ".join(missing)
            )
        if not _is_absolute_path(args.cwd):
            parser.error("--cwd must be an absolute path")
        if not _is_absolute_path(args.bash_path):
            parser.error("--bash-path must be an absolute path")

        database = importlib.import_module("src.engine.platform.storage.database")
        supervised_execute = importlib.import_module(
            "src.harness.mcp.supervised_execute"
        )
        supervised_server = importlib.import_module(
            "src.harness.mcp.supervised_server"
        )
        from src.engine.agent_adapters.contracts import AdapterVariant

        if args.route == "openclaw/default":
            # The OpenClaw host route: its own cancel confirmer and call
            # binder, no Claude finding facts, and every call tied to the
            # trusted host call id the host's tool wrapper sends in _meta.
            supervised_route = importlib.import_module("src.harness.mcp.supervised_route")
            service = supervised_execute.SupervisedExecuteService(
                session_factory=database.SessionLocal,
                session_id=args.session_id,
                cwd=args.cwd,
                bash_path=args.bash_path,
                adapter_variant=AdapterVariant.DEFAULT,
                policy_revision=None,
                finding_ids=(),
                confirm_cancel=supervised_route.openclaw_cancel_confirmer(
                    database.SessionLocal, session_id=args.session_id
                ),
                execution_binder=supervised_route.OpenClawExecutionBinder(
                    session_id=args.session_id
                ),
            )
            return supervised_server.SupervisedMcpServer(
                service, require_host_call_id=True
            ).serve(stdin, stdout)

        service = supervised_execute.SupervisedExecuteService(
            session_factory=database.SessionLocal,
            session_id=args.session_id,
            cwd=args.cwd,
            bash_path=args.bash_path,
            adapter_variant=AdapterVariant.MODERN,
            policy_revision=args.policy_revision,
            finding_ids=tuple(args.finding_id),
            **(
                {
                    "safety_gate": args.safety_gate,
                    "gate_audit_log": args.gate_audit_log,
                }
                if args.safety_gate != "off"
                else {}
            ),
        )
        if args.balance_followup == "off":
            return supervised_server.SupervisedMcpServer(service).serve(stdin, stdout)
        # The observer is built here from the same session facts the hooks
        # get -- never read back from the service's private fields.
        balance_followup = importlib.import_module("src.harness.balance_followup")
        observer = balance_followup.FollowupCoordinator(
            args.followup_state_path,
            product_session_id=args.session_id,
            policy_revision=args.policy_revision,
            mode=args.balance_followup,
        )
        return supervised_server.SupervisedMcpServer(
            service, followup=observer, followup_cwd=args.cwd
        ).serve(stdin, stdout)

    from src.engine.platform.runtime import configure_windows_event_loop_policy

    configure_windows_event_loop_policy()
    import uvicorn
    from src.engine.main import create_app

    app = create_app()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def _speak_utf8(*streams: TextIO) -> None:
    """Carry hook and MCP stdio as UTF-8 whatever the machine's code page.

    Claude Code writes every payload and reads every answer as UTF-8, but
    Python opens a pipe in the locale code page (936 on Chinese Windows): a
    Chinese payload then fails to parse and Chinese result text reaches the
    host as bytes it cannot decode.  Streams without ``reconfigure`` (test
    doubles) are left as they are.
    """
    for stream in streams:
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")


def _validate_claude_runtime_route(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    """Gate the three Claude runtime modes on explicit route facts.

    Pure argv validation: it runs before any dynamic import, never writes a
    host payload and never instantiates an adapter.  Non-Claude modes
    (``--hook-register-live``, the uvicorn server) are untouched.
    """
    followup_on = args.balance_followup != "off"
    if args.followup_state_path is not None and not followup_on:
        parser.error("--followup-state-path requires --balance-followup observe|guide")
    if followup_on:
        # Host-side only: the modern Claude hook and supervised MCP carriers.
        if args.route != "claude" or not (
            args.hook_evaluate or args.mcp_supervised_execute
        ):
            parser.error(
                "--balance-followup is only for the modern Claude hook and supervised MCP"
            )
        if args.adapter_variant != "modern":
            parser.error("--balance-followup requires --adapter-variant modern")
        if not args.followup_state_path or not _is_absolute_path(
            args.followup_state_path
        ):
            parser.error("--balance-followup requires an absolute --followup-state-path")
    gate_on = args.safety_gate != "off"
    if args.gate_audit_log is not None and not (gate_on and args.mcp_supervised_execute):
        parser.error("--gate-audit-log requires --safety-gate on the supervised MCP")
    if gate_on:
        # Host-side only: the modern Claude hook and supervised MCP carriers.
        if args.route != "claude" or not (
            args.hook_evaluate or args.mcp_supervised_execute
        ):
            parser.error(
                "--safety-gate is only for the modern Claude hook and supervised MCP"
            )
        if args.adapter_variant != "modern":
            parser.error("--safety-gate requires --adapter-variant modern")
        if args.mcp_supervised_execute and not (
            args.gate_audit_log and _is_absolute_path(args.gate_audit_log)
        ):
            parser.error(
                "--safety-gate on the supervised MCP requires an absolute --gate-audit-log"
            )
    if args.route == "openclaw/default":
        # The OpenClaw route serves only the supervised MCP carrier and takes
        # no Claude route facts; a first supervised run needs no finding.
        if not args.mcp_supervised_execute:
            parser.error("--route openclaw/default is only for --mcp-supervised-execute")
        offenders = [
            flag
            for flag, value in (
                ("--adapter-variant", args.adapter_variant),
                ("--policy-revision", args.policy_revision),
                ("--finding-id", args.finding_id),
                ("--category", args.category),
                ("--balance-rule1", args.balance_rule1),
                ("--balance-batch2", args.balance_batch2),
                ("--balance-readonly-head", args.balance_readonly_head),
            )
            if value
        ]
        if offenders:
            parser.error("the OpenClaw supervised route rejects " + ", ".join(offenders))
        return
    if not (
        args.hook_evaluate
        or args.hook_emit_context
        or args.mcp_supervised_execute
    ):
        return
    missing = [
        flag
        for flag, value in (
            ("--adapter-variant", args.adapter_variant),
            ("--policy-revision", args.policy_revision),
        )
        if not isinstance(value, str) or not value.strip()
    ]
    if missing:
        parser.error("Claude runtime route requires " + ", ".join(missing))

    if args.adapter_variant == "modern":
        # A followup hook without a1 findings is the passive branch only; the
        # hook itself never evaluates without findings.
        passive_followup_hook = followup_on and args.hook_evaluate
        if (
            not args.finding_id and not passive_followup_hook
        ) or any(not value.strip() for value in args.finding_id):
            parser.error(
                "modern Claude routes require at least one --finding-id"
            )
        offenders = [
            flag
            for flag, value in (
                ("--category", args.category),
                ("--balance-rule1", args.balance_rule1),
                ("--balance-batch2", args.balance_batch2),
                ("--balance-readonly-head", args.balance_readonly_head),
            )
            if value
        ]
        if offenders:
            parser.error("modern Claude routes reject " + ", ".join(offenders))
        return

    # Legacy keeps only its explicit a1 hook route: no supervised MCP
    # carrier, and the DB-mode context render belongs to modern only.
    if args.mcp_supervised_execute:
        parser.error("legacy Claude route has no supervised MCP carrier")
    if args.hook_emit_context:
        parser.error(
            "legacy Claude context is the emitter's --context-file route; "
            "run_backend does not serve it"
        )


def _is_absolute_path(value: str) -> bool:
    return Path(value).is_absolute() or PureWindowsPath(value).is_absolute()


if __name__ == "__main__":
    raise SystemExit(main())
