"""Unified entrypoint for TokenGuard sourceless binary distributions.

Keeps top-level imports strictly stdlib-only so per-tool hook invocations
(``tokenguard _hook --host <host> --state-dir <dir>``) bypass heavy
engine/CLI imports and execute with minimal latency.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence

_PY_BOOL_FLAGS: frozenset[str] = frozenset(
    {"-B", "-E", "-I", "-O", "-OO", "-P", "-S", "-s", "-u"}
)


def _ensure_utf8_streams() -> None:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001 - best-effort on non-reconfigurable streams
                pass


def _ensure_tls_ca_bundle() -> None:
    """Point OpenSSL / urllib at bundled certifi CA certs in frozen builds.

    Only called on non-``_hook`` paths so per-tool hook dispatch stays strictly
    stdlib-only and low-latency.
    """
    if not getattr(sys, "frozen", False):
        return
    from pathlib import Path

    existing = os.environ.get("SSL_CERT_FILE", "").strip()
    if existing and Path(existing).is_file():
        return
    try:
        import certifi  # noqa: PLC0415

        ca_path = certifi.where()
        if isinstance(ca_path, str) and ca_path and Path(ca_path).is_file():
            os.environ["SSL_CERT_FILE"] = ca_path
            os.environ.setdefault("REQUESTS_CA_BUNDLE", ca_path)
    except Exception:  # noqa: BLE001 - best-effort TLS bundle wiring
        pass


def _parse_python_compat_dispatch(
    args: list[str],
) -> tuple[str, list[str]] | None:
    """Detect Python-style ``[-B] [-X utf8] -m <module>`` invocations.

    Used by hosts such as DSH ``BridgeClient`` that spawn the configured
    executable with ``-B -X utf8 -m src.harness.dsh_bridge``.
    """
    idx = 0
    n = len(args)
    saw_py_flag = False
    while idx < n:
        tok = args[idx]
        if tok in _PY_BOOL_FLAGS:
            saw_py_flag = True
            idx += 1
            continue
        if tok == "-X":
            if idx + 1 >= n:
                return None
            saw_py_flag = True
            idx += 2
            continue
        if tok.startswith("-X") and len(tok) > 2:
            saw_py_flag = True
            idx += 1
            continue
        break

    if idx >= n:
        return None
    if args[idx] == "-m" and idx + 1 < n:
        return args[idx + 1], args[idx + 2 :]
    if saw_py_flag and args[idx].replace("\\", "/").endswith("hook_client.py"):
        return "src.harness.user_plugin.hook_client", args[idx + 1 :]
    return None


def _is_internal_judge_hook() -> bool:
    env = os.environ
    if env.get("TOKENGUARD_BYPASS", "").strip().lower() in {"1", "true", "yes", "on"}:
        return True
    if env.get("TOKENGUARD_ROLE") == "semantic_judge":
        return True
    try:
        return int(env.get("TOKENGUARD_JUDGE_DEPTH", "0")) >= 1
    except ValueError:
        return False


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)

    if args:
        head = args[0]
        if head == "_hook":
            if _is_internal_judge_hook():
                print("{}", flush=True)
                return 0
            from src.harness.user_plugin import hook_client

            return int(hook_client.main(args[1:]))
        if head == "_daemon":
            _ensure_utf8_streams()
            _ensure_tls_ca_bundle()
            from src.harness.user_plugin import daemon

            return int(daemon.main(args[1:]))
        if head == "_dsh-bridge":
            from src.harness import dsh_bridge

            return int(dsh_bridge.main())

        compat = _parse_python_compat_dispatch(args)
        if compat is not None:
            module_name, rest = compat
            if module_name == "src.harness.dsh_bridge":
                from src.harness import dsh_bridge

                return int(dsh_bridge.main())
            if module_name == "src.harness.user_plugin.hook_client":
                from src.harness.user_plugin import hook_client

                return int(hook_client.main(rest))
            if module_name == "src.harness.user_plugin.daemon":
                _ensure_utf8_streams()
                _ensure_tls_ca_bundle()
                from src.harness.user_plugin import daemon

                return int(daemon.main(rest))
            if module_name == "src.harness.user_plugin.cli":
                _ensure_utf8_streams()
                _ensure_tls_ca_bundle()
                from src.harness.user_plugin import cli

                return int(cli.main(rest))
            sys.stderr.write(
                f"tokenguard: unsupported module dispatch: {module_name}\n"
            )
            return 2

    _ensure_utf8_streams()
    _ensure_tls_ca_bundle()
    from src.harness.user_plugin import cli

    return int(cli.main(args))


if __name__ == "__main__":
    raise SystemExit(main())
