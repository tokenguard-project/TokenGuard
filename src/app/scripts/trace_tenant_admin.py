"""Administer the enterprise Trace device registry on a receiver host.

The registry stores only credential derivations, so this tool can create and
revoke access without ever handling or printing a stored secret. The enrollment
secret for `provision` is read from a file rather than argv so it does not reach
the process list or a shell history file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.engine.platform.enterprise_credentials import DeviceCredentialRegistry  # noqa: E402

_DEFAULT_REGISTRY = Path("/etc/tokenreduce-traces/devices.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trace-tenant-admin")
    parser.add_argument(
        "--registry",
        type=Path,
        default=_DEFAULT_REGISTRY,
        help="path to the device registry JSON (default: /etc/tokenreduce-traces/devices.json)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    provision = subparsers.add_parser("provision", help="provision or rotate a tenant")
    provision.add_argument("--tenant", required=True)
    provision.add_argument("--secret-file", type=Path, required=True)

    subparsers.add_parser("list", help="list tenants and device counts")

    revoke = subparsers.add_parser("revoke", help="revoke a device credential")
    revoke.add_argument("--tenant", required=True)
    revoke.add_argument("--device", required=True)
    return parser


def command_provision(arguments: argparse.Namespace) -> int:
    try:
        secret = arguments.secret_file.read_text(encoding="utf-8").strip()
    except OSError:
        print(f"cannot read secret file: {arguments.secret_file}", file=sys.stderr)
        return 2
    if not secret:
        print("enrollment secret file is empty", file=sys.stderr)
        return 2
    try:
        DeviceCredentialRegistry(arguments.registry).provision_tenant(
            arguments.tenant, enrollment_secret=secret
        )
    except ValueError as error:
        print(f"cannot provision tenant: {error}", file=sys.stderr)
        return 2
    print(f"provisioned tenant={arguments.tenant}")
    return 0


def command_list(arguments: argparse.Namespace) -> int:
    if not arguments.registry.exists():
        print("registry is empty")
        return 0
    try:
        data = json.loads(arguments.registry.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        print(f"cannot read registry: {arguments.registry}", file=sys.stderr)
        return 2
    tenants = (
        data["tenants"] if isinstance(data, dict) and isinstance(data.get("tenants"), dict) else {}
    )
    if not tenants:
        print("registry is empty")
        return 0
    for tenant_id in sorted(tenants):
        tenant = tenants[tenant_id]
        devices = tenant.get("devices", {}) if isinstance(tenant, dict) else {}
        print(f"tenant={tenant_id} devices={len(devices)}")
        for device_id in sorted(devices):
            device = devices[device_id]
            revoked = (
                bool(device.get("revoked", False)) if isinstance(device, dict) else False
            )
            print(f"  device={device_id} revoked={revoked}")
    return 0


def command_revoke(arguments: argparse.Namespace) -> int:
    try:
        data = json.loads(arguments.registry.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        print(f"cannot read registry: {arguments.registry}", file=sys.stderr)
        return 2
    tenants = (
        data["tenants"] if isinstance(data, dict) and isinstance(data.get("tenants"), dict) else {}
    )
    if arguments.tenant not in tenants:
        print(f"unknown tenant: {arguments.tenant}", file=sys.stderr)
        return 2
    tenant = tenants[arguments.tenant]
    devices = tenant.get("devices", {}) if isinstance(tenant, dict) else {}
    if arguments.device not in devices:
        print(f"unknown device: {arguments.device}", file=sys.stderr)
        return 2
    DeviceCredentialRegistry(arguments.registry).revoke(
        arguments.tenant, arguments.device
    )
    print(f"revoked tenant={arguments.tenant} device={arguments.device}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    if arguments.command == "provision":
        return command_provision(arguments)
    if arguments.command == "list":
        return command_list(arguments)
    if arguments.command == "revoke":
        return command_revoke(arguments)
    parser.error(f"unrecognized command: {arguments.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
