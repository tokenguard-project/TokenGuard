"""Server-side device credential issuance for enterprise Trace delivery."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SAFE_TENANT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_PBKDF2_ITERATIONS = 120_000


class EnrollmentUnauthorizedError(PermissionError):
    """A device enrollment request cannot prove tenant deployment authority."""


@dataclass(frozen=True)
class DeviceEnrollment:
    """One-time response that the installer stores with Windows DPAPI."""

    tenant_id: str
    device_id: str
    device_credential: str


class DeviceCredentialRegistry:
    """Durable registry that retains only credential derivations, never plaintext."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)

    def provision_tenant(self, tenant_id: str, *, enrollment_secret: str) -> None:
        """Create or rotate a server-side tenant enrollment secret hash."""
        tenant = _require_tenant(tenant_id)
        if not enrollment_secret:
            raise ValueError("enrollment secret must not be empty")
        data = self._read()
        tenants = data["tenants"]
        existing = tenants.get(tenant, {})
        devices = existing.get("devices", {}) if isinstance(existing, dict) else {}
        tenants[tenant] = {
            "enrollment": _derive_record(enrollment_secret),
            "devices": devices,
        }
        self._write(data)

    def enroll(
        self, tenant_id: str, *, enrollment_secret: str, device_label: str | None = None
    ) -> DeviceEnrollment:
        """Issue one device credential after checking an enterprise deployment secret."""
        del device_label  # Local labels are not needed for authorization or diagnostics.
        tenant = _require_tenant(tenant_id)
        data = self._read()
        tenant_data = data["tenants"].get(tenant)
        if not isinstance(tenant_data, dict) or not _matches_record(
            tenant_data.get("enrollment"), enrollment_secret
        ):
            raise EnrollmentUnauthorizedError("tenant enrollment is unauthorized")

        device_id = f"device-{secrets.token_urlsafe(12)}"
        credential = f"trd_{secrets.token_urlsafe(32)}"
        devices = tenant_data.setdefault("devices", {})
        devices[device_id] = {"credential": _derive_record(credential), "revoked": False}
        self._write(data)
        return DeviceEnrollment(tenant, device_id, credential)

    def verify(self, tenant_id: str, device_id: str, credential: str) -> bool:
        """Verify a trace bearer credential without revealing why it did not match."""
        try:
            tenant = _require_tenant(tenant_id)
            data = self._read()
            tenant_data = data["tenants"].get(tenant)
            if not isinstance(tenant_data, dict):
                return False
            device = tenant_data.get("devices", {}).get(device_id)
            return bool(
                isinstance(device, dict)
                and not device.get("revoked", False)
                and _matches_record(device.get("credential"), credential)
            )
        except (OSError, ValueError, json.JSONDecodeError, KeyError, TypeError):
            return False

    def revoke(self, tenant_id: str, device_id: str) -> None:
        """Make an issued credential unusable while retaining only its hash record."""
        tenant = _require_tenant(tenant_id)
        data = self._read()
        tenant_data = data["tenants"].get(tenant)
        if not isinstance(tenant_data, dict):
            return
        device = tenant_data.get("devices", {}).get(device_id)
        if not isinstance(device, dict):
            return
        device["revoked"] = True
        self._write(data)

    def _read(self) -> dict[str, Any]:
        if not self._path.exists():
            return {"version": 1, "tenants": {}}
        data = json.loads(self._path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("tenants"), dict):
            raise TypeError("credential registry is invalid")
        return data

    def _write(self, data: dict[str, Any]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
        descriptor, temporary_name = tempfile.mkstemp(prefix=".credentials-", dir=self._path.parent)
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, self._path)
        finally:
            temporary_path.unlink(missing_ok=True)


def _require_tenant(value: str) -> str:
    if not _SAFE_TENANT.fullmatch(value):
        raise ValueError("tenant_id is invalid")
    return value


def _derive_record(secret: str) -> dict[str, str]:
    salt = secrets.token_bytes(16)
    return {
        "salt": salt.hex(),
        "digest": hashlib.pbkdf2_hmac(
            "sha256", secret.encode("utf-8"), salt, _PBKDF2_ITERATIONS
        ).hex(),
    }


def _matches_record(record: object, candidate: str) -> bool:
    if not candidate or not isinstance(record, dict):
        return False
    try:
        salt = bytes.fromhex(str(record["salt"]))
        expected = str(record["digest"])
    except (KeyError, TypeError, ValueError):
        return False
    actual = hashlib.pbkdf2_hmac(
        "sha256", candidate.encode("utf-8"), salt, _PBKDF2_ITERATIONS
    ).hex()
    return hmac.compare_digest(expected, actual)
