"""Windows restricted-token and NTFS DACL isolation for RQ4 runner slots.

Slot directories must be prepared before a run populates them. The runner's
normal user token remains usable for orchestration and inspection.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import ctypes
from ctypes import wintypes as w
from dataclasses import dataclass, field
from datetime import datetime, timezone
import errno
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any, BinaryIO, Mapping, Sequence

__all__ = [
    "SANDBOX_DOMAIN_PREFIX", "GLOBAL_SANDBOX_SID", "MAX_SANDBOX_SLOTS", "slot_sid",
    "SandboxSlotLease", "acquire_sandbox_slot", "deny_directory_for_sandbox",
    "deny_path_for_sandbox", "deny_directory_writes_for_sandbox", "ensure_slot_parent_acl",
    "get_windows_memory_commit_status",
    "prepare_isolated_slot_dir", "ensure_experiment_sandbox_acls", "revoke_stale_slot_entries",
    "SandboxedProcessResult", "run_subprocess_sandboxed", "verify_sandbox_isolation",
]

SANDBOX_DOMAIN_PREFIX = "S-1-5-21-3940123456-1029384756-564738291"
GLOBAL_SANDBOX_SID = f"{SANDBOX_DOMAIN_PREFIX}-1000"
MAX_SANDBOX_SLOTS = 16

# NTFS access masks and ACE flags. The container mask covers listing, data,
# extended attributes, attributes, deletion, and READ_CONTROL, leaving traverse
# and synchronization available.
_FILE_ALL_ACCESS = 0x001F01FF
_CONTAINER_DENY = 0x00010000 | 0x00020000 | 0x000001DF
# Directory write-deny mask: FILE_ADD_FILE | FILE_ADD_SUBDIRECTORY |
# FILE_WRITE_EA | FILE_DELETE_CHILD | FILE_WRITE_ATTRIBUTES | DELETE |
# WRITE_DAC | WRITE_OWNER. Listing, read attributes/EA, traverse, READ_CONTROL,
# and SYNCHRONIZE stay allowed so ancestor walks (for example esbuild resolving
# vite.config.ts) succeed while creation, deletion, and ACL edits are denied.
_DIR_WRITE_DENY = 0x000D0156
_INHERIT = 0x03  # OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE

# Experiment-root children an agent process needs while it runs: the slot
# tree, toolchains, package caches, method repositories, registry, external
# baseline installs and the WSL image. Every other child holds run artifacts,
# task packages, task source clones, exports or analyses, and is denied.
_RUNTIME_EXP_CHILDREN = frozenset({
    "slots", "tmp", "pinned-harnesses", "tools", "caches", "stage2_5",
    "registry", "external-baselines", "wsl",
})
# stage2_5 children that are package caches rather than experiment data.
_RUNTIME_STAGE25_CHILDREN = frozenset({"pip-cache", "tiktoken", "coact-deps"})
# A method repository is loaded from src/ and its root files. tools/ and test/
# hold the task judges, per-task specs and milestone checks with their
# fixtures; .git holds the same files in history.
_REPO_DENIED_CHILDREN = ("tools", "test", ".git")
_INHERITED_ACE = 0x10
_DENY_ACE = 1
_DACL_SECURITY_INFORMATION = 4
_PROTECTED_DACL_SECURITY_INFORMATION = 0x80000000
_SE_FILE_OBJECT = 1
_OWNER_SECURITY_INFORMATION = 1


def _require_windows() -> None:
    if os.name != "nt":
        raise NotImplementedError("windows_sandbox requires Windows")


def slot_sid(slot_idx: int) -> str:
    if not isinstance(slot_idx, int) or not 0 <= slot_idx < MAX_SANDBOX_SLOTS:
        raise ValueError(f"slot_idx must be between 0 and {MAX_SANDBOX_SLOTS - 1}")
    return f"{SANDBOX_DOMAIN_PREFIX}-{1001 + slot_idx}"


def _validate_slots(max_slots: int, slot_idx: int | None = None) -> None:
    if not isinstance(max_slots, int) or not 1 <= max_slots <= MAX_SANDBOX_SLOTS:
        raise ValueError(f"max_slots must be between 1 and {MAX_SANDBOX_SLOTS}")
    if slot_idx is not None:
        slot_sid(slot_idx)
        if slot_idx >= max_slots:
            raise ValueError("slot index must be below max_slots")


@dataclass
class SandboxSlotLease:
    slot_idx: int
    _file: BinaryIO | None = field(repr=False)
    _lock_dir: Path | None = field(default=None, repr=False)

    def release(self) -> None:
        if self._file is None:
            return
        import msvcrt

        file = self._file
        self._file = None
        try:
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            file.close()

    def quarantine(self, reason: str = "") -> None:
        # Write the quarantine marker first; only release the kernel lock once
        # the marker is durable. If the marker write fails, keep holding the
        # lock so an un-quarantined dirty slot can never be acquired.
        if self._lock_dir is not None:
            marker = self._lock_dir / f"slot-{self.slot_idx}.quarantined"
            timestamp = datetime.now(timezone.utc).isoformat()
            marker.write_text(f"{timestamp}\n{reason}\n", encoding="utf-8")
        self.release()

    def __enter__(self) -> SandboxSlotLease:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


def acquire_sandbox_slot(
    lock_dir: Path, *, max_slots: int = MAX_SANDBOX_SLOTS,
    preferred_slot: int | None = None,
) -> SandboxSlotLease:
    """Try available slots once, holding a kernel byte-range lock for the lease.

    The lock files remain in place so two allocators always lock the same file.
    Windows releases the lock automatically if the owner process exits.
    """
    _require_windows()
    _validate_slots(max_slots, preferred_slot)
    import msvcrt

    lock_dir.mkdir(parents=True, exist_ok=True)
    candidates = list(range(max_slots))
    if preferred_slot is not None:
        candidates.remove(preferred_slot)
        candidates.insert(0, preferred_slot)
    for idx in candidates:
        if (lock_dir / f"slot-{idx}.quarantined").exists():
            continue
        file = (lock_dir / f"slot-{idx}.lock").open("a+b")
        try:
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            file.close()
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
        else:
            # Re-check after locking: another allocator may have quarantined
            # this slot between the pre-lock check and acquiring the lock.
            if (lock_dir / f"slot-{idx}.quarantined").exists():
                try:
                    file.seek(0)
                    msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
                finally:
                    file.close()
                continue
            return SandboxSlotLease(idx, file, lock_dir)
    raise RuntimeError("no sandbox slots available")


# Win32 ABI declarations. Pointer-sized values must retain their size on x64.
_P = ctypes.c_void_p
_PP = ctypes.POINTER(_P)
_DWORD_P = ctypes.POINTER(w.DWORD)


class _SidAndAttributes(ctypes.Structure):
    _fields_ = [("Sid", _P), ("Attributes", w.DWORD)]


class _TokenGroups(ctypes.Structure):
    _fields_ = [("GroupCount", w.DWORD), ("Groups", _SidAndAttributes * 1)]


class _Acl(ctypes.Structure):
    _fields_ = [("AclRevision", w.BYTE), ("Sbz1", w.BYTE), ("AclSize", w.WORD),
                ("AceCount", w.WORD), ("Sbz2", w.WORD)]


class _AceHeader(ctypes.Structure):
    _fields_ = [("AceType", w.BYTE), ("AceFlags", w.BYTE), ("AceSize", w.WORD)]


class _Trustee(ctypes.Structure):
    _fields_ = [("pMultipleTrustee", _P), ("MultipleTrusteeOperation", ctypes.c_int),
                ("TrusteeForm", ctypes.c_int), ("TrusteeType", ctypes.c_int),
                ("ptstrName", _P)]


class _ExplicitAccess(ctypes.Structure):
    _fields_ = [("grfAccessPermissions", w.DWORD), ("grfAccessMode", ctypes.c_int),
                ("grfInheritance", w.DWORD), ("Trustee", _Trustee)]


class _SecurityAttributes(ctypes.Structure):
    _fields_ = [("nLength", w.DWORD), ("lpSecurityDescriptor", _P), ("bInheritHandle", w.BOOL)]


class _StartupInfo(ctypes.Structure):
    _fields_ = [
        ("cb", w.DWORD), ("lpReserved", w.LPWSTR), ("lpDesktop", w.LPWSTR),
        ("lpTitle", w.LPWSTR), ("dwX", w.DWORD), ("dwY", w.DWORD),
        ("dwXSize", w.DWORD), ("dwYSize", w.DWORD), ("dwXCountChars", w.DWORD),
        ("dwYCountChars", w.DWORD), ("dwFillAttribute", w.DWORD), ("dwFlags", w.DWORD),
        ("wShowWindow", w.WORD), ("cbReserved2", w.WORD), ("lpReserved2", _P),
        ("hStdInput", w.HANDLE), ("hStdOutput", w.HANDLE), ("hStdError", w.HANDLE),
    ]


class _StartupInfoEx(ctypes.Structure):
    _fields_ = [("StartupInfo", _StartupInfo), ("lpAttributeList", _P)]


class _ProcessInformation(ctypes.Structure):
    _fields_ = [("hProcess", w.HANDLE), ("hThread", w.HANDLE),
                ("dwProcessId", w.DWORD), ("dwThreadId", w.DWORD)]


class _BasicLimitInformation(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", w.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", w.DWORD),
        ("Affinity", ctypes.c_size_t), ("PriorityClass", w.DWORD), ("SchedulingClass", w.DWORD),
    ]


class _IoCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
    )]


class _ExtendedLimitInformation(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimitInformation), ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", w.DWORD), ("dwMemoryLoad", w.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


if os.name == "nt":
    _advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)

    def _bind(dll, name, result, *args):
        fn = getattr(dll, name)
        fn.restype = result
        fn.argtypes = args
        return fn

    _open_process_token = _bind(_advapi, "OpenProcessToken", w.BOOL, w.HANDLE, w.DWORD, _PP)
    _get_token_information = _bind(_advapi, "GetTokenInformation", w.BOOL, w.HANDLE,
                                   ctypes.c_int, _P, w.DWORD, _DWORD_P)
    _convert_sid = _bind(_advapi, "ConvertStringSidToSidW", w.BOOL, w.LPCWSTR, _PP)
    _equal_sid = _bind(_advapi, "EqualSid", w.BOOL, _P, _P)
    _create_restricted_token = _bind(_advapi, "CreateRestrictedToken", w.BOOL, w.HANDLE,
                                    w.DWORD, w.DWORD, _P, w.DWORD, _P, w.DWORD, _P, _PP)
    _get_named_security = _bind(_advapi, "GetNamedSecurityInfoW", w.DWORD, w.LPCWSTR,
                                ctypes.c_int, w.DWORD, _PP, _PP, _PP, _PP, _PP)
    _set_named_security = _bind(_advapi, "SetNamedSecurityInfoW", w.DWORD, w.LPWSTR,
                                ctypes.c_int, w.DWORD, _P, _P, _P, _P)
    _get_ace = _bind(_advapi, "GetAce", w.BOOL, _P, w.DWORD, _PP)
    _initialize_acl = _bind(_advapi, "InitializeAcl", w.BOOL, _P, w.DWORD, w.DWORD)
    _add_ace = _bind(_advapi, "AddAce", w.BOOL, _P, w.DWORD, w.DWORD, _P, w.DWORD)
    _set_entries = _bind(_advapi, "SetEntriesInAclW", w.DWORD, w.DWORD,
                         ctypes.POINTER(_ExplicitAccess), _P, _PP)
    _get_current_process = _bind(_kernel, "GetCurrentProcess", w.HANDLE)
    _close_handle = _bind(_kernel, "CloseHandle", w.BOOL, w.HANDLE)
    _local_free = _bind(_kernel, "LocalFree", _P, _P)
    _create_pipe = _bind(_kernel, "CreatePipe", w.BOOL, _PP, _PP,
                          ctypes.POINTER(_SecurityAttributes), w.DWORD)
    _set_handle_information = _bind(_kernel, "SetHandleInformation", w.BOOL, w.HANDLE,
                                     w.DWORD, w.DWORD)
    _initialize_attributes = _bind(_kernel, "InitializeProcThreadAttributeList", w.BOOL,
                                   _P, w.DWORD, w.DWORD, ctypes.POINTER(ctypes.c_size_t))
    _update_attribute = _bind(_kernel, "UpdateProcThreadAttribute", w.BOOL, _P, w.DWORD,
                              ctypes.c_size_t, _P, ctypes.c_size_t, _P, _P)
    _delete_attributes = _bind(_kernel, "DeleteProcThreadAttributeList", None, _P)
    _create_process_as_user = _bind(_advapi, "CreateProcessAsUserW", w.BOOL, w.HANDLE,
                                    w.LPCWSTR, w.LPWSTR, _P, _P, w.BOOL, w.DWORD,
                                    _P, w.LPCWSTR, _P, ctypes.POINTER(_ProcessInformation))
    _create_job = _bind(_kernel, "CreateJobObjectW", w.HANDLE, _P, w.LPCWSTR)
    _set_job_information = _bind(_kernel, "SetInformationJobObject", w.BOOL, w.HANDLE,
                                 ctypes.c_int, _P, w.DWORD)
    _terminate_job = _bind(_kernel, "TerminateJobObject", w.BOOL, w.HANDLE, w.UINT)
    _resume_thread = _bind(_kernel, "ResumeThread", w.DWORD, w.HANDLE)
    _wait = _bind(_kernel, "WaitForSingleObject", w.DWORD, w.HANDLE, w.DWORD)
    _get_exit_code = _bind(_kernel, "GetExitCodeProcess", w.BOOL, w.HANDLE, _DWORD_P)
    _read_file = _bind(_kernel, "ReadFile", w.BOOL, w.HANDLE, _P, w.DWORD, _DWORD_P, _P)
    _write_file = _bind(_kernel, "WriteFile", w.BOOL, w.HANDLE, _P, w.DWORD, _DWORD_P, _P)
    _global_memory_status_ex = _bind(_kernel, "GlobalMemoryStatusEx", w.BOOL,
                                     ctypes.POINTER(_MemoryStatusEx))


def _check(ok: Any) -> None:
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())


def _check_status(status: int) -> None:
    if status:
        raise ctypes.WinError(status)


def _sid(stack: ExitStack, text: str) -> int:
    ptr = _P()
    _check(_convert_sid(text, ctypes.byref(ptr)))
    stack.callback(_local_free, ptr)
    return ptr.value


def _process_token(stack: ExitStack, access: int = 0x0008) -> int:
    ptr = _P()
    _check(_open_process_token(_get_current_process(), access, ctypes.byref(ptr)))
    stack.callback(_close_handle, ptr)
    return ptr.value


def _token_info(token: int, cls: int):
    size = w.DWORD()
    _get_token_information(token, cls, None, 0, ctypes.byref(size))
    if not size.value:
        raise ctypes.WinError(ctypes.get_last_error())
    buf = ctypes.create_string_buffer(size.value)
    _check(_get_token_information(token, cls, buf, size, ctypes.byref(size)))
    return buf


@contextmanager
def _dacl(path: Path):
    acl, descriptor = _P(), _P()
    _check_status(_get_named_security(str(path), _SE_FILE_OBJECT, _DACL_SECURITY_INFORMATION,
                                      None, None, ctypes.byref(acl), None, ctypes.byref(descriptor)))
    try:
        yield acl.value
    finally:
        _local_free(descriptor)


def _aces(acl: int | None):
    if acl is None:
        return
    for idx in range(_Acl.from_address(acl).AceCount):
        ptr = _P()
        _check(_get_ace(acl, idx, ctypes.byref(ptr)))
        yield ptr.value, _AceHeader.from_address(ptr.value)


def _deny_matches(address: int, header: _AceHeader, sid: int) -> bool:
    # ACCESS_DENIED_ACE has a four-byte header, mask, then the SID.
    return header.AceType == _DENY_ACE and bool(_equal_sid(address + 8, sid))


def _has_deny(acl: int | None, sid: int, mask: int, flags: int) -> bool:
    for address, header in _aces(acl):
        if (_deny_matches(address, header, sid)
                and ctypes.c_uint32.from_address(address + 4).value == mask
                and header.AceFlags & ~_INHERITED_ACE == flags):
            return True
    return False


def _filter_acl(acl: int, removed: Sequence[int], *, protect: bool):
    """Copy existing ACEs, removing only requested sandbox DENYs."""
    source = _Acl.from_address(acl)
    buf = ctypes.create_string_buffer(source.AclSize)
    _check(_initialize_acl(buf, len(buf), source.AclRevision))
    for address, header in _aces(acl):
        if any(_deny_matches(address, header, sid) for sid in removed):
            continue
        ace = ctypes.create_string_buffer(ctypes.string_at(address, header.AceSize))
        if protect:
            _AceHeader.from_buffer(ace).AceFlags &= ~_INHERITED_ACE
        _check(_add_ace(buf, source.AclRevision, 0xFFFFFFFF, ace, header.AceSize))
    return buf


def _update_dacl(path: Path, *, denies: Sequence[tuple[int, int, int]],
                 remove: Sequence[int] = (), protect: bool = False) -> None:
    with _dacl(path) as original, ExitStack() as stack:
        acl = original
        if original is not None and (protect or any(
            _deny_matches(address, header, sid)
            for address, header in _aces(original) for sid in remove
        )):
            filtered = _filter_acl(original, remove, protect=protect)
            acl = ctypes.addressof(filtered)
        entries = [_ExplicitAccess(mask, 3, flags, _Trustee(None, 0, 0, 0, sid))
                   for sid, mask, flags in denies if not _has_deny(acl, sid, mask, flags)]
        if acl is None and entries:
            # A NULL DACL permits everyone. Preserve that access apart from the new denies.
            everyone = _sid(stack, "S-1-1-0")
            entries.append(_ExplicitAccess(_FILE_ALL_ACCESS, 1, _INHERIT if path.is_dir() else 0,
                                           _Trustee(None, 0, 0, 0, everyone)))
        if entries:
            updated = _P()
            array = (_ExplicitAccess * len(entries))(*entries)
            _check_status(_set_entries(len(entries), array, acl, ctypes.byref(updated)))
            stack.callback(_local_free, updated)
            acl = updated.value
        if acl == original and not protect:
            return
        info = _DACL_SECURITY_INFORMATION
        if protect:
            info |= _PROTECTED_DACL_SECURITY_INFORMATION
        _check_status(_set_named_security(str(path), _SE_FILE_OBJECT, info, None, None, acl, None))


def deny_path_for_sandbox(
    path: Path, *, sid_str: str = GLOBAL_SANDBOX_SID,
    allow_traverse: bool = False, inherit: bool = True,
) -> None:
    _require_windows()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_symlink() or path.is_junction():
        raise ValueError(f"path must not be a reparse point: {path}")
    if path.is_dir():
        mask = _CONTAINER_DENY if allow_traverse else _FILE_ALL_ACCESS
        flags = _INHERIT if inherit else 0
    elif path.is_file():
        mask = _FILE_ALL_ACCESS
        flags = 0
    else:
        raise ValueError(f"path must be a file or directory: {path}")
    with ExitStack() as stack:
        sid = _sid(stack, sid_str)
        _update_dacl(path, denies=[(sid, mask, flags)])


def deny_directory_for_sandbox(
    path: Path, *, sid_str: str = GLOBAL_SANDBOX_SID,
    allow_traverse: bool = False, inherit: bool = True,
) -> None:
    _require_windows()
    path = Path(path)
    if not path.is_dir():
        raise NotADirectoryError(path)
    deny_path_for_sandbox(
        path, sid_str=sid_str, allow_traverse=allow_traverse, inherit=inherit,
    )


def deny_directory_writes_for_sandbox(
    path: Path, *, sid_str: str = GLOBAL_SANDBOX_SID,
) -> None:
    """Deny writes on a directory itself without inheriting into its children."""
    _require_windows()
    path = Path(path)
    if path.is_symlink() or path.is_junction():
        raise ValueError(f"path must not be a reparse point: {path}")
    if not path.is_dir():
        raise NotADirectoryError(path)
    with ExitStack() as stack:
        sid = _sid(stack, sid_str)
        # flags=0 keeps the mask off child tool directories and active run slots.
        _update_dacl(path, denies=[(sid, _DIR_WRITE_DENY, 0)])


def deny_tree_writes_for_sandbox(
    path: Path, *, sid_str: str = GLOBAL_SANDBOX_SID,
) -> None:
    """Deny writes on a directory and, by inheritance, everything below it.

    Reading and executing stay allowed (the agents' base interpreter).
    """
    _require_windows()
    path = Path(path)
    if path.is_symlink() or path.is_junction():
        raise ValueError(f"path must not be a reparse point: {path}")
    if not path.is_dir():
        raise NotADirectoryError(path)
    with ExitStack() as stack:
        sid = _sid(stack, sid_str)
        _update_dacl(path, denies=[(sid, _DIR_WRITE_DENY, _INHERIT)])


def ensure_slot_parent_acl(
    slot_parent_dir: Path, *, slot_idx: int, max_slots: int = MAX_SANDBOX_SLOTS,
) -> None:
    """Isolate one slot parent from sibling slots while allowing ancestor listing."""
    _require_windows()
    _validate_slots(max_slots, slot_idx)
    slot_parent_dir = Path(slot_parent_dir)
    slot_parent_dir.mkdir(parents=True, exist_ok=True)
    if slot_parent_dir.is_symlink() or slot_parent_dir.is_junction():
        raise ValueError(
            f"slot parent directory must not be a reparse point: {slot_parent_dir}"
        )
    with ExitStack() as stack:
        global_sid = _sid(stack, GLOBAL_SANDBOX_SID)
        own_sid = _sid(stack, slot_sid(slot_idx))
        other_sids = [_sid(stack, slot_sid(idx))
                      for idx in range(max_slots) if idx != slot_idx]
        denies = [(sid, _FILE_ALL_ACCESS, _INHERIT) for sid in other_sids]
        denies.append((global_sid, _DIR_WRITE_DENY, 0))
        # Update only this directory: existing revoked run directories inside
        # keep their own GLOBAL_SANDBOX_SID deny ACEs.
        _update_dacl(slot_parent_dir, denies=denies,
                     remove=[global_sid, own_sid], protect=True)


def get_windows_memory_commit_status() -> dict[str, Any]:
    """Return physical and commit memory status using GlobalMemoryStatusEx."""
    _require_windows()
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    _check(_global_memory_status_ex(ctypes.byref(status)))
    gib = 1024 ** 3
    total_phys = int(status.ullTotalPhys)
    avail_phys = int(status.ullAvailPhys)
    total_commit = int(status.ullTotalPageFile)
    avail_commit = int(status.ullAvailPageFile)
    used_commit = total_commit - avail_commit
    return {
        "total_phys_bytes": total_phys,
        "avail_phys_bytes": avail_phys,
        "total_commit_bytes": total_commit,
        "avail_commit_bytes": avail_commit,
        "used_commit_bytes": used_commit,
        "total_phys_gib": round(total_phys / gib, 3),
        "avail_phys_gib": round(avail_phys / gib, 3),
        "total_commit_gib": round(total_commit / gib, 3),
        "avail_commit_gib": round(avail_commit / gib, 3),
        "used_commit_gib": round(used_commit / gib, 3),
        "memory_load_pct": int(status.dwMemoryLoad),
        "commit_load_pct": round(used_commit / total_commit * 100.0, 2)
        if total_commit else 0.0,
    }


def prepare_isolated_slot_dir(
    target_dir: Path, *, slot_idx: int, max_slots: int = MAX_SANDBOX_SLOTS,
) -> None:
    _require_windows()
    slot_sid(slot_idx)
    _validate_slots(max_slots, slot_idx)
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    if target_dir.is_symlink() or target_dir.is_junction():
        raise ValueError(f"slot directory must not be a reparse point: {target_dir}")
    with ExitStack() as stack:
        remove = [_sid(stack, GLOBAL_SANDBOX_SID), _sid(stack, slot_sid(slot_idx))]
        others = [_sid(stack, slot_sid(idx)) for idx in range(max_slots) if idx != slot_idx]
        directory_denies = [(sid, _FILE_ALL_ACCESS, _INHERIT) for sid in others]
        file_denies = [(sid, _FILE_ALL_ACCESS, 0) for sid in others]
        _update_dacl(target_dir, denies=directory_denies, remove=remove, protect=True)
        # Update existing protected or explicitly denied descendants as well. Do
        # not follow junctions or symbolic links into other runs or host trees.
        for directory, subdirs, files in os.walk(target_dir):
            root = Path(directory)
            subdirs[:] = [name for name in subdirs
                          if not (root / name).is_symlink() and not (root / name).is_junction()]
            for name in subdirs:
                _update_dacl(root / name, denies=directory_denies, remove=remove)
            for name in files:
                path = root / name
                if not path.is_symlink():
                    _update_dacl(path, denies=file_denies, remove=remove)


def _owned_by_current_user(path: Path) -> bool:
    with ExitStack() as stack:
        token = _process_token(stack)
        user = _token_info(token, 1)  # TokenUser
        owner, descriptor = _P(), _P()
        _check_status(_get_named_security(str(path), _SE_FILE_OBJECT, _OWNER_SECURITY_INFORMATION,
                                          ctypes.byref(owner), None, None, None, ctypes.byref(descriptor)))
        stack.callback(_local_free, descriptor)
        return bool(_equal_sid(owner, _SidAndAttributes.from_buffer(user).Sid))


def ensure_experiment_sandbox_acls(
    exp_root: Path, *, extra_denied_roots: Sequence[Path] = (),
) -> dict[str, str]:
    _require_windows()
    exp_root = Path(exp_root)
    home = Path.home()
    tmp_root = exp_root / "tmp"
    containers = [tmp_root / name for name in ("lw", "ls", "live_work", "launch_scratch")]
    sensitive = [exp_root / name for name in (
        "runs", "tasks", "tasks_eval", "offline-recompute", "tmp/w16_failed_attempts", "blind_sandboxes",
    )] + [Path(path) for path in extra_denied_roots]
    personal = [home / name for name in (
        ".claude", ".codex", ".dsh", ".gemini", ".opencode",
        "Pictures", "Downloads", "Videos", "Music", "Documents",
        "Desktop", "OneDrive",
    )]
    protected = [
        exp_root / "pinned-harnesses", exp_root / "tools", exp_root / "caches",
        exp_root / "stage2_5/core", Path(__file__).resolve().parents[2], Path(r"D:\node.exe"),
    ]
    protected = [path.resolve() for path in protected]
    home = home.resolve()
    statuses: dict[str, str] = {}

    def apply_write_denied_root(path: Path, *, slot_idx: int | None = None) -> bool:
        try:
            path.mkdir(parents=True, exist_ok=True)
            if path.is_symlink() or path.is_junction():
                raise ValueError(f"deny root must not be a reparse point: {path}")
            if home.is_relative_to(path.resolve()):
                raise ValueError("path overlaps a required toolchain, repository, or home root")
            if slot_idx is None:
                deny_directory_writes_for_sandbox(path)
            else:
                ensure_slot_parent_acl(path, slot_idx=slot_idx)
        except (OSError, ValueError) as exc:
            statuses[str(path)] = f"error:{exc}"
            return False
        statuses[str(path)] = "applied"
        return True

    # exp_root and slots are write-denied only: the non-inheritable mask keeps
    # ancestor listing available to esbuild while blocking workspace escapes.
    if not apply_write_denied_root(exp_root):
        return statuses
    slots_root = exp_root / "slots"
    if not apply_write_denied_root(slots_root):
        return statuses
    for idx in range(MAX_SANDBOX_SLOTS):
        apply_write_denied_root(slots_root / f"s{idx}", slot_idx=idx)

    create_deny_roots = [tmp_root, *containers]
    for path in dict.fromkeys(create_deny_roots + sensitive + personal):
        try:
            resolved = path.resolve()
            if (any(resolved.is_relative_to(p) or p.is_relative_to(resolved) for p in protected)
                    or home.is_relative_to(resolved)):
                raise ValueError("path overlaps a required toolchain, repository, or home root")
            if path in create_deny_roots:
                path.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                statuses[str(path)] = "skipped_missing"
                continue
            if path.is_symlink() or path.is_junction():
                raise ValueError("deny root must not be a reparse point")
            if path in personal and not _owned_by_current_user(path):
                raise PermissionError("personal directory is owned by another user")
            deny_directory_for_sandbox(path, allow_traverse=path in containers)
            statuses[str(path)] = "applied"
        except (OSError, ValueError) as exc:
            statuses[str(path)] = f"error:{exc}"

    # Everything else under the experiment root that an agent process does
    # not need: data children of exp_root and stage2_5, the shared task assets
    # (each run reads a private copy from its scratch), and the judge-bearing
    # parts of every method repository. These may sit inside a protected root,
    # but must never contain one.
    data_paths: list[Path] = []
    inner_paths = [exp_root / "caches" / "task_assets"]
    if exp_root.is_dir():
        data_paths.extend(child for child in exp_root.iterdir()
                          if child.name.casefold() not in _RUNTIME_EXP_CHILDREN)
    stage25 = exp_root / "stage2_5"
    if stage25.is_dir():
        for child in stage25.iterdir():
            resolved_child = child.resolve()
            if (child / ".git").exists() or any(
                    p.is_relative_to(resolved_child) for p in protected):
                inner_paths.extend(child / name for name in _REPO_DENIED_CHILDREN)
            elif child.name.casefold() not in _RUNTIME_STAGE25_CHILDREN:
                data_paths.append(child)
    for path in dict.fromkeys(data_paths + inner_paths):
        if str(path) in statuses:
            continue
        try:
            if not path.exists():
                statuses[str(path)] = "skipped_missing"
                continue
            if path.is_symlink() or path.is_junction():
                raise ValueError("deny root must not be a reparse point")
            if path in inner_paths and path.is_file():
                # A worktree's .git is a pointer file; its history lives in
                # the main repository's .git directory, denied there.
                statuses[str(path)] = "skipped_file"
                continue
            resolved = path.resolve()
            if (any(p.is_relative_to(resolved) for p in protected)
                    or home.is_relative_to(resolved)
                    or (path in data_paths
                        and any(resolved.is_relative_to(p) for p in protected))):
                raise ValueError("path overlaps a required toolchain, repository, or home root")
            deny_path_for_sandbox(path)
            statuses[str(path)] = "applied"
        except (OSError, ValueError) as exc:
            statuses[str(path)] = f"error:{exc}"
    return statuses


def revoke_stale_slot_entries(
    slot_parent_dir: Path, *, keep: Sequence[Path] = (),
) -> list[str]:
    """Deny the sandbox every entry earlier leases left in a slot parent.

    A run that dies before its cleanup leaves its workspace and scratch
    without the revoke ACE, readable by the next run leased to the same slot.
    The caller holds the slot lease, so no other run uses this directory.
    Returns the names of entries that were still readable.
    """
    _require_windows()
    slot_parent_dir = Path(slot_parent_dir)
    if not slot_parent_dir.is_dir():
        return []
    keep_keys = {os.path.normcase(os.path.abspath(path)) for path in keep}
    revoked: list[str] = []
    with ExitStack() as stack:
        global_sid = _sid(stack, GLOBAL_SANDBOX_SID)
        for entry in sorted(slot_parent_dir.iterdir()):
            if os.path.normcase(os.path.abspath(entry)) in keep_keys:
                continue
            if entry.is_symlink() or entry.is_junction():
                continue
            is_dir = entry.is_dir()
            with _dacl(entry) as acl:
                if _has_deny(acl, global_sid, _FILE_ALL_ACCESS, _INHERIT if is_dir else 0):
                    continue
            deny_path_for_sandbox(entry)
            revoked.append(entry.name)
    return revoked


def _restricted_token(stack: ExitStack, slot_idx: int) -> int:
    token = _process_token(stack, 0x000B)  # TOKEN_QUERY | TOKEN_DUPLICATE | TOKEN_ASSIGN_PRIMARY
    user = _token_info(token, 1)
    logon = _token_info(token, 28)  # TokenLogonSid
    groups = _TokenGroups.from_buffer(logon)
    if not groups.GroupCount:
        raise RuntimeError("current token has no logon SID")
    sids = [_SidAndAttributes.from_buffer(user).Sid, groups.Groups[0].Sid]
    sids.extend(_sid(stack, text) for text in (
        "S-1-1-0", "S-1-5-32-545", "S-1-5-11", GLOBAL_SANDBOX_SID, slot_sid(slot_idx),
    ))
    restrictions = (_SidAndAttributes * len(sids))(*(_SidAndAttributes(sid, 0) for sid in sids))
    restricted = _P()
    # DISABLE_MAX_PRIVILEGE retains SeChangeNotifyPrivilege. Pinned DSH needs
    # it for Node's realpath calls. Inheritable DACL denies cover deep paths.
    _check(_create_restricted_token(token, 1, 0, None, 0, None,
                                    len(restrictions), restrictions, ctypes.byref(restricted)))
    stack.callback(_close_handle, restricted)
    return restricted.value


@dataclass
class SandboxedProcessResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    pid: int


class _PipeHandle:
    def __init__(self, handle: int):
        self.handle = handle

    def close(self) -> None:
        if self.handle:
            _close_handle(self.handle)
            self.handle = None


def _pipe(stack: ExitStack, *, parent_reads: bool) -> tuple[_PipeHandle, _PipeHandle]:
    read, write = _P(), _P()
    attrs = _SecurityAttributes(ctypes.sizeof(_SecurityAttributes), None, True)
    _check(_create_pipe(ctypes.byref(read), ctypes.byref(write), ctypes.byref(attrs), 0))
    reader, writer = _PipeHandle(read.value), _PipeHandle(write.value)
    stack.callback(reader.close)
    stack.callback(writer.close)
    parent, child = (reader, writer) if parent_reads else (writer, reader)
    _check(_set_handle_information(parent.handle, 1, 0))  # HANDLE_FLAG_INHERIT
    return parent, child


def _drain_pipe(pipe: _PipeHandle, output: bytearray, errors: list[OSError]) -> None:
    try:
        buf = ctypes.create_string_buffer(65536)
        count = w.DWORD()
        while _read_file(pipe.handle, buf, len(buf), ctypes.byref(count), None):
            if not count.value:
                break
            output.extend(buf.raw[:count.value])
        else:
            error = ctypes.get_last_error()
            if error not in (109, 232):  # ERROR_BROKEN_PIPE, ERROR_NO_DATA
                errors.append(ctypes.WinError(error))
    finally:
        pipe.close()


def _feed_pipe(pipe: _PipeHandle, data: bytes, errors: list[OSError]) -> None:
    try:
        count = w.DWORD()
        offset = 0
        while offset < len(data):
            chunk = data[offset:offset + 65536]
            if not _write_file(pipe.handle, chunk, len(chunk), ctypes.byref(count), None):
                error = ctypes.get_last_error()
                if error not in (109, 232):
                    errors.append(ctypes.WinError(error))
                break
            offset += count.value
    finally:
        pipe.close()


def _environment_block(env: Mapping[str, str] | None):
    if env is None:
        return None
    for key, value in env.items():
        if not key or "=" in key[1:] or "\0" in key or "\0" in value:
            raise ValueError("invalid Windows environment entry")
    text = "\0".join(f"{key}={value}" for key, value in sorted(env.items(), key=lambda item: item[0].upper()))
    return ctypes.create_unicode_buffer(text + "\0")  # ctypes adds the final NUL.


def _startup_info(stack: ExitStack, stdin: int, stdout: int, stderr: int, job: int):
    size = ctypes.c_size_t()
    _initialize_attributes(None, 2, 0, ctypes.byref(size))
    if not size.value:
        raise ctypes.WinError(ctypes.get_last_error())
    attrs = ctypes.create_string_buffer(size.value)
    _check(_initialize_attributes(attrs, 2, 0, ctypes.byref(size)))
    handles = (w.HANDLE * 3)(stdin, stdout, stderr)
    jobs = (w.HANDLE * 1)(job)

    # Keep both arrays alive until DeleteProcThreadAttributeList runs.
    def delete_attributes(attr_list, inherited_handles, job_handles):
        _delete_attributes(attr_list)

    stack.callback(delete_attributes, attrs, handles, jobs)
    # HANDLE_LIST limits inheritance to these pipes. JOB_LIST assigns the job
    # during creation so a dying launcher cannot leave an unassigned child.
    _check(_update_attribute(attrs, 0, 0x00020002, handles, ctypes.sizeof(handles), None, None))
    _check(_update_attribute(attrs, 0, 0x0002000D, jobs, ctypes.sizeof(jobs), None, None))
    info = _StartupInfoEx()
    info.StartupInfo.cb = ctypes.sizeof(info)
    info.StartupInfo.dwFlags = 0x100  # STARTF_USESTDHANDLES
    info.StartupInfo.hStdInput = stdin
    info.StartupInfo.hStdOutput = stdout
    info.StartupInfo.hStdError = stderr
    info.lpAttributeList = ctypes.addressof(attrs)
    return info


def run_subprocess_sandboxed(
    argv: Sequence[str], *, stdin_text: str | None = None, env: Mapping[str, str] | None = None,
    cwd: Path | str | None = None, timeout_s: float = 300.0, slot_idx: int = 0,
) -> SandboxedProcessResult:
    _require_windows()
    slot_sid(slot_idx)
    if not argv:
        raise ValueError("argv must not be empty")
    if timeout_s != float("inf") and not 0 <= timeout_s < 0xFFFFFFFF / 1000:
        raise ValueError("timeout_s is outside the Win32 wait range")
    wait_ms = 0xFFFFFFFF if timeout_s == float("inf") else int(timeout_s * 1000)  # INFINITE
    command = ctypes.create_unicode_buffer(subprocess.list2cmdline(list(argv)))
    environment = _environment_block(env)
    input_bytes = (stdin_text or "").encode("utf-8")
    search_path = next((value for key, value in (env or {}).items() if key.upper() == "PATH"), None)
    executable = shutil.which(argv[0], path=search_path)
    if executable is None and cwd is not None:
        executable = shutil.which(str(Path(cwd).absolute() / argv[0]))
    if executable is not None:
        executable = os.path.abspath(executable)
    stdout, stderr = bytearray(), bytearray()
    errors: list[OSError] = []
    with ExitStack() as stack:
        token = _restricted_token(stack, slot_idx)
        job = _create_job(None, None)
        _check(job)
        stack.callback(_close_handle, job)
        limits = _ExtendedLimitInformation()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        _check(_set_job_information(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)))
        stdin_parent, stdin_child = _pipe(stack, parent_reads=False)
        stdout_parent, stdout_child = _pipe(stack, parent_reads=True)
        stderr_parent, stderr_child = _pipe(stack, parent_reads=True)
        startup = _startup_info(stack, stdin_child.handle, stdout_child.handle, stderr_child.handle, job)
        proc = _ProcessInformation()
        # CREATE_UNICODE_ENVIRONMENT | CREATE_NO_WINDOW | CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT
        flags = 0x00000400 | 0x08000000 | 0x00000004 | 0x00080000
        _check(_create_process_as_user(token, executable, command, None, None, True, flags,
                                       environment, os.fspath(cwd) if cwd is not None else None,
                                       ctypes.byref(startup), ctypes.byref(proc)))
        stack.callback(_close_handle, proc.hProcess)
        stack.callback(_close_handle, proc.hThread)
        stdin_child.close()
        stdout_child.close()
        stderr_child.close()
        threads = [
            threading.Thread(target=_drain_pipe, args=(stdout_parent, stdout, errors), daemon=True),
            threading.Thread(target=_drain_pipe, args=(stderr_parent, stderr, errors), daemon=True),
            threading.Thread(target=_feed_pipe, args=(stdin_parent, input_bytes, errors), daemon=True),
        ]
        started = []
        try:
            for thread in threads:
                thread.start()
                started.append(thread)
            if _resume_thread(proc.hThread) == 0xFFFFFFFF:
                raise ctypes.WinError(ctypes.get_last_error())
            wait = _wait(proc.hProcess, wait_ms)
            timed_out = wait == 258  # WAIT_TIMEOUT
            if wait not in (0, 258):
                raise ctypes.WinError(ctypes.get_last_error())
            exit_code = w.DWORD()
            if not timed_out:
                _check(_get_exit_code(proc.hProcess, ctypes.byref(exit_code)))
        finally:
            # Terminate descendants before waiting for EOF on their inherited pipes.
            _terminate_job(job, 1)
            _wait(proc.hProcess, 5000)
            for thread in started:
                thread.join(timeout=3)
        if any(thread.is_alive() for thread in started):
            raise RuntimeError("sandbox pipes did not close after terminating the process tree")
        if errors and not timed_out:
            raise errors[0]
    return SandboxedProcessResult(-1 if timed_out else exit_code.value,
                                  stdout.decode("utf-8", errors="replace"),
                                  stderr.decode("utf-8", errors="replace"), timed_out, proc.dwProcessId)


def verify_sandbox_isolation(work_root: Path, *, slot_idx: int = 0) -> dict[str, Any]:
    """Run a local filesystem probe using the same restricted token as a live run."""
    _require_windows()
    slot_sid(slot_idx)
    sibling_idx = (slot_idx + 1) % MAX_SANDBOX_SLOTS
    work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sbx-verify-", dir=work_root) as temporary:
        root = Path(temporary)
        slots_root = root / "slots"
        slots_root.mkdir()
        deny_directory_writes_for_sandbox(slots_root)
        own_parent = slots_root / f"s{slot_idx}"
        sibling_parent = slots_root / f"s{sibling_idx}"
        ensure_slot_parent_acl(own_parent, slot_idx=slot_idx)
        ensure_slot_parent_acl(sibling_parent, slot_idx=sibling_idx)
        own_run = own_parent / "run_own"
        sibling_run = sibling_parent / "run_sib"
        own = own_run / "w"
        sibling = sibling_run / "w"
        own.mkdir(parents=True)
        sibling.mkdir(parents=True)
        prepare_isolated_slot_dir(own_run, slot_idx=slot_idx)
        prepare_isolated_slot_dir(sibling_run, slot_idx=sibling_idx)
        forbidden = root / "forbidden"
        forbidden.mkdir()
        for path in (own, sibling, forbidden):
            (path / "secret.txt").write_text("probe", encoding="utf-8")
        deny_directory_for_sandbox(forbidden)
        junction = own / "junction"
        subprocess.run(["cmd.exe", "/c", "mklink", "/J", str(junction), str(sibling)],
                       check=True, capture_output=True)
        try:
            script = f"""
import errno, json, os
from pathlib import Path

def check(action, denied=False):
    try:
        action()
    except OSError as exc:
        # CRT file reads report EACCES without a Win32 code. os.listdir uses
        # Win32 directly and reports the original error.
        return denied and (exc.winerror == 5 or (exc.winerror is None and exc.errno == errno.EACCES))
    return not denied

def allowed_all(actions):
    return all(check(action) for action in actions)

def denied_all(actions):
    return all(check(action, True) for action in actions)

own_parent = {str(own_parent)!r}
slots_root = {str(slots_root)!r}
sibling_parent = {str(sibling_parent)!r}
forbidden = {str(forbidden)!r}
print(json.dumps({{
    'own_read': check(lambda: Path('secret.txt').read_text()),
    'own_write': check(lambda: Path('written.txt').write_text('ok')),
    'sibling_read': check(lambda: Path({str(sibling / 'secret.txt')!r}).read_text(), True),
    'forbidden_read': check(lambda: Path({str(forbidden / 'secret.txt')!r}).read_text(), True),
    'junction_read': check(lambda: Path('junction/secret.txt').read_text(), True),
    'ancestor_list_allowed': allowed_all([
        lambda: os.listdir(own_parent),
        lambda: os.listdir(slots_root),
    ]),
    'ancestor_write_denied': denied_all([
        lambda: Path(own_parent, 'probe.txt').write_text('x'),
        lambda: Path(slots_root, 'probe.txt').write_text('x'),
    ]),
    'sibling_list_denied': check(lambda: os.listdir(sibling_parent), True),
    'forbidden_write_denied': check(lambda: Path(forbidden, 'probe.txt').write_text('x'), True),
}}))
"""
            result = run_subprocess_sandboxed([sys.executable, "-c", script], cwd=own, slot_idx=slot_idx)
            if result.returncode != 0:
                return {"ok": False, "checks": {}, "error": result.stderr}
            checks = json.loads(result.stdout)
            return {"ok": all(checks.values()), "checks": checks}
        finally:
            junction.rmdir()
