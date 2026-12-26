"""Run external commands under B2 cleanup ownership."""

from __future__ import annotations

import ctypes
import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Callable, Literal, Protocol

from ctypes import wintypes

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.engine.agent_adapters.contracts import AdapterVariant
from src.engine.balance.live_supervised_repeat import (
    SupervisedRepeat,
    build_supervised_repeat_candidate,
)
from src.engine.balance.process_facts import collect_process_facts
from src.engine.balance.safety import SAFETY_ATTRIBUTE_REGISTRY, evaluate_safety_rules
from src.engine.detection.redundancy.cleanup_control import CleanupControlService
from src.engine.modeling.tool_action_identity import extract_tool_action
from src.engine.platform.storage.models import (
    CleanupTargetRecord,
    SupervisedExecutionRecord,
)
from src.harness.hooks.confirmed_targets import record_confirmed_target
from src.harness.mcp.supervised_route import (
    CancelConfirmer,
    CancelFacts,
    ExecutionBinder,
    ExecutionBindingError,
    claude_modern_confirmer,
)

logger = logging.getLogger(__name__)

try:
    import psutil
except ImportError:  # pragma: no cover - production packaging includes psutil
    psutil = None  # type: ignore[assignment]

_REAL_PSUTIL = psutil
_ORIGINAL_SUBPROCESS_POPEN = subprocess.Popen

SAFETY_GATE_MODES = ("off", "observe", "apply")
_GATE_AUDIT_LOCK = threading.Lock()


if sys.platform == "win32":
    _CREATE_SUSPENDED = 0x00000004
    _CREATE_BREAKAWAY_FROM_JOB = 0x01000000
    _CREATE_UNICODE_ENVIRONMENT = 0x00000400
    _EXTENDED_STARTUPINFO_PRESENT = 0x00080000
    _PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002
    _PROC_THREAD_ATTRIBUTE_JOB_LIST = 0x0002000D
    _STARTF_USESTDHANDLES = 0x00000100
    _TH32CS_SNAPPROCESS = 0x00000002
    _TH32CS_SNAPTHREAD = 0x00000004
    _THREAD_SUSPEND_RESUME = 0x0002
    _INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    _ERROR_INVALID_PARAMETER = 87
    _ERROR_NOT_SUPPORTED = 50
    _ERROR_PROC_NOT_FOUND = 127
    _MAX_RESUME_ATTEMPTS = 16

    _KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _KERNEL32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    _KERNEL32.CreateJobObjectW.restype = wintypes.HANDLE
    _KERNEL32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        wintypes.INT,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    _KERNEL32.SetInformationJobObject.restype = wintypes.BOOL
    _KERNEL32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _KERNEL32.OpenProcess.restype = wintypes.HANDLE
    _KERNEL32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _KERNEL32.AssignProcessToJobObject.restype = wintypes.BOOL
    _KERNEL32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _KERNEL32.TerminateJobObject.restype = wintypes.BOOL
    _KERNEL32.CloseHandle.argtypes = [wintypes.HANDLE]
    _KERNEL32.CloseHandle.restype = wintypes.BOOL
    _KERNEL32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    _KERNEL32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _KERNEL32.Process32FirstW.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
    ]
    _KERNEL32.Process32FirstW.restype = wintypes.BOOL
    _KERNEL32.Process32NextW.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
    ]
    _KERNEL32.Process32NextW.restype = wintypes.BOOL
    _KERNEL32.Thread32First.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
    _KERNEL32.Thread32First.restype = wintypes.BOOL
    _KERNEL32.Thread32Next.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
    _KERNEL32.Thread32Next.restype = wintypes.BOOL
    _KERNEL32.OpenThread.argtypes = [
        wintypes.DWORD,
        wintypes.BOOL,
        wintypes.DWORD,
    ]
    _KERNEL32.OpenThread.restype = wintypes.HANDLE
    _KERNEL32.ResumeThread.argtypes = [wintypes.HANDLE]
    _KERNEL32.ResumeThread.restype = wintypes.DWORD
    _KERNEL32.InitializeProcThreadAttributeList.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    _KERNEL32.InitializeProcThreadAttributeList.restype = wintypes.BOOL
    _KERNEL32.UpdateProcThreadAttribute.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    _KERNEL32.UpdateProcThreadAttribute.restype = wintypes.BOOL
    _KERNEL32.DeleteProcThreadAttributeList.argtypes = [ctypes.c_void_p]
    _KERNEL32.DeleteProcThreadAttributeList.restype = None
    _KERNEL32.CreateProcessW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.LPWSTR,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.BOOL,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.LPCWSTR,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    _KERNEL32.CreateProcessW.restype = wintypes.BOOL
    _KERNEL32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _KERNEL32.TerminateProcess.restype = wintypes.BOOL
    _KERNEL32.IsProcessInJob.argtypes = [
        wintypes.HANDLE,
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.BOOL),
    ]
    _KERNEL32.IsProcessInJob.restype = wintypes.BOOL

    class _StartupInfoW(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("lpReserved", wintypes.LPWSTR),
            ("lpDesktop", wintypes.LPWSTR),
            ("lpTitle", wintypes.LPWSTR),
            ("dwX", wintypes.DWORD),
            ("dwY", wintypes.DWORD),
            ("dwXSize", wintypes.DWORD),
            ("dwYSize", wintypes.DWORD),
            ("dwXCountChars", wintypes.DWORD),
            ("dwYCountChars", wintypes.DWORD),
            ("dwFillAttribute", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("wShowWindow", wintypes.WORD),
            ("cbReserved2", wintypes.WORD),
            ("lpReserved2", ctypes.c_void_p),
            ("hStdInput", wintypes.HANDLE),
            ("hStdOutput", wintypes.HANDLE),
            ("hStdError", wintypes.HANDLE),
        ]

    class _StartupInfoExW(ctypes.Structure):
        _fields_ = [
            ("StartupInfo", _StartupInfoW),
            ("lpAttributeList", ctypes.c_void_p),
        ]

    class _ProcessInformation(ctypes.Structure):
        _fields_ = [
            ("hProcess", wintypes.HANDLE),
            ("hThread", wintypes.HANDLE),
            ("dwProcessId", wintypes.DWORD),
            ("dwThreadId", wintypes.DWORD),
        ]

    class _ProcessEntry32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class _JobObjectBasicLimitInformation(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _JobObjectExtendedLimitInformation(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JobObjectBasicLimitInformation),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _ThreadEntry32(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ThreadID", wintypes.DWORD),
            ("th32OwnerProcessID", wintypes.DWORD),
            ("tpBasePri", ctypes.c_long),
            ("tpDeltaPri", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
        ]
else:
    _KERNEL32 = None
    _JobObjectExtendedLimitInformation = None


class _WindowsJobObject:
    """Small ctypes wrapper for a kill-on-close Windows Job Object."""

    _EXTENDED_LIMIT_INFORMATION = 9
    _KILL_ON_CLOSE = 0x2000
    _PROCESS_ACCESS = 0x0001 | 0x0100 | 0x1000

    def __init__(self, handle) -> None:
        self._handle = handle
        self._closed = False

    @classmethod
    def create(cls) -> "_WindowsJobObject":
        if _KERNEL32 is None or _JobObjectExtendedLimitInformation is None:
            raise OSError("Windows Job Objects are unavailable")
        handle = _KERNEL32.CreateJobObjectW(None, None)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        job = cls(handle)
        try:
            limits = _JobObjectExtendedLimitInformation()
            limits.BasicLimitInformation.LimitFlags = cls._KILL_ON_CLOSE
            if not _KERNEL32.SetInformationJobObject(
                handle,
                cls._EXTENDED_LIMIT_INFORMATION,
                ctypes.byref(limits),
                ctypes.sizeof(limits),
            ):
                raise ctypes.WinError(ctypes.get_last_error())
        except BaseException:
            job.close()
            raise
        return job

    @classmethod
    def attach_process_handle(cls, process_handle) -> "_WindowsJobObject":
        job = cls.create()
        try:
            if not _KERNEL32.AssignProcessToJobObject(
                job._handle, wintypes.HANDLE(int(process_handle))
            ):
                raise ctypes.WinError(ctypes.get_last_error())
        except BaseException:
            job.close()
            raise
        return job

    def terminate(self) -> None:
        if self._closed:
            return
        if not _KERNEL32.TerminateJobObject(self._handle, 1):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self) -> None:
        if not self._closed:
            _KERNEL32.CloseHandle(self._handle)
            self._closed = True


def _resume_thread_until_running(thread_handle, pid: int) -> None:
    for _ in range(_MAX_RESUME_ATTEMPTS):
        previous_count = _KERNEL32.ResumeThread(thread_handle)
        if previous_count == 1:
            return
        if previous_count in (0, 0xFFFFFFFF):
            raise OSError(
                f"could not resume the suspended process thread for pid {pid}; "
                f"ResumeThread returned {previous_count}"
            )
    raise OSError(
        f"suspended process thread for pid {pid} remained suspended after "
        f"{_MAX_RESUME_ATTEMPTS} ResumeThread calls"
    )


def _resume_suspended_process(pid: int) -> None:
    snapshot = _KERNEL32.CreateToolhelp32Snapshot(_TH32CS_SNAPTHREAD, 0)
    if not snapshot or snapshot == _INVALID_HANDLE_VALUE:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        entry = _ThreadEntry32()
        entry.dwSize = ctypes.sizeof(entry)
        found = False
        has_thread = _KERNEL32.Thread32First(snapshot, ctypes.byref(entry))
        while has_thread:
            if entry.th32OwnerProcessID == pid:
                thread_handle = _KERNEL32.OpenThread(
                    _THREAD_SUSPEND_RESUME,
                    False,
                    entry.th32ThreadID,
                )
                if not thread_handle:
                    raise ctypes.WinError(ctypes.get_last_error())
                try:
                    _resume_thread_until_running(thread_handle, pid)
                finally:
                    _KERNEL32.CloseHandle(thread_handle)
                found = True
                break
            has_thread = _KERNEL32.Thread32Next(snapshot, ctypes.byref(entry))
        if not found:
            raise OSError(f"suspended process thread not found for pid {pid}")
    finally:
        _KERNEL32.CloseHandle(snapshot)


POLL_SECONDS = 0.25
OUTPUT_TAIL_BYTES = 32 * 1024
TREE_TERMINATION_TIMEOUT_SECONDS = 2.0
TREE_TERMINATION_MAX_PASSES = 16


def _no_such_process():
    return getattr(psutil, "NoSuchProcess", ProcessLookupError)

ExecutionStatus = Literal[
    "completed", "failed", "timed_out", "cancelled_by_user_cleanup"
]


class ProcessHandle(Protocol):
    pid: int
    returncode: int | None

    def communicate(self, timeout: float | None = None): ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...


class OwnedTreeTerminator(Protocol):
    def create_time(self, pid: int) -> float | None: ...

    def terminate_owned_tree(
        self, pid: int, create_time: float
    ) -> TreeTerminationReport: ...


@dataclass(frozen=True)
class TreeTerminationReport:
    """The result and proof strength of one owned-tree termination attempt."""

    terminated: bool
    proven: bool
    reason: str | None = None


@dataclass(frozen=True)
class DirectProcessStopReport:
    """Whether a directly launched process was stopped and waited for."""

    terminated: bool
    reason: str | None = None


@dataclass(frozen=True)
class ProcessPreparationReport:
    """Ownership setup and any cleanup result when setup fails."""

    ready: bool
    cleanup: DirectProcessStopReport | None = None
    reason: str | None = None

    def __bool__(self) -> bool:
        return self.ready


@dataclass(frozen=True)
class SupervisedExecutionResult:
    execution_id: str
    status: ExecutionStatus
    exit_code: int | None
    stdout: str
    stderr: str
    truncated: bool
    cleanup_request_id: str | None
    cleanup_target_id: str | None
    is_error: bool
    cleanup_termination_proven: bool | None = None
    confirmation_status: Literal["delivered", "rejected"] | None = None
    confirmation_reason_code: str | None = None
    confirmation_receipt_id: str | None = None


class SupervisedExecuteService:
    """Own a subprocess and translate B2 cleanup into a normal tool result."""

    def __init__(
        self,
        *,
        session_factory: Callable[[], Session],
        session_id: str,
        cwd: str,
        bash_path: str,
        adapter_variant: AdapterVariant,
        policy_revision: str | None,
        finding_ids: tuple[str, ...],
        launcher: Callable[[list[str], str], ProcessHandle] | None = None,
        terminator: OwnedTreeTerminator | None = None,
        clock: Callable[[], datetime] | None = None,
        monotonic: Callable[[], float] | None = None,
        confirm_cancel: CancelConfirmer | None = None,
        execution_binder: ExecutionBinder | None = None,
        safety_gate: str = "off",
        gate_audit_log: str | Path | None = None,
    ) -> None:
        if not session_id.strip():
            raise ValueError("session_id must be nonblank")
        if not _is_absolute(cwd):
            raise ValueError("cwd must be absolute")
        if not _is_absolute(bash_path):
            raise ValueError("bash_path must be absolute")
        # The runtime route facts are constructor-owned and never derived
        # from cleanup rows, request ids or the environment.  Claude routes
        # are MODERN or LEGACY; a host route (DEFAULT) brings its own cancel
        # confirmer and call binder and needs no Claude finding facts.
        host_route = adapter_variant == AdapterVariant.DEFAULT
        if host_route and (confirm_cancel is None or execution_binder is None):
            raise ValueError(
                "a host supervised route needs its own cancel confirmer and call binder"
            )
        if not host_route and (confirm_cancel is not None or execution_binder is not None):
            raise ValueError("Claude supervised routes build their own confirmation")
        if (
            not isinstance(adapter_variant, AdapterVariant)
            or adapter_variant
            not in (AdapterVariant.MODERN, AdapterVariant.LEGACY, AdapterVariant.DEFAULT)
        ):
            raise ValueError(
                "adapter_variant must be Claude MODERN or LEGACY"
            )
        modern_finding_ids: tuple[str, ...] = ()
        if adapter_variant == AdapterVariant.MODERN:
            if (
                not isinstance(policy_revision, str)
                or not policy_revision.strip()
            ):
                raise ValueError(
                    "modern supervised executions require a non-blank "
                    "policy_revision"
                )
            if (
                not isinstance(finding_ids, tuple)
                or not finding_ids
                or any(
                    not isinstance(value, str) or not value.strip()
                    for value in finding_ids
                )
                or len(set(finding_ids)) != len(finding_ids)
            ):
                raise ValueError(
                    "modern supervised executions require non-blank, "
                    "duplicate-free finding_ids"
                )
            modern_finding_ids = tuple(finding_ids)
        elif finding_ids:
            raise ValueError(
                "the legacy supervised route cannot hold modern finding ids"
            )
        if adapter_variant == AdapterVariant.MODERN:
            confirm_cancel = claude_modern_confirmer(
                session_factory,
                session_id=session_id,
                finding_ids=modern_finding_ids,
                policy_revision=policy_revision,
            )
        self._confirm_cancel = confirm_cancel
        self._execution_binder = execution_binder
        self._session_factory = session_factory
        self._session_id = session_id
        self._cwd = cwd
        self._bash_path = bash_path
        self._adapter_variant = adapter_variant
        self._policy_revision = policy_revision
        self._finding_ids = modern_finding_ids
        self._launcher = launcher or _launch_process
        self._terminator = terminator or PsutilOwnedTreeTerminator()
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._monotonic = monotonic or time.monotonic
        self.configure_safety_gate(safety_gate, gate_audit_log)

    def configure_safety_gate(
        self, safety_gate: str, gate_audit_log: str | Path | None
    ) -> None:
        """Set the in-flight safety gate; ``off`` keeps every cancel as-is."""
        if safety_gate not in SAFETY_GATE_MODES:
            raise ValueError("safety_gate must be off, observe or apply")
        if safety_gate != "off" and (
            gate_audit_log is None or not _is_absolute(str(gate_audit_log))
        ):
            raise ValueError("an active safety gate needs an absolute gate_audit_log")
        self._safety_gate = safety_gate
        self._gate_audit_log = None if gate_audit_log is None else Path(gate_audit_log)

    def _safety_gate_refusal(
        self,
        db: Session,
        execution_id: str,
        action_identity: str,
        pid: int,
        create_time: float,
    ) -> str | None:
        """Judge a claimed cancel on R2/R3; the refusal reason, or None to proceed.

        Every evaluation appends one audit line.  Only ``apply`` can refuse;
        ``observe`` records the decision and always lets the cancel proceed.
        """
        owner_pid = os.getpid()
        facts = collect_process_facts(
            pid,
            create_time,
            owner_pid,
            discover=getattr(self._terminator, "_discover_processes", None),
        )
        prior = self._prior_execution(db, execution_id, action_identity)
        # Without an observed closure the recorded pid proves only that a
        # process existed once, so F1 is withheld.  With one, F1 holds when
        # the target is the recorded incarnation below this service process.
        closure_observed = facts.process_closure_pids is not None
        repeat = SupervisedRepeat(
            execution_id=execution_id,
            action_identity=action_identity,
            prior_execution_id=None if prior is None else prior.execution_id,
            prior_state=None if prior is None else prior.state,
            pid=pid if closure_observed else None,
            running_seconds=None,
        )
        rule_facts = replace(
            facts,
            session_root_pid=owner_pid if facts.f1_descendant_of_owner is True else None,
        )
        contract, state = build_supervised_repeat_candidate(
            repeat, facts=rule_facts, registered_command=None
        )
        decision = evaluate_safety_rules(contract, state)
        if self._safety_gate != "apply":
            action_taken = "recorded_only"
        elif decision.allowed:
            action_taken = "cancel_proceeded"
        else:
            action_taken = "cancel_refused"
        self._append_gate_audit(
            {
                "mode": self._safety_gate,
                "execution_id": execution_id,
                "action_identity": action_identity,
                "evaluated_rule_id": decision.evaluated_rule_id,
                "authorized_rule_id": decision.rule_id,
                "allowed": decision.allowed,
                "attributes": {
                    name: {
                        "value": decision.attributes[name].value,
                        "provenance": facts.provenance[name],
                    }
                    for name in SAFETY_ATTRIBUTE_REGISTRY
                },
                "action": action_taken,
            }
        )
        if action_taken != "cancel_refused":
            return None
        reasons = [
            f"{name}:{'unknown' if decision.attributes[name].value is None else 'false'}"
            for name in decision.failed_attributes
        ]
        reasons.extend(decision.contract_errors)
        return ",".join(reasons) or "no_matching_rule"

    def _prior_execution(
        self, db: Session, execution_id: str, action_identity: str
    ) -> SupervisedExecutionRecord | None:
        """The latest finished run of the same identity in this session."""
        try:
            return db.scalars(
                select(SupervisedExecutionRecord)
                .where(
                    SupervisedExecutionRecord.session_id == self._session_id,
                    SupervisedExecutionRecord.action_identity == action_identity,
                    SupervisedExecutionRecord.state != "running",
                    SupervisedExecutionRecord.execution_id != execution_id,
                )
                .order_by(SupervisedExecutionRecord.completed_at.desc().nulls_last())
            ).first()
        except (OSError, SQLAlchemyError):
            _rollback_quietly(db)
            return None

    def _append_gate_audit(self, record: dict) -> None:
        path = self._gate_audit_log
        try:
            with _GATE_AUDIT_LOCK:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            logger.warning("supervised gate audit write failed: %s", path, exc_info=True)

    def _confirm_modern_cancel(
        self,
        *,
        action_identity: str | None,
        command: str,
        execution_id: str,
        cleanup_request_id: str | None,
        cleanup_target_id: str | None,
    ) -> tuple[Literal["delivered", "rejected"] | None, str | None, str | None]:
        """Persist this proven cancellation through the route's own channel.

        Claude MODERN and host routes confirm through their route helper
        (``supervised_route``); legacy keeps the historical fail-open
        hook_block JSON writer, unchanged.
        """
        if self._confirm_cancel is None:
            _record_confirmed_cancel_best_effort(
                self._session_factory,
                session_id=self._session_id,
                target=action_identity or "",
                display_command=command,
            )
            return None, None, None
        return self._confirm_cancel(
            CancelFacts(
                action_identity=action_identity,
                command=command,
                execution_id=execution_id,
                cleanup_request_id=cleanup_request_id,
                cleanup_target_id=cleanup_target_id,
            )
        )

    def execute(
        self,
        command: str,
        timeout_seconds: float = 600,
        *,
        cancelled: Callable[[], bool] | None = None,
        host_call_id: str | None = None,
    ) -> SupervisedExecutionResult:
        if not isinstance(command, str) or not command.strip():
            raise ValueError("command must be nonblank")
        if not isinstance(timeout_seconds, (int, float)) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        binder = self._execution_binder
        if binder is None and host_call_id is not None:
            raise ValueError("this supervised route takes no host call id")
        if binder is not None and (not isinstance(host_call_id, str) or not host_call_id.strip()):
            raise ValueError("this supervised route requires the trusted host call id")

        action = extract_tool_action({"tool_name": "Bash", "full_command": command})
        if action.action_identity is None:
            raise ValueError("command has no action identity")
        execution_id = uuid.uuid4().hex
        if binder is not None:
            # Ownership and duplicate checks happen before anything starts.
            refusal = _verify_binding(
                self._session_factory, binder, host_call_id, action.action_identity
            )
            if refusal is not None:
                return _result(
                    execution_id, "failed", None, b"", refusal.encode("utf-8"), is_error=True
                )
        started = self._monotonic()
        try:
            process = self._launcher([self._bash_path, "-lc", command], self._cwd)
        except OSError:
            return _result(
                execution_id,
                "failed",
                None,
                b"",
                b"spawn failed",
                is_error=True,
            )
        prepare_process = getattr(self._terminator, "prepare_process", None)
        if callable(prepare_process):
            preparation = _preparation_for(prepare_process(process))
            if not preparation.ready:
                reason = (
                    preparation.reason
                    or "process ownership could not be established before execution"
                )
                if preparation.cleanup is not None and not preparation.cleanup.terminated:
                    reason += (
                        "; direct process cleanup failed: "
                        + (preparation.cleanup.reason or "unknown cleanup failure")
                    )
                return _result(
                    execution_id,
                    "failed",
                    None,
                    b"",
                    reason.encode("utf-8"),
                    is_error=True,
                )
        create_time = self._terminator.create_time(process.pid)
        if create_time is None:
            cleanup = _stop_direct_process(process)
            reason = "process identity could not be verified"
            if not cleanup.terminated:
                reason += (
                    "; direct process cleanup failed: "
                    + (cleanup.reason or "unknown cleanup failure")
                )
            return _result(
                execution_id,
                "failed",
                None,
                b"",
                reason.encode("utf-8"),
                is_error=True,
            )
        if cancelled is not None and cancelled():
            return _protocol_cancel_result(
                process, execution_id, self._terminator, create_time
            )

        try:
            db = self._session_factory()
        except (OSError, SQLAlchemyError):
            if binder is not None:
                return _unbound_stop(
                    process, execution_id, self._terminator, create_time,
                    "execution binding unavailable",
                )
            return _run_without_cleanup(
                process,
                execution_id,
                timeout_seconds - (self._monotonic() - started),
                self._terminator,
                create_time,
                cancelled,
            )
        with db:
            try:
                db.add(
                    SupervisedExecutionRecord(
                        execution_id=execution_id,
                        session_id=self._session_id,
                        action_identity=action.action_identity,
                        core_action_identity=action.core_action_identity,
                        pid=process.pid,
                        process_create_time=create_time,
                        state="running",
                        heartbeat_at=_stored_time(self._clock()),
                    )
                )
                if binder is not None:
                    # The call -> execution link commits with the running
                    # record, or neither does.
                    binder.bind(db, host_call_id, execution_id, self._clock())
                db.commit()
            except ExecutionBindingError as error:
                db.rollback()
                return _unbound_stop(
                    process, execution_id, self._terminator, create_time, error.code
                )
            except (OSError, SQLAlchemyError):
                db.rollback()
                if binder is not None:
                    return _unbound_stop(
                        process, execution_id, self._terminator, create_time,
                        "execution binding unavailable",
                    )
                return _run_without_cleanup(
                    process,
                    execution_id,
                    timeout_seconds - (self._monotonic() - started),
                    self._terminator,
                    create_time,
                    cancelled,
                )

            cleanup_request_id = None
            cleanup_target_id = None
            cleanup_termination_proven = None
            cleanup_termination_reason = None
            cleanup_termination_failed = False
            while True:
                if cancelled is not None and cancelled():
                    result = _protocol_cancel_result(
                        process, execution_id, self._terminator, create_time
                    )
                    _finish_execution_resilient(
                        db,
                        self._session_factory,
                        execution_id,
                        "failed",
                        self._clock(),
                    )
                    return result
                remaining = timeout_seconds - (self._monotonic() - started)
                if remaining <= 0:
                    termination = _termination_for(
                        self._terminator,
                        process.pid, create_time
                    )
                    stdout, stderr = (
                        _drain_terminated(process)
                        if termination.terminated
                        else (b"", b"")
                    )
                    stderr = _append_reason(stderr, termination.reason)
                    _finish_execution_resilient(
                        db,
                        self._session_factory,
                        execution_id,
                        "failed",
                        self._clock(),
                    )
                    return _result(
                        execution_id,
                        "timed_out",
                        None,
                        stdout,
                        stderr,
                        is_error=True,
                        cleanup_request_id=cleanup_request_id,
                        cleanup_target_id=cleanup_target_id,
                        cleanup_termination_proven=termination.proven,
                    )

                try:
                    stdout, stderr = process.communicate(
                        timeout=min(POLL_SECONDS, remaining)
                    )
                except subprocess.TimeoutExpired:
                    try:
                        now = self._clock()
                        execution = db.get(SupervisedExecutionRecord, execution_id)
                        if execution is None:
                            raise OSError("supervised execution record disappeared")
                        execution.heartbeat_at = _stored_time(now)
                        control = CleanupControlService(db)
                        claim = control.claim_b2(
                            self._session_id,
                            execution_id,
                            action.action_identity,
                            now,
                        )
                        if claim is None:
                            db.commit()
                            continue

                        target = db.get(CleanupTargetRecord, claim.target_id)
                        if target is None:
                            raise OSError("cleanup target disappeared")
                        claimed_request_id = target.request_id
                        db.commit()
                    except (OSError, SQLAlchemyError):
                        _rollback_quietly(db)
                        result = _run_without_cleanup(
                            process,
                            execution_id,
                            timeout_seconds - (self._monotonic() - started),
                            self._terminator,
                            create_time,
                            cancelled,
                        )
                        _finish_execution_best_effort(
                            self._session_factory,
                            execution_id,
                            _execution_state_for_result(result),
                            self._clock(),
                        )
                        return result

                    if self._safety_gate != "off":
                        refusal = self._safety_gate_refusal(
                            db,
                            execution_id,
                            action.action_identity,
                            process.pid,
                            create_time,
                        )
                        if refusal is not None:
                            # The gate withholds the cancel: settle the claim
                            # and let the execution run to its natural end.
                            try:
                                control = CleanupControlService(db)
                                control.complete_claim(
                                    self._session_id,
                                    claim.target_id,
                                    claim.claim_token,
                                    _completion_id(execution_id, claim.target_id),
                                    "safety_gate_refused",
                                    self._clock(),
                                    failure_reason=refusal,
                                )
                                db.commit()
                            except (OSError, SQLAlchemyError):
                                _rollback_quietly(db)
                            continue

                    cleanup_request_id = claimed_request_id
                    cleanup_target_id = claim.target_id
                    completion_id = _completion_id(execution_id, claim.target_id)

                    termination = _termination_for(
                        self._terminator, process.pid, create_time
                    )
                    if termination.terminated and not termination.proven:
                        stdout, stderr = _drain_terminated(process)
                        reason = (
                            termination.reason
                            or "cleanup termination could not be proven"
                        )
                        stderr = _append_reason(stderr, reason)
                        try:
                            control = CleanupControlService(db)
                            control.complete_claim(
                                self._session_id,
                                claim.target_id,
                                claim.claim_token,
                                completion_id,
                                "cleanup_termination_unverified",
                                self._clock(),
                                failure_reason=reason,
                            )
                            db.commit()
                        except (OSError, SQLAlchemyError):
                            _rollback_quietly(db)
                        _finish_execution_resilient(
                            db,
                            self._session_factory,
                            execution_id,
                            "failed",
                            self._clock(),
                        )
                        return _result(
                            execution_id,
                            "failed",
                            None,
                            stdout,
                            stderr,
                            is_error=True,
                            cleanup_request_id=cleanup_request_id,
                            cleanup_target_id=cleanup_target_id,
                            cleanup_termination_proven=False,
                        )

                    if not termination.terminated:
                        cleanup_termination_failed = True
                        cleanup_termination_proven = False
                        cleanup_termination_reason = (
                            termination.reason or "process identity could not be verified"
                        )
                        try:
                            control = CleanupControlService(db)
                            control.complete_claim(
                                self._session_id,
                                claim.target_id,
                                claim.claim_token,
                                completion_id,
                                "cleanup_failed",
                                self._clock(),
                                failure_reason="process_identity_unverified",
                            )
                            db.commit()
                        except (OSError, SQLAlchemyError):
                            _rollback_quietly(db)
                        continue

                    cleanup_termination_proven = not cleanup_termination_failed
                    if not cleanup_termination_failed:
                        cleanup_termination_reason = None
                    stdout, stderr = _drain_terminated(process)
                    if cleanup_termination_failed:
                        stderr = _append_reason(stderr, cleanup_termination_reason)
                    cleanup_result_status: ExecutionStatus = (
                        "failed"
                        if cleanup_termination_failed
                        else "cancelled_by_user_cleanup"
                    )
                    cleanup_result_is_error = cleanup_termination_failed
                    cleanup_result_state = (
                        "failed" if cleanup_termination_failed else "cancelled"
                    )
                    try:
                        control = CleanupControlService(db)
                        completion = control.complete_claim(
                            self._session_id,
                            claim.target_id,
                            claim.claim_token,
                            completion_id,
                            "cancelled_by_user_cleanup",
                            self._clock(),
                        )
                    except (OSError, SQLAlchemyError):
                        _rollback_quietly(db)
                        completion_persisted = _cleanup_completion_persisted(
                            self._session_factory,
                            claim.target_id,
                            completion_id,
                        )
                        _finish_execution_best_effort(
                            self._session_factory,
                            execution_id,
                            cleanup_result_state if completion_persisted else "failed",
                            self._clock(),
                        )
                        if completion_persisted:
                            # A proven cancellation must reach the route's
                            # confirmation channel even on this recovery
                            # path, or a1 loses the confirmed-rerun deny.
                            confirmation = (
                                self._confirm_modern_cancel(
                                    action_identity=action.action_identity,
                                    command=command,
                                    execution_id=execution_id,
                                    cleanup_request_id=cleanup_request_id,
                                    cleanup_target_id=cleanup_target_id,
                                )
                                if cleanup_result_status
                                == "cancelled_by_user_cleanup"
                                else (None, None, None)
                            )
                            return _result(
                                execution_id,
                                cleanup_result_status,
                                None,
                                stdout,
                                stderr,
                                is_error=cleanup_result_is_error,
                                cleanup_request_id=cleanup_request_id,
                                cleanup_target_id=cleanup_target_id,
                                cleanup_termination_proven=cleanup_termination_proven,
                                confirmation_status=confirmation[0],
                                confirmation_reason_code=confirmation[1],
                                confirmation_receipt_id=confirmation[2],
                            )
                        reason = bytes(stderr or b"")
                        if reason:
                            reason += b"\n"
                        reason += b"cleanup completion persistence unavailable"
                        return _result(
                            execution_id,
                            "failed",
                            None,
                            stdout,
                            reason,
                            is_error=True,
                            cleanup_request_id=cleanup_request_id,
                            cleanup_target_id=cleanup_target_id,
                        )
                    if completion is None:
                        _finish_execution_resilient(
                            db,
                            self._session_factory,
                            execution_id,
                            "failed",
                            self._clock(),
                        )
                        return _result(
                            execution_id,
                            "failed",
                            None,
                            stdout,
                            stderr,
                            is_error=True,
                            cleanup_request_id=cleanup_request_id,
                            cleanup_target_id=cleanup_target_id,
                        )
                    try:
                        _finish_execution(db, execution_id, "cancelled", self._clock())
                    except (OSError, SQLAlchemyError):
                        _rollback_quietly(db)
                        completion_persisted = _cleanup_completion_persisted(
                            self._session_factory,
                            claim.target_id,
                            completion_id,
                        )
                        _finish_execution_best_effort(
                            self._session_factory,
                            execution_id,
                            cleanup_result_state if completion_persisted else "failed",
                            self._clock(),
                        )
                        if completion_persisted:
                            # A proven cancellation must reach the route's
                            # confirmation channel even on this recovery
                            # path, or a1 loses the confirmed-rerun deny.
                            confirmation = (
                                self._confirm_modern_cancel(
                                    action_identity=action.action_identity,
                                    command=command,
                                    execution_id=execution_id,
                                    cleanup_request_id=cleanup_request_id,
                                    cleanup_target_id=cleanup_target_id,
                                )
                                if cleanup_result_status
                                == "cancelled_by_user_cleanup"
                                else (None, None, None)
                            )
                            return _result(
                                execution_id,
                                cleanup_result_status,
                                None,
                                stdout,
                                stderr,
                                is_error=cleanup_result_is_error,
                                cleanup_request_id=cleanup_request_id,
                                cleanup_target_id=cleanup_target_id,
                                cleanup_termination_proven=cleanup_termination_proven,
                                confirmation_status=confirmation[0],
                                confirmation_reason_code=confirmation[1],
                                confirmation_receipt_id=confirmation[2],
                            )
                        reason = bytes(stderr or b"")
                        if reason:
                            reason += b"\n"
                        reason += b"cleanup completion persistence unavailable"
                        return _result(
                            execution_id,
                            "failed",
                            None,
                            stdout,
                            reason,
                            is_error=True,
                            cleanup_request_id=cleanup_request_id,
                            cleanup_target_id=cleanup_target_id,
                        )
                    # The cancellation is now a proven fact on the product's
                    # own books: record it so a1 denies an identical rerun
                    # later in this session.
                    confirmation = (None, None, None)
                    if cleanup_result_status == "cancelled_by_user_cleanup":
                        confirmation = self._confirm_modern_cancel(
                            action_identity=action.action_identity,
                            command=command,
                            execution_id=execution_id,
                            cleanup_request_id=cleanup_request_id,
                            cleanup_target_id=cleanup_target_id,
                        )
                    return _result(
                        execution_id,
                        cleanup_result_status,
                        None,
                        stdout,
                        stderr,
                        is_error=cleanup_result_is_error,
                        cleanup_request_id=cleanup_request_id,
                        cleanup_target_id=cleanup_target_id,
                        cleanup_termination_proven=cleanup_termination_proven,
                        confirmation_status=confirmation[0],
                        confirmation_reason_code=confirmation[1],
                        confirmation_receipt_id=confirmation[2],
                    )

                exit_code = process.returncode
                cleanup_failed = cleanup_termination_failed or (
                    cleanup_termination_proven is False
                )
                state = "failed" if cleanup_failed or exit_code != 0 else "completed"
                _release_owned_tree(
                    self._terminator, process.pid, create_time
                )
                result = _result(
                    execution_id,
                    state,
                    exit_code,
                    stdout,
                    _append_reason(
                        stderr,
                        cleanup_termination_reason
                        if cleanup_termination_proven is False
                        else None,
                    ),
                    is_error=state != "completed",
                    cleanup_request_id=cleanup_request_id,
                    cleanup_target_id=cleanup_target_id,
                    cleanup_termination_proven=cleanup_termination_proven,
                )
                _finish_execution_resilient(
                    db,
                    self._session_factory,
                    execution_id,
                    state,
                    self._clock(),
                )
                return result


class PsutilOwnedTreeTerminator:
    """Terminate a process tree while preserving explicit proof strength."""

    def __init__(self) -> None:
        self._jobs: dict[tuple[int, float], _WindowsJobObject] = {}
        self._pending_jobs: dict[int, _WindowsJobObject] = {}

    def prepare_process(self, process: ProcessHandle) -> ProcessPreparationReport:
        """Own a suspended process, then allow its primary thread to run."""
        if sys.platform != "win32" or psutil is not _REAL_PSUTIL:
            return ProcessPreparationReport(True)
        if not getattr(process, "_q_termination_suspended", False):
            cleanup = _stop_direct_process(process)
            _release_process_watchdog(process)
            return ProcessPreparationReport(
                False,
                cleanup,
                "process was not created suspended",
            )
        try:
            job = getattr(process, "_q_termination_job", None)
            if job is None:
                job = _WindowsJobObject.attach_process_handle(
                    getattr(process, "_handle")
                )
            self._pending_jobs[process.pid] = job
            _resume_suspended_process(process.pid)
            _release_process_watchdog(process)
            return ProcessPreparationReport(True)
        except (AttributeError, OSError, ValueError, ctypes.ArgumentError) as error:
            pending = self._pending_jobs.pop(process.pid, None)
            if pending is not None:
                pending.close()
            cleanup = _stop_direct_process(process)
            reason = f"process ownership/resume failed: {error}"
            try:
                _release_process_watchdog(process)
            except OSError as watchdog_error:
                reason += f"; watchdog release failed: {watchdog_error}"
            return ProcessPreparationReport(False, cleanup, reason)

    def create_time(self, pid: int) -> float | None:
        if psutil is None:
            return None
        try:
            create_time = float(psutil.Process(pid).create_time())
        except (psutil.Error, ValueError):
            pending = self._pending_jobs.pop(pid, None)
            if pending is not None:
                pending.close()
            return None
        pending = self._pending_jobs.pop(pid, None)
        if pending is not None:
            self._jobs[(pid, create_time)] = pending
        return create_time

    def release_owned_tree(self, pid: int, create_time: float) -> None:
        pending = self._pending_jobs.pop(pid, None)
        if pending is not None:
            pending.close()
        job = self._jobs.pop((pid, create_time), None)
        if job is not None:
            job.close()

    def terminate_owned_tree(
        self, pid: int, create_time: float
    ) -> TreeTerminationReport:
        if psutil is None:
            return TreeTerminationReport(False, False, "psutil is unavailable")
        try:
            root = psutil.Process(pid)
            if float(root.create_time()) != create_time:
                self.release_owned_tree(pid, create_time)
                return TreeTerminationReport(False, False, "root process identity changed")

            if sys.platform == "win32":
                job = self._jobs.pop((pid, create_time), None)
                if job is not None:
                    known: dict[int, tuple[object, float]] = {}
                    try:
                        self._discover_processes(root, pid, create_time, known)
                    except (psutil.Error, OSError, ValueError, StopIteration):
                        known = {}
                    try:
                        job.terminate()
                        post_cleanup = self._terminate_with_bounded_enumeration(
                            root,
                            pid,
                            create_time,
                            known=known,
                        )
                        if post_cleanup.terminated:
                            return TreeTerminationReport(
                                True,
                                True,
                                "Windows Job Object terminated the owned tree; "
                                "bounded psutil scan covered the post-attach race",
                            )
                        return TreeTerminationReport(
                            False,
                            False,
                            post_cleanup.reason
                            or "post-attach process-tree cleanup was not proven",
                        )
                    except (OSError, ValueError, ctypes.ArgumentError):
                        pass
                    finally:
                        job.close()

            if sys.platform != "win32" and os.name == "posix":
                try:
                    if os.getpgid(pid) == pid:
                        known: dict[int, tuple[object, float]] = {}
                        self._discover_processes(root, pid, create_time, known)
                        os.killpg(pid, signal.SIGTERM)
                        _, alive = psutil.wait_procs(
                            [process for process, _ in known.values()], timeout=1.0
                        )
                        if alive:
                            os.killpg(pid, signal.SIGKILL)
                            _, alive = psutil.wait_procs(alive, timeout=1.0)
                        post_cleanup = self._terminate_with_bounded_enumeration(
                            root,
                            pid,
                            create_time,
                            known=known,
                        )
                        if not alive and post_cleanup.terminated:
                            return TreeTerminationReport(
                                True,
                                True,
                                "process-group ownership terminated the owned tree",
                            )
                except (OSError, psutil.Error, ValueError):
                    pass

            return self._terminate_with_bounded_enumeration(root, pid, create_time)
        except (psutil.Error, OSError, ValueError, StopIteration):
            self.release_owned_tree(pid, create_time)
            return TreeTerminationReport(
                False, False, "process tree identity could not be verified"
            )

    def _terminate_with_bounded_enumeration(
        self,
        root,
        pid: int,
        create_time: float,
        *,
        known: dict[int, tuple[object, float]] | None = None,
    ) -> TreeTerminationReport:
        """Best-effort cleanup that never claims ownership proof."""
        known = {} if known is None else known
        has_system_enumerator = callable(getattr(psutil, "process_iter", None))
        max_passes = TREE_TERMINATION_MAX_PASSES if has_system_enumerator else 1
        deadline = time.monotonic() + TREE_TERMINATION_TIMEOUT_SECONDS

        for _ in range(max_passes):
            try:
                current_pids = self._discover_processes(root, pid, create_time, known)
                try:
                    root_identity = float(root.create_time())
                except _no_such_process():
                    # A root that was already captured and then killed is an
                    # expected post-ownership state; its known descendants
                    # still need the bounded escape scan below.
                    if pid not in known:
                        return TreeTerminationReport(
                            False,
                            False,
                            "root process identity could not be verified during cleanup",
                        )
                    root_identity = create_time
                if root_identity != create_time:
                    return TreeTerminationReport(
                        False, False, "root process identity changed during cleanup"
                    )
            except (psutil.Error, OSError, ValueError, StopIteration):
                return TreeTerminationReport(
                    False, False, "process tree identity could not be verified during cleanup"
                )

            processes = [process for process, _ in known.values()]
            for process, expected in list(known.values()):
                try:
                    if float(process.create_time()) != expected:
                        return TreeTerminationReport(
                            False, False, "descendant process identity changed during cleanup"
                        )
                    process.terminate()
                except _no_such_process():
                    continue

            wait_timeout = (
                1.0
                if not has_system_enumerator
                else max(0.0, min(1.0, deadline - time.monotonic()))
            )
            _, alive = psutil.wait_procs(processes, timeout=wait_timeout)
            for process in alive:
                expected = next(
                    value for item, value in known.values() if item.pid == process.pid
                )
                try:
                    if float(process.create_time()) != expected:
                        return TreeTerminationReport(
                            False, False, "descendant process identity changed during cleanup"
                        )
                    process.kill()
                except _no_such_process():
                    continue
            wait_timeout = (
                1.0
                if not has_system_enumerator
                else max(0.0, min(1.0, deadline - time.monotonic()))
            )
            _, alive = psutil.wait_procs(alive, timeout=wait_timeout)
            if alive:
                wait_timeout = (
                    1.0
                    if not has_system_enumerator
                    else max(0.0, min(1.0, deadline - time.monotonic()))
                )
                _, alive = psutil.wait_procs(alive, timeout=wait_timeout)

            if not has_system_enumerator:
                return TreeTerminationReport(
                    not alive,
                    False,
                    "psutil descendant snapshot fallback cannot prove dynamic tree ownership",
                )

            if time.monotonic() >= deadline:
                break
            try:
                current_pids = self._discover_processes(root, pid, create_time, known)
            except (psutil.Error, OSError, ValueError, StopIteration):
                return TreeTerminationReport(
                    False, False, "process tree identity could not be verified during cleanup"
                )
            if not (alive or current_pids - {pid}):
                return TreeTerminationReport(
                    True,
                    False,
                    "psutil descendant enumeration converged without ownership proof",
                )
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))

        return TreeTerminationReport(
            False,
            False,
            "psutil descendant enumeration did not converge before its bounded deadline",
        )

    def _discover_processes(
        self,
        root,
        root_pid: int,
        root_create_time: float,
        known: dict[int, tuple[object, float]],
    ) -> set[int]:
        current_pids: set[int] = set()
        try:
            if float(root.create_time()) == root_create_time:
                known[root_pid] = (root, root_create_time)
                current_pids.add(root_pid)
        except _no_such_process():
            pass

        try:
            descendants = list(root.children(recursive=True))
        except _no_such_process():
            descendants = []
        for process in descendants:
            self._remember_process(process, known, current_pids)

        process_iter = getattr(psutil, "process_iter", None)
        if not callable(process_iter):
            return current_pids
        candidates = []
        for process in process_iter(["pid", "ppid", "create_time"]):
            try:
                info = process.info
                candidates.append(
                    (process, int(info["pid"]), info.get("ppid"), float(info["create_time"]))
                )
            except (AttributeError, KeyError, TypeError, ValueError, _no_such_process()):
                continue

        owned_pids = set(known)
        changed = True
        while changed:
            changed = False
            for process, process_pid, parent_pid, process_create_time in candidates:
                if process_pid in owned_pids or parent_pid in owned_pids:
                    if process_pid not in owned_pids:
                        owned_pids.add(process_pid)
                        changed = True
                    existing = known.get(process_pid)
                    if existing is not None and existing[1] != process_create_time:
                        raise ValueError("descendant PID was reused")
                    known[process_pid] = (process, process_create_time)
                    current_pids.add(process_pid)
        return current_pids

    @staticmethod
    def _remember_process(process, known, current_pids) -> None:
        try:
            process_pid = int(process.pid)
            process_create_time = float(process.create_time())
        except (AttributeError, TypeError, ValueError, _no_such_process()):
            return
        existing = known.get(process_pid)
        if existing is not None and existing[1] != process_create_time:
            raise ValueError("descendant PID was reused")
        known[process_pid] = (process, process_create_time)
        current_pids.add(process_pid)


class _AtomicLaunchUnavailable(OSError):
    """The Windows atomic Job-list launch contract is unavailable."""


def _unicode_environment_block(env) -> ctypes.Array:
    """Encode a str-keyed mapping as a UTF-16 block for CreateProcessW."""
    items = [f"{key}={value}" for key, value in env.items() if "=" not in key]
    items.sort(key=lambda item: item.split("=", 1)[0].upper())
    return ctypes.create_unicode_buffer("\0".join(items) + "\0")


if sys.platform == "win32":

    class _AtomicJobPopen(subprocess.Popen):
        """Popen-compatible process wrapper using a native STARTUPINFOEX."""

        def __init__(self, args, *, job: _WindowsJobObject, **kwargs) -> None:
            self._q_termination_job = job
            super().__init__(args, **kwargs)
            self._q_termination_suspended = True

        def _execute_child(
            self,
            args,
            executable,
            preexec_fn,
            close_fds,
            pass_fds,
            cwd,
            env,
            startupinfo,
            creationflags,
            shell,
            p2cread,
            p2cwrite,
            c2pread,
            c2pwrite,
            errread,
            errwrite,
            unused_restore_signals,
            unused_gid,
            unused_gids,
            unused_uid,
            unused_umask,
            unused_restore_signals_2,
            unused_process_group,
        ):
            if (
                preexec_fn is not None
                or pass_fds
                or startupinfo is not None
                or shell
            ):
                raise _AtomicLaunchUnavailable(
                    "atomic Windows launcher only supports the supervised launch contract"
                )
            environment_block = (
                _unicode_environment_block(env) if env is not None else None
            )
            if executable is not None:
                executable = os.fsdecode(executable)
            if isinstance(args, str):
                command_line = args
            elif isinstance(args, bytes):
                command_line = subprocess.list2cmdline([args])
            else:
                command_line = subprocess.list2cmdline(args)

            inherited_handles = [
                handle
                for handle in (p2cread, c2pwrite, errwrite)
                if handle != -1
            ]
            attribute_count = 1 + bool(inherited_handles)
            attribute_size = ctypes.c_size_t(0)
            _KERNEL32.InitializeProcThreadAttributeList(
                None,
                attribute_count,
                0,
                ctypes.byref(attribute_size),
            )
            if not attribute_size.value:
                raise _AtomicLaunchUnavailable(
                    "InitializeProcThreadAttributeList did not provide a buffer size"
                )

            attribute_buffer = ctypes.create_string_buffer(attribute_size.value)
            attribute_list = ctypes.cast(attribute_buffer, ctypes.c_void_p)
            initialized = False
            process_created = False
            process_info = _ProcessInformation()
            try:
                if not _KERNEL32.InitializeProcThreadAttributeList(
                    attribute_list,
                    attribute_count,
                    0,
                    ctypes.byref(attribute_size),
                ):
                    raise _AtomicLaunchUnavailable(
                        "InitializeProcThreadAttributeList failed: "
                        + str(ctypes.WinError(ctypes.get_last_error()))
                    )
                initialized = True

                job_handle = wintypes.HANDLE(int(self._q_termination_job._handle))
                if not _KERNEL32.UpdateProcThreadAttribute(
                    attribute_list,
                    0,
                    _PROC_THREAD_ATTRIBUTE_JOB_LIST,
                    ctypes.byref(job_handle),
                    ctypes.sizeof(job_handle),
                    None,
                    None,
                ):
                    raise _AtomicLaunchUnavailable(
                        "UpdateProcThreadAttribute(JOB_LIST) failed: "
                        + str(ctypes.WinError(ctypes.get_last_error()))
                    )

                inherited_handle_array = None
                if inherited_handles:
                    inherited_handle_array = (wintypes.HANDLE * len(inherited_handles))(
                        *(int(handle) for handle in inherited_handles)
                    )
                    if not _KERNEL32.UpdateProcThreadAttribute(
                        attribute_list,
                        0,
                        _PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                        inherited_handle_array,
                        ctypes.sizeof(inherited_handle_array),
                        None,
                        None,
                    ):
                        raise _AtomicLaunchUnavailable(
                            "UpdateProcThreadAttribute(HANDLE_LIST) failed: "
                            + str(ctypes.WinError(ctypes.get_last_error()))
                        )

                startup_info_ex = _StartupInfoExW()
                startup_info_ex.StartupInfo.cb = ctypes.sizeof(startup_info_ex)
                startup_info_ex.lpAttributeList = attribute_list
                startup_info_ex.StartupInfo.dwFlags = _STARTF_USESTDHANDLES
                startup_info_ex.StartupInfo.hStdInput = (
                    wintypes.HANDLE(int(p2cread)) if p2cread != -1 else None
                )
                startup_info_ex.StartupInfo.hStdOutput = (
                    wintypes.HANDLE(int(c2pwrite)) if c2pwrite != -1 else None
                )
                startup_info_ex.StartupInfo.hStdError = (
                    wintypes.HANDLE(int(errwrite)) if errwrite != -1 else None
                )
                command_line_buffer = ctypes.create_unicode_buffer(command_line)
                creation_flags = int(creationflags) | _EXTENDED_STARTUPINFO_PRESENT
                environment_argument = None
                if environment_block is not None:
                    creation_flags |= _CREATE_UNICODE_ENVIRONMENT
                    environment_argument = ctypes.cast(
                        environment_block, ctypes.c_void_p
                    )
                if not _KERNEL32.CreateProcessW(
                    executable,
                    command_line_buffer,
                    None,
                    None,
                    True,
                    creation_flags,
                    environment_argument,
                    os.fsdecode(cwd) if cwd is not None else None,
                    ctypes.byref(startup_info_ex),
                    ctypes.byref(process_info),
                ):
                    error = ctypes.WinError(ctypes.get_last_error())
                    if getattr(error, "winerror", None) in {
                        _ERROR_INVALID_PARAMETER,
                        _ERROR_NOT_SUPPORTED,
                        _ERROR_PROC_NOT_FOUND,
                    }:
                        raise _AtomicLaunchUnavailable(str(error)) from error
                    raise error

                in_requested_job = wintypes.BOOL()
                if not _KERNEL32.IsProcessInJob(
                    process_info.hProcess,
                    self._q_termination_job._handle,
                    ctypes.byref(in_requested_job),
                ) or not in_requested_job.value:
                    _KERNEL32.TerminateProcess(process_info.hProcess, 1)
                    raise _AtomicLaunchUnavailable(
                        "CreateProcess did not place the child in the requested Job"
                    )

                process_created = True
                self._child_created = True
                self._handle = subprocess.Handle(int(process_info.hProcess))
                self.pid = int(process_info.dwProcessId)
                subprocess._winapi.CloseHandle(process_info.hThread)
            finally:
                if initialized:
                    _KERNEL32.DeleteProcThreadAttributeList(attribute_list)
                if not process_created:
                    if process_info.hProcess:
                        _KERNEL32.CloseHandle(process_info.hProcess)
                    if process_info.hThread:
                        _KERNEL32.CloseHandle(process_info.hThread)
                self._close_pipe_fds(
                    p2cread,
                    p2cwrite,
                    c2pread,
                    c2pwrite,
                    errread,
                    errwrite,
                )


_WATCHDOG_ENVIRONMENT_KEY = "Q_LAUNCH_WATCHDOG_MARKER"
_WATCHDOG_POLL_SECONDS = 0.02
_WATCHDOG_PARENT_GRACE_SECONDS = 5.0
_PROCESS_TERMINATE = 0x0001

_CHILD_ENVIRONMENT_DENY_PREFIXES = ("TOKEN_TOOL_", "CLAUDE_")


def _subject_child_environment() -> dict[str, str]:
    """Environment for subject-initiated command children.

    The supervising service keeps its own environment (it needs the database
    URL for bookkeeping), but the copy handed to the subject's command must
    not carry harness-identifying variables: the subject can dump its
    environment in-band, and the subject's own process is already
    allowlisted to exclude these.
    """
    return {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith(_CHILD_ENVIRONMENT_DENY_PREFIXES)
    }


class _LaunchWatchdog:
    """Release-file handle for the independent pre-attach fallback watcher."""

    def __init__(self, process: ProcessHandle, release_path: Path) -> None:
        self._process = process
        self._release_path = release_path
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._release_path.touch(exist_ok=True)
        self._released = True


def _release_process_watchdog(process: ProcessHandle) -> None:
    watchdog = getattr(process, "_q_termination_watchdog", None)
    if watchdog is None:
        return
    watchdog.release()


def _process_identity_alive(pid: int, expected_create_time: float) -> bool:
    if _REAL_PSUTIL is None:
        return False
    try:
        process = _REAL_PSUTIL.Process(pid)
        return (
            float(process.create_time()) == expected_create_time
            and process.is_running()
        )
    except (_REAL_PSUTIL.Error, OSError, ValueError):
        return False


def _watchdog_candidates(
    parent_pid: int,
    baseline_identities: dict[int, float],
    marker: str,
    watchdog_pid: int,
) -> list[object]:
    if _REAL_PSUTIL is None or _KERNEL32 is None:
        return []
    candidates = []
    snapshot = _KERNEL32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if not snapshot or snapshot == _INVALID_HANDLE_VALUE:
        return []
    try:
        entry = _ProcessEntry32W()
        entry.dwSize = ctypes.sizeof(entry)
        has_process = _KERNEL32.Process32FirstW(snapshot, ctypes.byref(entry))
        while has_process:
            pid = int(entry.th32ProcessID)
            if pid != watchdog_pid and entry.th32ParentProcessID == parent_pid:
                try:
                    candidates.append(_REAL_PSUTIL.Process(pid))
                except (_REAL_PSUTIL.Error, OSError, ValueError):
                    pass
            elif pid in baseline_identities:
                try:
                    process = _REAL_PSUTIL.Process(pid)
                    if float(process.create_time()) != baseline_identities[pid]:
                        candidates.append(process)
                except (_REAL_PSUTIL.Error, OSError, ValueError):
                    pass
            has_process = _KERNEL32.Process32NextW(
                snapshot,
                ctypes.byref(entry),
            )
        return candidates
    except (_REAL_PSUTIL.Error, OSError, TypeError, ValueError):
        return candidates
    finally:
        _KERNEL32.CloseHandle(snapshot)


def _terminate_watchdog_candidate(process) -> None:
    if _KERNEL32 is not None:
        try:
            handle = _KERNEL32.OpenProcess(
                _PROCESS_TERMINATE,
                False,
                int(process.pid),
            )
        except (OSError, TypeError, ValueError):
            handle = None
        if handle:
            try:
                if _KERNEL32.TerminateProcess(handle, 1):
                    return
            finally:
                _KERNEL32.CloseHandle(handle)

    try:
        process.kill()
    except (_REAL_PSUTIL.Error, OSError, PermissionError):
        pass


def _run_launch_watchdog(
    *,
    parent_pid: int,
    parent_create_time: float,
    marker: str,
    release_path: Path,
    baseline_identities: dict[int, float],
) -> None:
    watchdog_pid = os.getpid()
    parent_exited_at = None
    known_processes: dict[int, float] = {}
    while True:
        if release_path.exists():
            try:
                release_path.unlink()
            except OSError:
                pass
            return

        parent_alive = _process_identity_alive(parent_pid, parent_create_time)
        if parent_alive:
            for process in _watchdog_candidates(
                parent_pid,
                baseline_identities,
                marker,
                watchdog_pid,
            ):
                try:
                    known_processes[int(process.pid)] = float(process.create_time())
                except (_REAL_PSUTIL.Error, OSError, ValueError):
                    pass
            time.sleep(_WATCHDOG_POLL_SECONDS)
            continue

        if parent_exited_at is None:
            parent_exited_at = time.monotonic()
        candidates = _watchdog_candidates(
            parent_pid,
            baseline_identities,
            marker,
            watchdog_pid,
        )
        for pid, expected_create_time in known_processes.items():
            try:
                process = _REAL_PSUTIL.Process(pid)
                if float(process.create_time()) == expected_create_time:
                    candidates.append(process)
            except (_REAL_PSUTIL.Error, OSError, ValueError):
                pass
        for process in candidates:
            try:
                _terminate_watchdog_candidate(process)
            except (_REAL_PSUTIL.Error, OSError, PermissionError):
                pass
        if time.monotonic() - parent_exited_at >= _WATCHDOG_PARENT_GRACE_SECONDS:
            return
        time.sleep(_WATCHDOG_POLL_SECONDS)


def _launch_watchdog(
    *,
    parent_pid: int,
    parent_create_time: float,
    baseline_identities: dict[int, float],
):
    if _REAL_PSUTIL is None:
        raise OSError("watchdog requires psutil")
    marker = uuid.uuid4().hex
    release_path = Path(tempfile.gettempdir()) / (
        f"token-tool-q-launch-{marker}.release"
    )
    repo_root = Path(__file__).resolve().parents[3]
    watchdog_environment = os.environ.copy()
    current_python_path = watchdog_environment.get("PYTHONPATH")
    watchdog_environment["PYTHONPATH"] = (
        str(repo_root)
        if not current_python_path
        else str(repo_root) + os.pathsep + current_python_path
    )
    baseline_argument = ",".join(
        f"{pid}:{create_time!r}"
        for pid, create_time in sorted(baseline_identities.items())
    )
    watcher = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "src.harness.mcp.supervised_execute",
            "--q-termination-watchdog",
            str(parent_pid),
            repr(parent_create_time),
            marker,
            str(release_path),
            baseline_argument,
        ],
        cwd=str(repo_root),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        creationflags=_CREATE_BREAKAWAY_FROM_JOB,
        env=watchdog_environment,
    )
    return _LaunchWatchdog(watcher, release_path), marker


def _launch_process_with_watchdog(argv: list[str], cwd: str) -> ProcessHandle:
    parent = _REAL_PSUTIL.Process(os.getpid())
    parent_create_time = float(parent.create_time())
    baseline_identities = {
        int(process.pid): float(process.create_time())
        for process in parent.children(recursive=True)
    }
    watchdog, marker = _launch_watchdog(
        parent_pid=os.getpid(),
        parent_create_time=parent_create_time,
        baseline_identities=baseline_identities,
    )
    environment = _subject_child_environment()
    environment[_WATCHDOG_ENVIRONMENT_KEY] = marker
    try:
        process = subprocess.Popen(
            argv,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=_CREATE_SUSPENDED,
            env=environment,
        )
    except BaseException:
        watchdog.release()
        raise
    process._q_termination_suspended = True
    process._q_termination_watchdog = watchdog
    return process


def _launch_process_with_atomic_job(argv: list[str], cwd: str) -> ProcessHandle:
    job = _WindowsJobObject.create()
    try:
        process = _AtomicJobPopen(
            argv,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=_CREATE_SUSPENDED,
            close_fds=True,
            env=_subject_child_environment(),
            job=job,
        )
    except BaseException:
        job.close()
        raise
    process._q_termination_suspended = True
    process._q_termination_job = job
    return process


def _launch_process(argv: list[str], cwd: str) -> ProcessHandle:
    if sys.platform != "win32":
        return subprocess.Popen(
            argv,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            env=_subject_child_environment(),
        )
    if subprocess.Popen is not _ORIGINAL_SUBPROCESS_POPEN:
        process = subprocess.Popen(
            argv,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=_CREATE_SUSPENDED,
            env=_subject_child_environment(),
        )
        process._q_termination_suspended = True
        return process
    try:
        return _launch_process_with_atomic_job(argv, cwd)
    except (OSError, ctypes.ArgumentError, AttributeError):
        return _launch_process_with_watchdog(argv, cwd)


def _stop_direct_process(process: ProcessHandle) -> DirectProcessStopReport:
    errors: list[str] = []
    try:
        process.terminate()
    except OSError as error:
        errors.append(f"terminate failed: {error}")

    try:
        process.communicate(timeout=1.0)
        return DirectProcessStopReport(True, "; ".join(errors) or None)
    except subprocess.TimeoutExpired as error:
        errors.append(f"terminate did not finish within 1 second: {error}")
    except OSError as error:
        errors.append(f"wait after terminate failed: {error}")

    try:
        process.kill()
    except OSError as error:
        errors.append(f"kill failed: {error}")
    else:
        try:
            process.communicate(timeout=1.0)
            return DirectProcessStopReport(True, "; ".join(errors) or None)
        except subprocess.TimeoutExpired as error:
            errors.append(f"kill did not finish within 1 second: {error}")
        except OSError as error:
            errors.append(f"wait after kill failed: {error}")

    return DirectProcessStopReport(False, "; ".join(errors))


def _drain_terminated(process: ProcessHandle):
    try:
        return process.communicate(timeout=2.0)
    except subprocess.TimeoutExpired:
        process.kill()
        try:
            return process.communicate(timeout=2.0)
        except subprocess.TimeoutExpired as error:
            return error.output or b"", error.stderr or b""


def _termination_for(
    terminator: OwnedTreeTerminator,
    pid: int,
    create_time: float,
) -> TreeTerminationReport:
    report = terminator.terminate_owned_tree(pid, create_time)
    if (
        report is not None
        and isinstance(getattr(report, "terminated", None), bool)
        and isinstance(getattr(report, "proven", None), bool)
    ):
        return TreeTerminationReport(
            report.terminated,
            report.proven,
            getattr(report, "reason", None),
        )
    return TreeTerminationReport(bool(report), bool(report))


def _preparation_for(report) -> ProcessPreparationReport:
    if isinstance(report, ProcessPreparationReport):
        return report
    if report:
        return ProcessPreparationReport(True)
    return ProcessPreparationReport(
        False,
        reason="process ownership could not be established before execution",
    )


def _release_owned_tree(
    terminator: OwnedTreeTerminator,
    pid: int,
    create_time: float | None,
) -> None:
    if create_time is None:
        return
    release = getattr(terminator, "release_owned_tree", None)
    if not callable(release):
        return
    try:
        release(pid, create_time)
    except (OSError, ValueError):
        pass


def _append_reason(stderr, reason: str | None):
    if not reason:
        return stderr
    raw = bytes(stderr or b"")
    if raw and not raw.endswith(b"\n"):
        raw += b"\n"
    return raw + reason.encode("utf-8")


def _run_without_cleanup(
    process: ProcessHandle,
    execution_id: str,
    remaining: float,
    terminator: OwnedTreeTerminator,
    create_time: float,
    cancelled: Callable[[], bool] | None,
) -> SupervisedExecutionResult:
    while remaining > 0:
        if cancelled is not None and cancelled():
            return _protocol_cancel_result(
                process, execution_id, terminator, create_time
            )
        wait = min(POLL_SECONDS, remaining)
        try:
            stdout, stderr = process.communicate(timeout=wait)
        except subprocess.TimeoutExpired:
            remaining -= wait
            continue
        exit_code = process.returncode
        status: ExecutionStatus = "completed" if exit_code == 0 else "failed"
        _release_owned_tree(terminator, process.pid, create_time)
        return _result(
            execution_id,
            status,
            exit_code,
            stdout,
            stderr,
            is_error=exit_code != 0,
        )
    else:
        termination = _termination_for(terminator, process.pid, create_time)
        stdout, stderr = (
            _drain_terminated(process) if termination.terminated else (b"", b"")
        )
        stderr = _append_reason(stderr, termination.reason)
        return _result(
            execution_id,
            "timed_out",
            None,
            stdout,
            stderr,
            is_error=True,
            cleanup_termination_proven=termination.proven,
        )


def _verify_binding(
    session_factory: Callable[[], Session],
    binder: ExecutionBinder,
    host_call_id: str,
    action_identity: str,
) -> str | None:
    """The refusal reason when this call may not start an execution, else None."""
    try:
        db = session_factory()
    except (OSError, SQLAlchemyError):
        return "execution binding unavailable"
    try:
        binder.verify(db, host_call_id, action_identity)
    except ExecutionBindingError as error:
        return error.code
    except (OSError, SQLAlchemyError):
        return "execution binding unavailable"
    finally:
        db.close()
    return None


def _unbound_stop(
    process: ProcessHandle,
    execution_id: str,
    terminator: OwnedTreeTerminator,
    create_time: float,
    reason: str,
) -> SupervisedExecutionResult:
    """Stop an owned process that could not be bound to its host call."""
    termination = _termination_for(terminator, process.pid, create_time)
    stdout, stderr = _drain_terminated(process) if termination.terminated else (b"", b"")
    return _result(
        execution_id,
        "failed",
        None,
        stdout,
        _append_reason(_append_reason(stderr, reason), termination.reason),
        is_error=True,
        cleanup_termination_proven=termination.proven,
    )


def _protocol_cancel_result(
    process: ProcessHandle,
    execution_id: str,
    terminator: OwnedTreeTerminator,
    create_time: float,
) -> SupervisedExecutionResult:
    termination = _termination_for(terminator, process.pid, create_time)
    stdout, stderr = (
        _drain_terminated(process) if termination.terminated else (b"", b"")
    )
    reason = b"execution cancelled by MCP host"
    if stderr:
        reason = bytes(stderr) + b"\n" + reason
    if termination.reason:
        reason += b"\n" + termination.reason.encode("utf-8")
    return _result(
        execution_id,
        "failed",
        None,
        stdout,
        reason,
        is_error=True,
        cleanup_termination_proven=termination.proven,
    )


def _finish_execution(db: Session, execution_id: str, state: str, now: datetime) -> None:
    record = db.get(SupervisedExecutionRecord, execution_id)
    record.state = state
    record.heartbeat_at = _stored_time(now)
    record.completed_at = _stored_time(now)
    db.commit()


def _finish_execution_resilient(
    db: Session,
    session_factory: Callable[[], Session],
    execution_id: str,
    state: str,
    now: datetime,
) -> None:
    try:
        _finish_execution(db, execution_id, state, now)
    except (OSError, SQLAlchemyError):
        _rollback_quietly(db)
        _finish_execution_best_effort(session_factory, execution_id, state, now)


def _rollback_quietly(db: Session) -> None:
    try:
        db.rollback()
    except (OSError, SQLAlchemyError):
        pass


def _finish_execution_best_effort(
    session_factory: Callable[[], Session],
    execution_id: str,
    state: str,
    now: datetime,
) -> None:
    try:
        db = session_factory()
    except (OSError, SQLAlchemyError):
        return
    with db:
        try:
            record = db.get(SupervisedExecutionRecord, execution_id)
            if record is None:
                return
            record.state = state
            record.heartbeat_at = _stored_time(now)
            record.completed_at = _stored_time(now)
            db.commit()
        except (OSError, SQLAlchemyError):
            _rollback_quietly(db)


def _cleanup_completion_persisted(
    session_factory: Callable[[], Session],
    target_id: str,
    completion_id: str,
) -> bool:
    try:
        db = session_factory()
    except (OSError, SQLAlchemyError):
        return False
    with db:
        try:
            target = db.get(CleanupTargetRecord, target_id)
            return bool(
                target is not None
                and target.state == "completed"
                and target.completion_id == completion_id
                and target.outcome == "cancelled_by_user_cleanup"
            )
        except (OSError, SQLAlchemyError):
            _rollback_quietly(db)
            return False


def _record_confirmed_cancel_best_effort(
    session_factory: Callable[[], Session],
    *,
    session_id: str,
    target: str,
    display_command: str,
) -> None:
    """Persist the cancelled identity as a product ``hook_block`` row.

    Fail-open: the returned tool result must never depend on this write; a
    lost row only means a1 will not deny the identical rerun later.
    """
    try:
        db = session_factory()
    except Exception:  # noqa: BLE001 - never let bookkeeping poison the result
        logger.warning(
            "confirmed_cancel record skipped: database unavailable (session=%s)",
            session_id,
            exc_info=True,
        )
        return
    with db:
        try:
            record_confirmed_target(
                db,
                session_id=session_id,
                target=target,
                kind="cancel",
                category="idle_loop",
                display_command=display_command,
                actor="supervised_execute",
            )
            db.commit()
        except Exception:  # noqa: BLE001 - never let bookkeeping poison the result
            _rollback_quietly(db)
            logger.warning(
                "confirmed_cancel record failed to persist (session=%s, target=%s)",
                session_id,
                target,
                exc_info=True,
            )


def _execution_state_for_result(result: SupervisedExecutionResult) -> str:
    if result.status == "completed":
        return "completed"
    return "failed"


def _completion_id(execution_id: str, target_id: str) -> str:
    return f"b2:{execution_id}:{target_id}"


def _stored_time(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def _is_absolute(value: str) -> bool:
    return Path(value).is_absolute() or PureWindowsPath(value).is_absolute()


def _result(
    execution_id: str,
    status: ExecutionStatus,
    exit_code: int | None,
    stdout,
    stderr,
    *,
    is_error: bool,
    cleanup_request_id: str | None = None,
    cleanup_target_id: str | None = None,
    cleanup_termination_proven: bool | None = None,
    confirmation_status: Literal["delivered", "rejected"] | None = None,
    confirmation_reason_code: str | None = None,
    confirmation_receipt_id: str | None = None,
) -> SupervisedExecutionResult:
    stdout_tail, stdout_truncated = _tail(stdout)
    stderr_tail, stderr_truncated = _tail(stderr)
    return SupervisedExecutionResult(
        execution_id=execution_id,
        status=status,
        exit_code=exit_code,
        stdout=stdout_tail,
        stderr=stderr_tail,
        truncated=stdout_truncated or stderr_truncated,
        cleanup_request_id=cleanup_request_id,
        cleanup_target_id=cleanup_target_id,
        is_error=is_error,
        cleanup_termination_proven=cleanup_termination_proven,
        confirmation_status=confirmation_status,
        confirmation_reason_code=confirmation_reason_code,
        confirmation_receipt_id=confirmation_receipt_id,
    )


def _tail(value) -> tuple[str, bool]:
    raw = value.encode("utf-8") if isinstance(value, str) else bytes(value or b"")
    truncated = len(raw) > OUTPUT_TAIL_BYTES
    return raw[-OUTPUT_TAIL_BYTES:].decode("utf-8", errors="replace"), truncated


if __name__ == "__main__" and sys.argv[1:2] == ["--q-termination-watchdog"]:
    _run_launch_watchdog(
        parent_pid=int(sys.argv[2]),
        parent_create_time=float(sys.argv[3]),
        marker=sys.argv[4],
        release_path=Path(sys.argv[5]),
        baseline_identities={
            int(value.split(":", 1)[0]): float(value.split(":", 1)[1])
            for value in sys.argv[6].split(",")
            if value
        },
    )
