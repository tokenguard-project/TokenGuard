"""ProcessSampler — periodic OS-level resource sampling for registered spans.

Design authority: docs/specs/02-data-model.md §2.3–§2.5.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Literal, Protocol

from src.engine.collection.monitoring.process_identity import ProcessCwdReadResult
from src.engine.modeling.normalizer.schemas import (
    Confidence,
    CpuResource,
    DiskResource,
    EnergyResource,
    Liveness,
    MemoryResource,
    NetworkResource,
    ResourceSample,
    ResourceVector,
    TokenResource,
)

try:
    import psutil
except ImportError:
    psutil = None  # type: ignore[assignment]

# Rough default system power estimate (display only — not used for billing).
_DEFAULT_SYSTEM_POWER_WATTS = 15.0


# ── OS adapter protocol ─────────────────────────────────────────────────────


@dataclass
class ProcessSnapshot:
    """Single-process snapshot returned by the OS adapter.

    Plan 11: added *ppid* and *create_time* for stable process identity.
    """
    pid: int
    ppid: int | None = None
    create_time: float | None = None
    cpu_percent: float | None = None
    rss_bytes: int | None = None
    thread_count: int | None = None
    read_bytes: int | None = None
    write_bytes: int | None = None
    rx_packets: int | None = None
    tx_packets: int | None = None
    liveness: Liveness | None = None
    cmdline: list[str] | None = None


class OSAdapter(Protocol):
    """Abstract OS-level process sampler — swap implementations for testing."""

    def sample_pid(self, pid: int) -> ProcessSnapshot | None:
        """Return a snapshot for *pid*, or None if the process is gone."""
        ...

    def children(self, pid: int) -> list[int]:
        """Return child PIDs of *pid*."""
        ...

    def cmdline(self, pid: int) -> list[str]:
        """Return the command-line argv for *pid*, or [] on any error."""
        ...

    def read_cwd(
        self,
        pid: int,
        expected_create_time: float,
    ) -> ProcessCwdReadResult:
        """Read cwd only while *pid* retains the expected stable identity."""
        ...


# ── ProcessSampler ───────────────────────────────────────────────────────────


@dataclass
class _SpanRegistration:
    span_id: str
    pid_tree: list[int]
    session_id: str
    span_type: str
    t_start: float
    samples: list[ResourceSample] = field(default_factory=list)


class ProcessSampler:
    """Periodically samples OS metrics for registered spans.

    Sampling interval is fixed at *interval_ms* (default 1000) regardless
    of L1-L5 level — the level only controls later Harness intervention
    strictness, not the sampling cadence.

    Usage::

        sampler = ProcessSampler(adapter=PsutilAdapter())
        sampler.start()
        sampler.register_span("span_1", pid_tree=[12345])
        # … span runs …
        samples = sampler.collect()
        rv = sampler.aggregate_to_vector("span_1", t_start=..., t_end=...)
        sampler.unregister_span("span_1")
        sampler.stop()
    """

    def __init__(
        self,
        *,
        adapter: OSAdapter,
        interval_ms: int = 1000,
    ) -> None:
        self._adapter = adapter
        self._interval = interval_ms / 1000.0
        self._lock = threading.Lock()
        self._registrations: dict[str, _SpanRegistration] = {}
        self._thread: threading.Thread | None = None
        self._running = False

    # -- lifecycle --

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(target=self._sample_loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._running = False
        if self._thread is not None:
            self._thread.join(timeout=self._interval * 2)
            self._thread = None

    # -- span registration --

    def register_span(
        self,
        span_id: str,
        pid_tree: list[int],
        *,
        session_id: str = "",
        span_type: str = "segment",
        t_start: float | None = None,
    ) -> None:
        """Register a span for periodic sampling."""
        with self._lock:
            self._registrations[span_id] = _SpanRegistration(
                span_id=span_id,
                pid_tree=list(pid_tree),
                session_id=session_id,
                span_type=span_type,
                t_start=t_start if t_start is not None else time.time(),
            )

    def unregister_span(self, span_id: str) -> None:
        """Stop sampling the given span."""
        with self._lock:
            self._registrations.pop(span_id, None)

    # -- collection --

    def collect(self) -> list[ResourceSample]:
        """Snapshot all currently registered spans. Thread-safe."""
        snapshots: list[ResourceSample] = []
        with self._lock:
            regs = list(self._registrations.values())
        now = time.time()
        for reg in regs:
            for pid in reg.pid_tree:
                snap = self._adapter.sample_pid(pid)
                if snap is None:
                    continue
                rs = ResourceSample(
                    span_id=reg.span_id,
                    ts=now,
                    pid=snap.pid,
                    cpu_percent=snap.cpu_percent,
                    rss_bytes=snap.rss_bytes,
                    thread_count=snap.thread_count,
                    liveness=snap.liveness,
                    read_bytes=snap.read_bytes,
                    write_bytes=snap.write_bytes,
                    rx_packets=snap.rx_packets,
                    tx_packets=snap.tx_packets,
                )
                with self._lock:
                    if reg.span_id in self._registrations:
                        self._registrations[reg.span_id].samples.append(rs)
                snapshots.append(rs)
        return snapshots

    # -- aggregation --

    def aggregate_to_vector(
        self,
        span_id: str,
        t_start: float,
        t_end: float,
    ) -> ResourceVector:
        """Aggregate collected samples for *span_id* into a ResourceVector.

        Delegates to the free function :func:`aggregate_samples` so the same
        math can be reused by retrospective binding without a live sampler.
        """
        with self._lock:
            reg = self._registrations.get(span_id)
            if reg is None:
                samples: list[ResourceSample] = []
            else:
                samples = [s for s in reg.samples if t_start <= s.ts <= t_end]

        return aggregate_samples(samples, t_start, t_end)

    # -- internal --

    def _sample_loop(self) -> None:
        while True:
            with self._lock:
                if not self._running:
                    break
            self.collect()
            time.sleep(self._interval)

    @property
    def interval_ms(self) -> int:
        return int(self._interval * 1000)


# ── delta aggregation helper ─────────────────────────────────────────────────


def _bucket_and_sum_samples(
    samples: list[ResourceSample],
) -> list[dict[str, int | None]]:
    """Group *samples* by timestamp bucket, summing each metric across all PIDs.

    Two samples at the same timestamp (multiple PIDs scanned in the same
    collect() call) are summed together — this is the process-tree total.
    Returns a list of bucket dicts sorted by ts.
    """
    # Round ts to 10 µs to bucket samples from the same collect() window
    # while keeping rapid successive collect() calls in separate buckets.
    buckets: dict[int, dict[str, int | None]] = {}
    for s in samples:
        key = int(s.ts * 100_000)  # 10 µs bucket
        if key not in buckets:
            buckets[key] = {
                "ts": s.ts,
                "cpu_percent": 0,
                "rss_bytes": 0,
                "thread_count": 0,
                "read_bytes": 0,
                "write_bytes": 0,
                "rx_packets": 0,
                "tx_packets": 0,
                "has_cpu": False,
                "has_rss": False,
                "has_thread": False,
                "has_read": False,
                "has_write": False,
                "has_rx": False,
                "has_tx": False,
            }
        b = buckets[key]
        if s.cpu_percent is not None:
            b["cpu_percent"] = (b["cpu_percent"] or 0) + s.cpu_percent
            b["has_cpu"] = True
        if s.rss_bytes is not None:
            b["rss_bytes"] = (b["rss_bytes"] or 0) + s.rss_bytes
            b["has_rss"] = True
        if s.thread_count is not None:
            b["thread_count"] = (b["thread_count"] or 0) + s.thread_count
            b["has_thread"] = True
        if s.read_bytes is not None:
            b["read_bytes"] = (b["read_bytes"] or 0) + s.read_bytes
            b["has_read"] = True
        if s.write_bytes is not None:
            b["write_bytes"] = (b["write_bytes"] or 0) + s.write_bytes
            b["has_write"] = True
        if s.rx_packets is not None:
            b["rx_packets"] = (b["rx_packets"] or 0) + s.rx_packets
            b["has_rx"] = True
        if s.tx_packets is not None:
            b["tx_packets"] = (b["tx_packets"] or 0) + s.tx_packets
            b["has_tx"] = True

    result: list[dict[str, int | None]] = []
    for key in sorted(buckets):
        b = buckets[key]
        result.append({
            "ts": b["ts"],
            "cpu_percent": b["cpu_percent"] if b["has_cpu"] else None,
            "rss_bytes": b["rss_bytes"] if b["has_rss"] else None,
            "thread_count": b["thread_count"] if b["has_thread"] else None,
            "read_bytes": b["read_bytes"] if b["has_read"] else None,
            "write_bytes": b["write_bytes"] if b["has_write"] else None,
            "rx_packets": b["rx_packets"] if b["has_rx"] else None,
            "tx_packets": b["tx_packets"] if b["has_tx"] else None,
        })
    return result


def _bucket_delta(
    bucketed: list[dict[str, int | None]],
    field: str,
) -> int | None:
    """Compute last-bucket minus first-bucket delta for a cumulative *field*.

    If the delta is negative (counter wrapped), returns None.
    """
    if len(bucketed) < 1:
        return None
    first = bucketed[0].get(field)
    last = bucketed[-1].get(field)
    if first is None or last is None:
        return None
    delta = last - first
    return delta if delta >= 0 else None


def aggregate_samples(
    samples: list[ResourceSample],
    t_start: float,
    t_end: float,
) -> ResourceVector:
    """Aggregate a list of :class:`ResourceSample` records into a :class:`ResourceVector`.

    This is a pure function that encapsulates the bucket/sum/delta math so it
    can be shared between the live :class:`ProcessSampler` and the retrospective
    :func:`bind_otel_span_resources` binding path.

    Multi-PID samples at the same timestamp are summed within each bucket
    (giving the process-tree total) before peak/avg/delta are computed.

    Parameters:
        samples: All samples to aggregate — the caller is responsible for
            filtering by time window and span/session scope.
        t_start: Window start (Unix epoch seconds) — used only for
            ``cpu_time_ms`` estimation.
        t_end: Window end (Unix epoch seconds).

    Returns:
        A :class:`ResourceVector`.  If *samples* is empty, returns a
        low-confidence vector with ``missing_reason="no samples in span window"``.
    """
    if not samples:
        return ResourceVector(
            confidence="low",
            missing_reason="no samples in span window",
        )

    bucketed = _bucket_and_sum_samples(samples)
    if not bucketed:
        return ResourceVector(
            confidence="low",
            missing_reason="no valid samples in span window",
        )

    duration_ms = (t_end - t_start) * 1000.0

    # -- memory: process-tree RSS peak / average across buckets --
    rss_buckets = [b["rss_bytes"] for b in bucketed if b["rss_bytes"] is not None]
    rss_peak = max(rss_buckets) if rss_buckets else None
    rss_avg = int(sum(rss_buckets) / len(rss_buckets)) if rss_buckets else None

    # -- thread count: process-tree sum in last bucket --
    thread_buckets = [b["thread_count"] for b in bucketed if b["thread_count"] is not None]
    last_thread = thread_buckets[-1] if thread_buckets else None

    # -- CPU: tree-summed percent per bucket, then averaged across buckets --
    cpu_buckets = [b["cpu_percent"] for b in bucketed if b["cpu_percent"] is not None]
    system_percent = sum(cpu_buckets) / len(cpu_buckets) if cpu_buckets else None
    cpu_time_ms = (
        int((system_percent or 0.0) * duration_ms / 100.0)
        if system_percent is not None
        else None
    )

    # -- disk / network: tree-summed last-bucket minus first-bucket delta --
    read_bytes = _bucket_delta(bucketed, "read_bytes")
    write_bytes = _bucket_delta(bucketed, "write_bytes")
    rx_packets = _bucket_delta(bucketed, "rx_packets")
    tx_packets = _bucket_delta(bucketed, "tx_packets")

    # -- energy: estimate (display only) --
    estimated_power_w: float | None = None
    estimated_joules: float | None = None
    if system_percent is not None:
        estimated_power_w = _DEFAULT_SYSTEM_POWER_WATTS * (system_percent / 100.0)
        estimated_joules = estimated_power_w * (duration_ms / 1000.0)

    # -- liveness --
    liveness: Liveness | None = samples[-1].liveness if samples else None

    confidence: Confidence = "medium" if len(samples) >= 3 else "low"

    return ResourceVector(
        token=TokenResource(),
        memory=MemoryResource(
            process_name=None,
            rss_peak_bytes=rss_peak,
            rss_avg_bytes=rss_avg,
            thread_count=last_thread,
        ),
        cpu=CpuResource(
            system_percent=system_percent,
            cpu_time_ms=cpu_time_ms,
        ),
        energy=EnergyResource(
            estimated_power_w=estimated_power_w,
            estimated_joules=estimated_joules,
            liveness=liveness,
        ),
        disk=DiskResource(
            read_bytes=read_bytes,
            write_bytes=write_bytes,
        ),
        network=NetworkResource(
            rx_packets=rx_packets,
            tx_packets=tx_packets,
        ),
        data_source="os_process_sampler",
        confidence=confidence,
    )


# ── Real OS adapter (psutil) ─────────────────────────────────────────────────


_sampler_logger = logging.getLogger(__name__)


class PsutilAdapter:
    """Real OS adapter backed by ``psutil`` for cross-platform process sampling.

    Keeps a per-PID ``psutil.Process`` cache so ``cpu_percent()`` is called on
    the *same* object across successive ticks — psutil needs two consecutive
    calls on the same object to compute a CPU delta; calling it on a freshly
    constructed object always returns ~0.
    """

    def __init__(self) -> None:
        self._proc_cache: dict[int, "psutil.Process"] = {}

    def _get_proc(self, pid: int) -> "psutil.Process | None":
        """Return (possibly cached) ``psutil.Process`` for *pid*.

        Plan 11 review: verifies that the cached process still represents the
        same OS entity by probing ``create_time()``.  If the process has been
        replaced (PID reuse), the cached object is evicted and a fresh one is
        created.  Returns ``None`` if psutil is not available or the process
        cannot be accessed.
        """
        if psutil is None:
            return None
        if pid in self._proc_cache:
            try:
                # Probe to detect PID reuse: if the old process is gone,
                # psutil raises NoSuchProcess or ZombieProcess.
                self._proc_cache[pid].create_time()
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                self._evict(pid)
            except Exception:
                # Other errors (e.g. permission changes) — evict and retry
                self._evict(pid)
        if pid not in self._proc_cache:
            try:
                self._proc_cache[pid] = psutil.Process(pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                self._evict(pid)
                return None
        return self._proc_cache.get(pid)

    def _evict(self, pid: int) -> None:
        """Remove *pid* from the cache (called when the process is gone)."""
        self._proc_cache.pop(pid, None)

    def sample_pid(self, pid: int) -> ProcessSnapshot | None:
        if psutil is None:
            return None
        p = self._get_proc(pid)
        if p is None:
            return None
        try:
            with p.oneshot():
                cpu = p.cpu_percent()
                mem = p.memory_info()
                io = p.io_counters() if hasattr(p, "io_counters") else None
                try:
                    cmdline_val = p.cmdline()
                except Exception:
                    cmdline_val = []
                # Plan 11: collect ppid and create_time for stable process identity
                try:
                    ppid_val: int | None = p.ppid()
                except Exception:
                    ppid_val = None
                try:
                    create_time_val: float | None = p.create_time()
                except Exception:
                    create_time_val = None
                return ProcessSnapshot(
                    pid=pid,
                    ppid=ppid_val,
                    create_time=create_time_val,
                    cpu_percent=cpu,
                    rss_bytes=mem.rss if mem else None,
                    thread_count=p.num_threads(),
                    read_bytes=io.read_bytes if io else None,
                    write_bytes=io.write_bytes if io else None,
                    # psutil doesn't expose per-process network packets; the
                    # pernic-based fallback is system-wide, not per-PID.
                    rx_packets=None,
                    tx_packets=None,
                    cmdline=cmdline_val,
                )
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            self._evict(pid)
            _sampler_logger.debug("sample_pid(%d) process gone — evicted from cache", pid)
            return None
        except Exception:
            _sampler_logger.debug("sample_pid(%d) failed", pid, exc_info=True)
            return None

    def read_cwd(
        self,
        pid: int,
        expected_create_time: float,
    ) -> ProcessCwdReadResult:
        """Read cwd after verifying process identity both before and after."""
        if psutil is None or expected_create_time <= 0:
            return ProcessCwdReadResult(False, "process_cwd_unreadable")
        process = self._get_proc(pid)
        if process is None:
            return ProcessCwdReadResult(False, "process_cwd_unreadable")
        try:
            before = float(process.create_time())
            if before != expected_create_time:
                return ProcessCwdReadResult(False, "process_identity_changed")
            cwd = str(process.cwd())
            after = float(process.create_time())
            if after != expected_create_time:
                return ProcessCwdReadResult(False, "process_identity_changed")
            return ProcessCwdReadResult(True, "ok", cwd)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            self._evict(pid)
            return ProcessCwdReadResult(False, "process_cwd_unreadable")
        except Exception:
            _sampler_logger.debug("read_cwd failed")
            return ProcessCwdReadResult(False, "process_cwd_unreadable")

    def children(self, pid: int) -> list[int]:
        if psutil is None:
            return []
        p = self._get_proc(pid)
        if p is None:
            return []
        try:
            return [c.pid for c in p.children(recursive=True)]
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            self._evict(pid)
            return []
        except Exception:
            _sampler_logger.debug("children(%d) failed", pid, exc_info=True)
            return []

    def cmdline(self, pid: int) -> list[str]:
        if psutil is None:
            return []
        p = self._get_proc(pid)
        if p is None:
            return []
        try:
            return p.cmdline()
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            self._evict(pid)
            return []
        except Exception:
            _sampler_logger.debug("cmdline(%d) failed", pid, exc_info=True)
            return []


# ── PID binding resolution ───────────────────────────────────────────────────


@dataclass
class ProcessBindingResolution:
    """Result of resolving a span/process id to a PID tree with confidence."""

    pid_tree: list[int]
    binding_confidence: Literal["low", "medium", "high"]
    missing_reason: str | None = None


def resolve_pid_tree_for_span(
    process_id: int | None,
    adapter: OSAdapter,
) -> ProcessBindingResolution:
    """Resolve a span's *process_id* into a PID tree for process control.

    Performs a single liveness check via *adapter* and collects child PIDs.
    Returns a ``ProcessBindingResolution`` with appropriate confidence.

    Rules:
        - ``process_id is None`` → low confidence, ``missing_reason="no process id"``.
        - adapter cannot sample the pid → low confidence, ``missing_reason="process not alive"``.
        - pid is alive → medium confidence + pid tree including children.
        - Never raises for a missing process.

    Parameters:
        process_id: The PID to resolve, or ``None``.
        adapter: An :class:`OSAdapter` for liveness checks and child discovery.

    Returns:
        :class:`ProcessBindingResolution` — low-confidence bindings are **never**
        safe to use for ``terminate`` actions.
    """
    if process_id is None:
        return ProcessBindingResolution(
            pid_tree=[],
            binding_confidence="low",
            missing_reason="no process id",
        )

    snap = adapter.sample_pid(process_id)
    if snap is None:
        return ProcessBindingResolution(
            pid_tree=[],
            binding_confidence="low",
            missing_reason="process not alive",
        )

    children = adapter.children(process_id)
    pid_tree = [process_id] + children

    return ProcessBindingResolution(
        pid_tree=pid_tree,
        binding_confidence="medium",
    )
