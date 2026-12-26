import asyncio
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.engine.agent_adapters.hermes import (
    HermesIngressCoordinator,
    register_hermes_route,
)
from src.engine.agent_adapters.openclaw import register_openclaw_route
from src.engine.agent_adapters.openclaw_correlation import (
    OpenClawCorrelationCoordinator,
)
from src.engine.agent_adapters.registry import AgentAdapterRegistry
from src.engine.collection.ingestion.otel_persistence import advance_analysis_revisions
from src.engine.collection.monitoring.orphan_process_scanner import (
    PsutilOrphanProcessScanner,
)
from src.engine.collection.monitoring.process_sampler import PsutilAdapter
from src.engine.collection.monitoring.service import MonitoringService
from src.engine.collection.monitoring.session_resource_monitor import (
    SessionResourceMonitor,
)
from src.engine.detection.redundancy.client_service import RedundancyClientService
from src.engine.detection.redundancy.realtime.live_action_registry import (
    LiveActionRegistry,
)
from src.engine.detection.redundancy.realtime.snapshot import PsutilProcessProbe
from src.engine.mining.causal.analysis_provider import DeepSeekProvider
from src.engine.mining.causal.history_service import HistoryAnalysisScheduler
from src.engine.platform.api.router import api_router
from src.engine.platform.api.telemetry import receiver_router
from src.engine.platform.enterprise_trace_runtime import (
    create_enterprise_trace_capture_service,
)
from src.engine.platform.foundation.config import Settings
from src.engine.platform.foundation.error_handlers import (
    AppError,
    app_error_handler,
    general_exception_handler,
)
from src.engine.platform.foundation.runtime_settings import read_hermes_context_mode
from src.engine.platform.runtime import configure_windows_event_loop_policy
from src.engine.platform.storage.database import SessionLocal
from src.harness.process_controller import OsProcessAdapter, ProcessController

# Must run before Uvicorn creates its event loop.  The Windows proactor loop
# can tear down the listener on transient OTLP/client disconnects (WinError
# 64), leaving the Python process alive but the HTTP service unreachable.
configure_windows_event_loop_policy(asyncio_module=asyncio)


def create_app(
    *,
    monitoring_session_factory=None,
    enable_startup_scan: bool = True,
    enable_background_monitoring: bool = True,
    enable_file_watcher: bool = True,
    enterprise_trace_capture_service_factory=None,
) -> FastAPI:
    session_factory = monitoring_session_factory or SessionLocal
    bridge_settings = Settings()
    marklong_flavor = bridge_settings.flavor == "marklong"
    if marklong_flavor:
        # 交付形态只跑盒子桥接：本机 OpenClaw 会话监视一律不启。
        enable_startup_scan = False
        enable_background_monitoring = False
        enable_file_watcher = False
    if "TOKEN_TOOL_HERMES_CONTEXT_MODE" not in os.environ:
        # 显式设了环境变量的场合（对照实验就是这么跑的）以环境变量为准，
        # 没设才把用户上次拨的开关读回来。
        bridge_settings.hermes_context_mode = read_hermes_context_mode(
            bridge_settings.hermes_context_mode
        )
    monitoring_service = MonitoringService(session_factory)
    if enterprise_trace_capture_service_factory is None:
        enterprise_trace_capture_service_factory = create_enterprise_trace_capture_service
    try:
        enterprise_trace_capture_service = enterprise_trace_capture_service_factory(
            bridge_settings
        )
        attach_session_factory = getattr(
            enterprise_trace_capture_service,
            "set_db_session_factory",
            None,
        )
        if callable(attach_session_factory):
            attach_session_factory(session_factory)
    except Exception:  # noqa: BLE001 - optional Trace setup must not block LongWork.
        enterprise_trace_capture_service = None

    # Plan 11 Task 11: create one process-wide live action registry
    live_action_registry = LiveActionRegistry(
        orphan_process_scanner=PsutilOrphanProcessScanner() if os.name == "nt" else None,
    )

    session_resource_monitor = SessionResourceMonitor(
        adapter=PsutilAdapter(),
        session_factory=session_factory,
        observer=live_action_registry.observe_process_tree,
    )
    live_action_registry.set_action_process_owner(
        claim=session_resource_monitor.claim_action_process,
        release=session_resource_monitor.release_action_process,
    )

    # P1-1: wire causal chain analysis scheduler so completed/replaced
    # sessions are automatically analysed for high-resource/redundant chains.
    # Phase 7: the Hermes route lives on this caller-owned registry — one
    # two-sided adapter, registered once, injected into the analysis service.
    agent_adapter_registry = AgentAdapterRegistry()
    hermes_adapter = register_hermes_route(agent_adapter_registry)
    # Phase 8: the OpenClaw two-sided route lives on the same caller-owned
    # registry, and the analysis service gets exactly this instance.
    openclaw_adapter = register_openclaw_route(agent_adapter_registry)
    redundancy_service = RedundancyClientService(
        provider_factory=DeepSeekProvider,
        live_action_registry=live_action_registry,
        root_binding_resolver=session_resource_monitor.resolve_root,
        controller_factory=lambda: ProcessController(OsProcessAdapter(), timeout=0.5),
        probe_factory=PsutilProcessProbe,
        hermes_adapter=hermes_adapter,
        openclaw_adapter=openclaw_adapter,
    )
    causal_scheduler = HistoryAnalysisScheduler(session_factory, redundancy_service)

    # Phase 8A: one bare correlation coordinator. The receiver and the bridge
    # resolve it from app state; it holds no app, HTTP, scheduler or thread.
    openclaw_correlation_coordinator = OpenClawCorrelationCoordinator()

    # Phase 7: Hermes ingress has its own coordinator (direct binder →
    # revision advance → scheduler).
    hermes_ingress_coordinator = HermesIngressCoordinator(
        session_factory=session_factory,
        advance_revisions=advance_analysis_revisions,
        scheduler_submit=causal_scheduler.submit,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.monitoring_service = monitoring_service
        app.state.hermes_adapter = hermes_adapter
        app.state.hermes_ingress_coordinator = hermes_ingress_coordinator
        app.state.openclaw_adapter = openclaw_adapter
        app.state.openclaw_correlation_coordinator = openclaw_correlation_coordinator
        app.state.enterprise_trace_capture_service = enterprise_trace_capture_service
        app.state.settings = bridge_settings
        app.state.causal_scheduler = causal_scheduler
        app.state.session_resource_monitor = session_resource_monitor
        app.state.redundancy_service = redundancy_service
        app.state.live_action_registry = live_action_registry  # Plan 11 Task 11
        if enable_background_monitoring:
            monitoring_service.start_background_monitoring()
        if enable_file_watcher:
            monitoring_service.start_file_watcher()
        if enable_startup_scan:
            monitoring_service.schedule_startup_scan()
        causal_scheduler.start()
        # Phase 11 §1.3: immediately after the scheduler is live, drain the
        # Hermes dispatch ledger — recover_pending() replays every incomplete
        # hermes/direct row through the same coordinator.  A failure here is
        # a startup failure: the app is never marked ready with un-drained
        # post-commit work behind it.
        hermes_ingress_coordinator.recover_pending()
        enterprise_trace_started = False
        if enterprise_trace_capture_service is not None:
            try:
                enterprise_trace_capture_service.start()
                enterprise_trace_started = True
            except Exception:  # noqa: BLE001 - Trace failure cannot stop LongWork.
                app.state.enterprise_trace_capture_service = None
        try:
            yield
        finally:
            cleanup_errors: list[BaseException] = []

            def cleanup(action) -> None:
                try:
                    action()
                except BaseException as exc:  # noqa: BLE001 - cleanup must aggregate all failures.
                    cleanup_errors.append(exc)

            cleanup(session_resource_monitor.stop_all)
            cleanup(lambda: causal_scheduler.stop(timeout=125.0))
            cleanup(redundancy_service.close)
            cleanup(live_action_registry.clear)
            if enterprise_trace_started:
                cleanup(enterprise_trace_capture_service.stop)
            cleanup(monitoring_service.stop_file_watcher)
            cleanup(monitoring_service.stop_background_monitoring)
            if cleanup_errors:
                raise cleanup_errors[0]

    app = FastAPI(
        title="Token Monitoring & Optimization Tool",
        description="Token consumption visibility, anomaly detection, and optimization suggestions",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.monitoring_service = monitoring_service
    app.state.hermes_adapter = hermes_adapter
    app.state.hermes_ingress_coordinator = hermes_ingress_coordinator
    app.state.openclaw_adapter = openclaw_adapter
    app.state.openclaw_correlation_coordinator = openclaw_correlation_coordinator
    app.state.enterprise_trace_capture_service = enterprise_trace_capture_service
    app.state.settings = bridge_settings
    app.state.causal_scheduler = causal_scheduler
    app.state.session_resource_monitor = session_resource_monitor
    app.state.redundancy_service = redundancy_service
    app.state.live_action_registry = live_action_registry

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "http://127.0.0.1:3333"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.add_exception_handler(AppError, app_error_handler)
    app.add_exception_handler(Exception, general_exception_handler)

    app.include_router(api_router)
    app.include_router(receiver_router)

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "capabilities": ["desktop_live_v2"],
        }

    return app


app = create_app()
