import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ── Execution Token Tree core tables ──

class Session(Base):
    __tablename__ = "sessions"

    id = Column(String, primary_key=True, default=_new_id)
    source_kind = Column(String, default="jsonl_legacy", index=True)
    # Canonical agent identity (phase 3): NULL means "not enough evidence to
    # claim an agent honestly" — never defaulted, never guessed.
    agent_kind = Column(String, nullable=True)
    ingress_kind = Column(String, nullable=True)
    source_path = Column(String, nullable=True, index=True)
    trace_id = Column(String, nullable=True, index=True)
    span_id = Column(String, nullable=True)
    parent_span_id = Column(String, nullable=True)
    source_event_id = Column(String, nullable=True)
    started_at = Column(DateTime, nullable=True)
    ended_at = Column(DateTime, nullable=True)
    status = Column(String, default="unknown")
    total_input_tokens = Column(Integer, default=0)
    total_output_tokens = Column(Integer, default=0)
    total_cache_read_tokens = Column(Integer, default=0)
    total_cache_write_tokens = Column(Integer, default=0)
    total_tokens = Column(Integer, default=0)
    estimated_cost = Column(Float, default=0.0)
    created_at = Column(DateTime, default=_utcnow)
    deleted_at = Column(DateTime, nullable=True)
    analysis_input_revision = Column(Integer, nullable=False, default=0)
    # The operator's active OpenClaw intervention configuration (version,
    # enabled, finding ids, policy revision, level, scope, activation time);
    # NULL means no strong intervention is configured.
    openclaw_intervention_json = Column(JSON, nullable=True)

    turns = relationship("Turn", back_populates="session", lazy="dynamic")
    agent_runs = relationship("AgentRun", back_populates="session", lazy="dynamic")
    segments = relationship("Segment", back_populates="session", lazy="dynamic")
    api_calls = relationship("APICall", back_populates="session", lazy="dynamic")
    agent_actions = relationship("AgentAction", back_populates="session", lazy="dynamic")
    responses = relationship("Response", back_populates="session", lazy="dynamic")
    findings = relationship("Finding", back_populates="session", lazy="dynamic")


class TaoWorkConstraintDeploymentRecord(Base):
    """Reversible TaoWork constraint deployment ledger."""

    __tablename__ = "taowork_constraint_deployments"

    deployment_id = Column(String, primary_key=True)
    source_session_id = Column(
        String, ForeignKey("sessions.id"), nullable=False, index=True
    )
    status = Column(String, nullable=False)
    target_cwd = Column(Text, nullable=False)
    replaces_deployment_id = Column(
        String,
        ForeignKey("taowork_constraint_deployments.deployment_id"),
        nullable=True,
        index=True,
    )
    cwd_fingerprint = Column(String(64), nullable=False)
    evidence_source = Column(String, nullable=False)
    isolation = Column(String, nullable=False)
    anchor_evidence_json = Column(JSON, nullable=False)
    anchor_count = Column(Integer, nullable=False)
    observed_at = Column(DateTime, nullable=False)
    created_at = Column(DateTime, nullable=False)
    removed_at = Column(DateTime, nullable=True)
    failure_code = Column(String, nullable=True)

    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'active', 'removed', 'failed')",
            name="ck_taowork_constraint_deployments_status",
        ),
        CheckConstraint(
            "evidence_source = 'active_taowork_powershell'",
            name="ck_taowork_constraint_deployments_evidence_source",
        ),
        Index(
            "uq_taowork_constraint_deployments_active_session",
            "source_session_id",
            unique=True,
            sqlite_where=text("status = 'active'"),
            postgresql_where=text("status = 'active'"),
        ),
        Index(
            "uq_taowork_constraint_deployments_pending_session",
            "source_session_id",
            unique=True,
            sqlite_where=text("status = 'pending'"),
            postgresql_where=text("status = 'pending'"),
        ),
    )


class RedundancyAnalysisRun(Base):
    __tablename__ = "redundancy_analysis_runs"

    id = Column(String, primary_key=True, default=_new_id)
    session_id = Column(
        String, ForeignKey("sessions.id"), nullable=False, unique=True, index=True
    )
    status = Column(String, nullable=False, default="not_started")
    provider_available = Column(Boolean, nullable=True)
    graph_node_count = Column(Integer, default=0)
    graph_edge_count = Column(Integer, default=0)
    candidate_count = Column(Integer, default=0)
    finding_count = Column(Integer, default=0)
    undecidable_count = Column(Integer, default=0)
    error_code = Column(String, nullable=True)
    error_message = Column(Text, nullable=True)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    last_success_at = Column(DateTime, nullable=True)
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow)
    source_revision = Column(Integer, nullable=False, default=0)
    last_success_source_revision = Column(Integer, nullable=False, default=0)
    graph_revision = Column(Integer, nullable=False, default=0)
    located_revision = Column(Integer, nullable=False, default=0)
    algorithm_version = Column(String, nullable=True)
    provider_key = Column(String, nullable=True)
    analysis_metrics_json = Column(JSON, nullable=True)


class Turn(Base):
    __tablename__ = "turns"

    id = Column(String, primary_key=True, default=_new_id)
    session_id = Column(String, ForeignKey("sessions.id"), nullable=False, index=True)
    trace_id = Column(String, nullable=True)
    span_id = Column(String, nullable=True)
    parent_span_id = Column(String, nullable=True)
    source_event_id = Column(String, nullable=True)
    user_message_id = Column(String, nullable=True)
    index = Column(Integer, default=0)
    prompt_summary = Column(String, nullable=True)
    started_at = Column(DateTime, nullable=True)
    ended_at = Column(DateTime, nullable=True)
    status = Column(String, default="unknown")
    total_input_tokens = Column(Integer, default=0)
    total_output_tokens = Column(Integer, default=0)
    total_cache_read_tokens = Column(Integer, default=0)
    total_cache_write_tokens = Column(Integer, default=0)
    total_tokens = Column(Integer, default=0)
    created_at = Column(DateTime, default=_utcnow)

    session = relationship("Session", back_populates="turns")
    agent_runs = relationship("AgentRun", back_populates="turn", lazy="dynamic")
    segments = relationship("Segment", back_populates="turn", lazy="dynamic")
    api_calls = relationship("APICall", back_populates="turn", lazy="dynamic")
    agent_actions = relationship("AgentAction", back_populates="turn", lazy="dynamic")


class AgentRun(Base):
    __tablename__ = "agent_runs"

    id = Column(String, primary_key=True, default=_new_id)
    session_id = Column(String, ForeignKey("sessions.id"), nullable=False, index=True)
    turn_id = Column(String, ForeignKey("turns.id"), nullable=False, index=True)
    trace_id = Column(String, nullable=True)
    span_id = Column(String, nullable=True)
    parent_span_id = Column(String, nullable=True)
    source_event_id = Column(String, nullable=True)
    started_at = Column(DateTime, nullable=True)
    ended_at = Column(DateTime, nullable=True)
    status = Column(String, default="unknown")
    api_call_count = Column(Integer, default=0)
    action_count = Column(Integer, default=0)
    intermediate_response_count = Column(Integer, default=0)
    final_response_id = Column(String, nullable=True)
    total_tokens = Column(Integer, default=0)
    created_at = Column(DateTime, default=_utcnow)

    session = relationship("Session", back_populates="agent_runs")
    turn = relationship("Turn", back_populates="agent_runs")
    segments = relationship("Segment", back_populates="run", lazy="dynamic")
    api_calls = relationship("APICall", back_populates="run", lazy="dynamic")
    agent_actions = relationship("AgentAction", back_populates="run", lazy="dynamic")


class Segment(Base):
    __tablename__ = "segments"

    id = Column(String, primary_key=True, default=_new_id)
    session_id = Column(String, ForeignKey("sessions.id"), nullable=False, index=True)
    turn_id = Column(String, ForeignKey("turns.id"), nullable=False, index=True)
    run_id = Column(String, ForeignKey("agent_runs.id"), nullable=False, index=True)
    parent_segment_id = Column(String, ForeignKey("segments.id"), nullable=True)
    trace_id = Column(String, nullable=True)
    span_id = Column(String, nullable=True)
    parent_span_id = Column(String, nullable=True)
    source_event_id = Column(String, nullable=True)
    index = Column(Integer, default=0)
    segment_type = Column(String, nullable=False, default="unknown")
    title = Column(String, nullable=False)
    summary = Column(String, nullable=True)
    started_at = Column(DateTime, nullable=True)
    ended_at = Column(DateTime, nullable=True)
    confidence = Column(Float, default=0.0)
    boundary_source = Column(String, nullable=True)
    total_input_tokens = Column(Integer, default=0)
    total_output_tokens = Column(Integer, default=0)
    total_cache_read_tokens = Column(Integer, default=0)
    total_cache_write_tokens = Column(Integer, default=0)
    total_tokens = Column(Integer, default=0)
    estimated_waste_tokens = Column(Integer, default=0)
    resource_usage = Column(JSON, nullable=True)
    process_binding = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=_utcnow)

    session = relationship("Session", back_populates="segments")
    turn = relationship("Turn", back_populates="segments")
    run = relationship("AgentRun", back_populates="segments")
    api_calls = relationship("APICall", back_populates="segment", lazy="dynamic")
    agent_actions = relationship("AgentAction", back_populates="segment", lazy="dynamic")


class APICall(Base):
    __tablename__ = "api_calls"

    id = Column(String, primary_key=True, default=_new_id)
    session_id = Column(String, ForeignKey("sessions.id"), nullable=False, index=True)
    turn_id = Column(String, ForeignKey("turns.id"), nullable=False, index=True)
    run_id = Column(String, ForeignKey("agent_runs.id"), nullable=False, index=True)
    segment_id = Column(String, ForeignKey("segments.id"), nullable=True, index=True)
    trace_id = Column(String, nullable=True)
    span_id = Column(String, nullable=True)
    parent_span_id = Column(String, nullable=True)
    source_event_id = Column(String, nullable=True)
    message_id = Column(String, nullable=True)
    parent_message_id = Column(String, nullable=True)
    provider = Column(String, nullable=True)
    model = Column(String, nullable=True)
    stop_reason = Column(String, nullable=True)
    started_at = Column(DateTime, nullable=True)
    input_tokens = Column(Integer, default=0)
    output_tokens = Column(Integer, default=0)
    cache_read_tokens = Column(Integer, default=0)
    cache_write_tokens = Column(Integer, default=0)
    total_tokens = Column(Integer, default=0)
    thinking_summary = Column(String, nullable=True)
    text_summary = Column(String, nullable=True)
    resource_usage = Column(JSON, nullable=True)
    process_binding = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=_utcnow)

    session = relationship("Session", back_populates="api_calls")
    turn = relationship("Turn", back_populates="api_calls")
    run = relationship("AgentRun", back_populates="api_calls")
    segment = relationship("Segment", back_populates="api_calls")
    agent_actions = relationship("AgentAction", back_populates="api_call", lazy="dynamic")
    responses = relationship("Response", back_populates="api_call", lazy="dynamic")


class AgentAction(Base):
    __tablename__ = "agent_actions"

    id = Column(String, primary_key=True, default=_new_id)
    session_id = Column(String, ForeignKey("sessions.id"), nullable=False, index=True)
    turn_id = Column(String, ForeignKey("turns.id"), nullable=True, index=True)
    run_id = Column(String, ForeignKey("agent_runs.id"), nullable=True, index=True)
    segment_id = Column(String, ForeignKey("segments.id"), nullable=True, index=True)
    api_call_id = Column(String, ForeignKey("api_calls.id"), nullable=True, index=True)
    parent_action_id = Column(String, ForeignKey("agent_actions.id"), nullable=True)
    trace_id = Column(String, nullable=True)
    span_id = Column(String, nullable=True)
    parent_span_id = Column(String, nullable=True)
    source_event_id = Column(String, nullable=True)
    tool_call_id = Column(String, nullable=True)
    result_message_id = Column(String, nullable=True)
    action_type = Column(String, nullable=False)
    name = Column(String, nullable=False)
    target = Column(String, nullable=True)
    arguments_json = Column(JSON, nullable=True)
    result_summary = Column(String, nullable=True)
    started_at = Column(DateTime, nullable=True)
    ended_at = Column(DateTime, nullable=True)
    status = Column(String, default="unknown")
    error_message = Column(String, nullable=True)
    estimated_result_tokens = Column(Integer, default=0)
    input_tokens = Column(Integer, default=0)
    output_tokens = Column(Integer, default=0)
    cache_read_tokens = Column(Integer, default=0)
    cache_write_tokens = Column(Integer, default=0)
    total_tokens = Column(Integer, default=0)
    resource_usage = Column(JSON, nullable=True)
    process_binding = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=_utcnow)

    session = relationship("Session", back_populates="agent_actions")
    turn = relationship("Turn", back_populates="agent_actions")
    run = relationship("AgentRun", back_populates="agent_actions")
    segment = relationship("Segment", back_populates="agent_actions")
    api_call = relationship("APICall", back_populates="agent_actions")


class Response(Base):
    __tablename__ = "responses"

    id = Column(String, primary_key=True, default=_new_id)
    session_id = Column(String, ForeignKey("sessions.id"), nullable=False, index=True)
    turn_id = Column(String, ForeignKey("turns.id"), nullable=False, index=True)
    run_id = Column(String, ForeignKey("agent_runs.id"), nullable=False, index=True)
    segment_id = Column(String, ForeignKey("segments.id"), nullable=True, index=True)
    api_call_id = Column(String, ForeignKey("api_calls.id"), nullable=False, index=True)
    response_type = Column(String, nullable=False)
    content_summary = Column(Text, nullable=True)
    output_tokens = Column(Integer, default=0)
    is_user_visible = Column(Boolean, default=False)
    created_at = Column(DateTime, default=_utcnow)

    session = relationship("Session", back_populates="responses")
    api_call = relationship("APICall", back_populates="responses")


# ── Optimization closed-loop tables ──

class Finding(Base):
    __tablename__ = "findings"

    id = Column(String, primary_key=True, default=_new_id)
    session_id = Column(String, ForeignKey("sessions.id"), nullable=False, index=True)
    segment_id = Column(String, nullable=True, index=True)
    action_id = Column(String, nullable=True)
    finding_type = Column(String, nullable=False)
    severity = Column(String, default="medium")
    confidence = Column(Float, default=0.0)
    title = Column(String, nullable=False)
    description = Column(String, default="")
    estimated_waste_tokens = Column(Integer, default=0)
    evidence_json = Column(JSON, nullable=True)
    evidence_event_ids = Column(JSON, nullable=True)
    sequence_label = Column(String, nullable=True)
    risk_level = Column(String, default="low")
    rule_version = Column(String, nullable=True)
    created_at = Column(DateTime, default=_utcnow)

    session = relationship("Session", back_populates="findings")
    suggestions = relationship("Suggestion", back_populates="finding", lazy="dynamic")


class Suggestion(Base):
    __tablename__ = "suggestions"

    id = Column(String, primary_key=True, default=_new_id)
    finding_id = Column(String, ForeignKey("findings.id"), nullable=False, index=True)
    suggestion_type = Column(String, nullable=False)
    title = Column(String, nullable=False)
    description = Column(String, default="")
    estimated_saving_tokens = Column(Integer, default=0)
    risk_level = Column(String, default="low")
    status = Column(String, default="pending")
    created_at = Column(DateTime, default=_utcnow)

    finding = relationship("Finding", back_populates="suggestions")
    interventions = relationship("Intervention", back_populates="suggestion", lazy="dynamic")


class Intervention(Base):
    __tablename__ = "interventions"

    id = Column(String, primary_key=True, default=_new_id)
    suggestion_id = Column(String, ForeignKey("suggestions.id"), nullable=False)
    action = Column(String, nullable=False)
    actor = Column(String, default="user")
    result = Column(String, nullable=True)
    created_at = Column(DateTime, default=_utcnow)

    suggestion = relationship("Suggestion", back_populates="interventions")


class InterventionTargetRecord(Base):
    __tablename__ = "intervention_targets"

    id = Column(String, primary_key=True, default=_new_id)
    session_id = Column(String, nullable=False)
    action_identity = Column(String, nullable=False)
    finding_id = Column(String, nullable=False)
    category = Column(String, nullable=False)
    source = Column(String, nullable=False)
    deny_text = Column(Text, nullable=False)
    policy_revision = Column(String, nullable=False)
    confirmed_at = Column(DateTime, nullable=False, default=_utcnow)
    kind = Column(String, nullable=True)

    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "action_identity",
            name="uq_intervention_targets_session_action_identity",
        ),
        CheckConstraint(
            "source IN ('cancel', 'kill', 'manual')",
            name="ck_intervention_targets_source",
        ),
    )


class BehaviorPattern(Base):
    __tablename__ = "behavior_patterns"

    id = Column(String, primary_key=True, default=_new_id)
    pattern_class = Column(String, nullable=False)
    version = Column(String, default="1.0")
    description = Column(String, default="")
    detection_config_json = Column(JSON, nullable=True)
    evidence_schema_json = Column(JSON, nullable=True)
    min_confidence = Column(Float, default=0.7)
    default_intervention_level = Column(String, default="L1")
    risk_level = Column(String, default="low")
    source = Column(String, default="manual")
    enabled = Column(Boolean, default=True)
    created_at = Column(DateTime, default=_utcnow)


class InterventionPolicy(Base):
    __tablename__ = "intervention_policies"

    id = Column(String, primary_key=True, default=_new_id)
    pattern_id = Column(String, ForeignKey("behavior_patterns.id"), nullable=False)
    policy_type = Column(String, nullable=False)
    trigger_condition_json = Column(JSON, nullable=True)
    action_config_json = Column(JSON, nullable=True)
    max_triggers_per_session = Column(Integer, default=5)
    rollback_strategy = Column(String, nullable=True)
    enabled = Column(Boolean, default=True)
    created_at = Column(DateTime, default=_utcnow)


# ── OTel raw telemetry tables ──


class OtelSpan(Base):
    __tablename__ = "otel_spans"

    id = Column(String, primary_key=True, default=_new_id)
    trace_id = Column(String, nullable=False, index=True)
    span_id = Column(String, nullable=False, index=True)
    parent_span_id = Column(String, nullable=True)
    span_name = Column(String, nullable=False)
    span_kind = Column(String, nullable=True)
    start_time_unix_nano = Column(Integer, nullable=True)
    end_time_unix_nano = Column(Integer, nullable=True)
    status_code = Column(String, nullable=True)
    status_message = Column(String, nullable=True)
    attributes_json = Column(JSON, nullable=True)
    resource_attributes_json = Column(JSON, nullable=True)
    dropped_attributes_count = Column(Integer, default=0)
    events_json = Column(JSON, nullable=True)
    session_id = Column(String, nullable=True, index=True)
    turn_id = Column(String, nullable=True, index=True)
    mapped_entity_type = Column(String, nullable=True)
    mapped_entity_id = Column(String, nullable=True)
    mapper_version = Column(String, nullable=True)
    received_at = Column(DateTime, default=_utcnow)
    created_at = Column(DateTime, default=_utcnow)

    __table_args__ = (
        UniqueConstraint(
            "trace_id",
            "span_id",
            name="uq_otel_spans_trace_span",
        ),
    )


class OpenClawActionCorrelationRecord(Base):
    """Adapter-owned OpenClaw action→trace correlation ledger (phase 8A).

    The logical owner is ``OpenClawCorrelationCoordinator``; the shared core,
    other agents, Locator, Planner and Store never read or write this table.
    A pending row attests an identity for a Session that does not exist yet,
    so there is deliberately no ForeignKey to ``sessions.id``.  State shapes
    are database-enforced: only ``bound`` rows carry trace/span/bound time,
    only ``expired``/``failed`` rows carry a failure code.
    """

    __tablename__ = "openclaw_action_correlations"

    id = Column(String, primary_key=True, default=_new_id)
    session_id = Column(String, nullable=False, index=True)
    tool_call_id = Column(String, nullable=False, index=True)
    state = Column(String, nullable=False, default="pending")
    trace_id = Column(String, nullable=True)
    tool_span_id = Column(String, nullable=True)
    failure_code = Column(String, nullable=True)
    registered_at = Column(DateTime, nullable=False, default=_utcnow)
    expires_at = Column(DateTime, nullable=False)
    bound_at = Column(DateTime, nullable=True)
    # Verified before/after tool evidence for this call (and the supervised
    # execution it started); NULL for calls with no evidence.
    tool_evidence_json = Column(JSON, nullable=True)

    __table_args__ = (
        UniqueConstraint(
            "tool_call_id",
            name="uq_openclaw_action_correlations_tool_call_id",
        ),
        UniqueConstraint(
            "trace_id",
            "tool_span_id",
            name="uq_openclaw_action_correlations_trace_tool_span",
        ),
        CheckConstraint(
            "state IN ('pending', 'bound', 'expired', 'failed')",
            name="ck_openclaw_action_correlations_state",
        ),
        CheckConstraint(
            "(state = 'pending' AND trace_id IS NULL AND tool_span_id IS NULL"
            " AND bound_at IS NULL AND failure_code IS NULL)"
            " OR (state = 'bound' AND trace_id IS NOT NULL AND tool_span_id IS"
            " NOT NULL AND bound_at IS NOT NULL AND failure_code IS NULL)"
            " OR (state IN ('expired', 'failed') AND failure_code IS NOT NULL"
            " AND trace_id IS NULL AND tool_span_id IS NULL AND bound_at IS"
            " NULL)",
            name="ck_openclaw_action_correlations_state_shape",
        ),
    )


class DirectIngressDispatchRecord(Base):
    """Source-neutral direct-ingress dispatch recovery ledger (Phase 11 §1.3).

    One row per ``(session_id, agent_kind, ingress_kind)``; the four
    watermarks may only advance in the fixed order ``0 <=
    scheduler_generation <= revision_generation <= binding_generation <=
    generation``, enforced by a named database CHECK.  The ledger carries no
    TaoWork rows, no hook copy, no prompt and no action identity — only the
    replay state.  The database refuses any row that is not a direct-ingress
    enrollment; the current enrollment writes only ``hermes``/``direct``.
    """

    __tablename__ = "direct_ingress_dispatches"

    id = Column(String, primary_key=True, default=_new_id)
    session_id = Column(String, nullable=False)
    agent_kind = Column(String, nullable=False)
    ingress_kind = Column(String, nullable=False)
    generation = Column(Integer, nullable=False, default=0)
    binding_generation = Column(Integer, nullable=False, default=0)
    revision_generation = Column(Integer, nullable=False, default=0)
    scheduler_generation = Column(Integer, nullable=False, default=0)
    updated_at = Column(DateTime, nullable=False, default=_utcnow, onupdate=_utcnow)

    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "agent_kind",
            "ingress_kind",
            name="uq_direct_ingress_dispatches_session_agent_ingress",
        ),
        CheckConstraint(
            "ingress_kind = 'direct'",
            name="ck_direct_ingress_dispatches_direct_ingress",
        ),
        CheckConstraint(
            "0 <= scheduler_generation AND scheduler_generation <="
            " revision_generation AND revision_generation <= binding_generation"
            " AND binding_generation <= generation",
            name="ck_direct_ingress_dispatches_nonnegative",
        ),
    )


class OtelLog(Base):
    __tablename__ = "otel_logs"

    id = Column(String, primary_key=True, default=_new_id)
    trace_id = Column(String, nullable=True, index=True)
    span_id = Column(String, nullable=True, index=True)
    event_id = Column(String, nullable=True)
    event_sequence = Column(Integer, nullable=True)
    session_id = Column(String, nullable=True, index=True)
    log_body_json = Column(JSON, nullable=True)
    severity_text = Column(String, nullable=True)
    severity_number = Column(Integer, nullable=True)
    attributes_json = Column(JSON, nullable=True)
    resource_attributes_json = Column(JSON, nullable=True)
    time_unix_nano = Column(Integer, nullable=True)
    observed_time_unix_nano = Column(Integer, nullable=True)
    mapped_entity_type = Column(String, nullable=True)
    mapped_entity_id = Column(String, nullable=True)
    mapper_version = Column(String, nullable=True)
    identity_hash = Column(String, nullable=False, index=True)
    received_at = Column(DateTime, default=_utcnow)
    created_at = Column(DateTime, default=_utcnow)

    __table_args__ = (
        UniqueConstraint(
            "identity_hash",
            name="uq_otel_logs_identity_hash",
        ),
    )


class OtelMetric(Base):
    __tablename__ = "otel_metrics"

    id = Column(String, primary_key=True, default=_new_id)
    metric_name = Column(String, nullable=False, index=True)
    metric_description = Column(String, nullable=True)
    metric_unit = Column(String, nullable=True)
    data_type = Column(String, nullable=False)
    attributes_json = Column(JSON, nullable=True)
    resource_attributes_json = Column(JSON, nullable=True)
    value_json = Column(JSON, nullable=True)
    time_unix_nano = Column(Integer, nullable=True)
    start_time_unix_nano = Column(Integer, nullable=True)
    session_id = Column(String, nullable=True, index=True)
    identity_hash = Column(String, nullable=False, index=True)
    received_at = Column(DateTime, default=_utcnow)
    created_at = Column(DateTime, default=_utcnow)

    __table_args__ = (
        UniqueConstraint(
            "identity_hash",
            name="uq_otel_metrics_identity_hash",
        ),
    )


class TaoWorkDiagnosticEvent(Base):
    __tablename__ = "taowork_diagnostic_events"

    id = Column(String, primary_key=True, default=_new_id)
    event_id = Column(String, nullable=False, index=True)
    schema_version = Column(String, nullable=False)
    event_type = Column(String, nullable=False, index=True)
    session_id = Column(String, nullable=False, index=True)
    # Canonical direct-ingress identity (phase 3): same semantics as Session.
    agent_kind = Column(String, nullable=True)
    ingress_kind = Column(String, nullable=True)
    run_id = Column(String, nullable=True, index=True)
    turn_id = Column(String, nullable=True, index=True)
    parent_event_id = Column(String, nullable=True)
    root_event_id = Column(String, nullable=True)
    agent_id = Column(String, nullable=True)
    started_at = Column(DateTime, nullable=True)
    ended_at = Column(DateTime, nullable=True)
    duration_ms = Column(Integer, nullable=True)
    status = Column(String, nullable=False, default="unknown")
    source = Column(String, nullable=True)
    data_json = Column(JSON, nullable=True)
    raw_json = Column(JSON, nullable=False)
    identity_hash = Column(String, nullable=False, index=True)
    received_at = Column(DateTime, default=_utcnow)
    created_at = Column(DateTime, default=_utcnow)

    __table_args__ = (
        UniqueConstraint(
            "event_id",
            name="uq_taowork_diagnostic_events_event_id",
        ),
    )


class TaoWorkDiagnosticsCheckpoint(Base):
    __tablename__ = "taowork_diagnostics_checkpoints"

    id = Column(String, primary_key=True, default="default")
    discovery_path = Column(String, nullable=True)
    base_url = Column(String, nullable=True)
    schema_version = Column(String, nullable=True)
    last_started_at_ms = Column(Integer, nullable=True)
    last_event_id = Column(String, nullable=True)
    processed_count = Column(Integer, default=0)
    duplicate_count = Column(Integer, default=0)
    error_count = Column(Integer, default=0)
    status = Column(String, default="idle")
    error_message = Column(String, nullable=True)
    last_seen_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=_utcnow)
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow)


class OtelIngestionCheckpoint(Base):
    __tablename__ = "otel_ingestion_checkpoints"

    id = Column(String, primary_key=True, default=_new_id)
    signal_type = Column(String, nullable=False)
    last_received_at = Column(DateTime, nullable=True)
    last_processed_raw_id = Column(String, nullable=True)
    mapper_version = Column(String, nullable=True)
    processed_count = Column(Integer, default=0)
    dropped_count = Column(Integer, default=0)
    decode_error_count = Column(Integer, default=0)
    status = Column(String, default="idle")
    error_message = Column(String, nullable=True)
    created_at = Column(DateTime, default=_utcnow)
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow)

    __table_args__ = (
        UniqueConstraint(
            "signal_type",
            name="uq_otel_checkpoints_signal_type",
        ),
    )


# ── Ingestion checkpoint ──


class IngestionCheckpoint(Base):
    __tablename__ = "ingestion_checkpoints"

    id = Column(String, primary_key=True, default=_new_id)
    source_path = Column(String, nullable=False)
    source_fingerprint = Column(String, nullable=False, index=True)
    normalizer_name = Column(String, nullable=False)
    normalizer_version = Column(String, nullable=False)
    session_id = Column(String, ForeignKey("sessions.id"), nullable=True, index=True)
    status = Column(String, default="pending")
    last_source_line = Column(Integer, nullable=True)
    last_source_offset = Column(Integer, nullable=True)
    source_size_bytes = Column(Integer, nullable=True)
    source_mtime_ns = Column(Integer, nullable=True)
    event_count = Column(Integer, default=0)
    diagnostic_count = Column(Integer, default=0)
    unknown_event_count = Column(Integer, default=0)
    error_message = Column(String, nullable=True)
    counts_json = Column(JSON, nullable=True)
    resume_state_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=_utcnow)
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow)

    __table_args__ = (
        UniqueConstraint(
            "source_path",
            "normalizer_name",
            "normalizer_version",
            name="uq_ingestion_checkpoints_path_normalizer",
        ),
    )


class MonitoringSettings(Base):
    __tablename__ = "monitoring_settings"

    id = Column(String, primary_key=True, default="default")
    sessions_dir = Column(String, nullable=True)
    auto_import_on_startup = Column(Boolean, default=True)
    redact_sensitive = Column(Boolean, default=True)
    refresh_interval_seconds = Column(Integer, default=300)
    enable_background_monitoring = Column(Boolean, default=True)
    enable_file_watcher = Column(Boolean, default=True)
    otel_evidence_level = Column(String, default="higher")
    intervention_level = Column(String, default="L1")
    created_at = Column(DateTime, default=_utcnow)
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow)


class MonitoringScanRun(Base):
    __tablename__ = "monitoring_scan_runs"

    id = Column(String, primary_key=True, default=_new_id)
    trigger = Column(String, nullable=False)
    status = Column(String, default="running")
    root_path = Column(String, nullable=False)
    discovered_file_count = Column(Integer, default=0)
    candidate_file_count = Column(Integer, default=0)
    completed_count = Column(Integer, default=0)
    replaced_count = Column(Integer, default=0)
    skipped_count = Column(Integer, default=0)
    failed_count = Column(Integer, default=0)
    ignored_count = Column(Integer, default=0)
    started_at = Column(DateTime, nullable=False)
    finished_at = Column(DateTime, nullable=True)
    error_message = Column(String, nullable=True)
    created_at = Column(DateTime, default=_utcnow)


class ResourceSampleRecord(Base):
    """ProcessSampler 时序采样原始点，用于后续峰值/均值/liveness 解释。"""
    __tablename__ = "resource_samples"

    id = Column(String, primary_key=True, default=_new_id)
    span_id = Column(String, nullable=False, index=True)
    span_type = Column(String, nullable=False)
    session_id = Column(String, nullable=False, index=True)
    ts = Column(Float, nullable=False)
    pid = Column(Integer, nullable=False)
    cpu_percent = Column(Float, nullable=True)
    rss_bytes = Column(Integer, nullable=True)
    thread_count = Column(Integer, nullable=True)
    liveness = Column(String, nullable=True)
    read_bytes = Column(Integer, nullable=True)
    write_bytes = Column(Integer, nullable=True)
    rx_packets = Column(Integer, nullable=True)
    tx_packets = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=_utcnow)


# ── Causal behavior graph persistence ──


class BehaviorNodeRecord(Base):
    """Persisted behavior node for the causal behavior graph."""

    __tablename__ = "behavior_nodes"

    id = Column(String, primary_key=True, default=_new_id)
    node_id = Column(String, nullable=False, index=True)
    session_id = Column(String, nullable=False, index=True)
    kind = Column(String, nullable=False)
    node_mode = Column(String, nullable=False)
    what = Column(Text, nullable=True)
    entity_keys = Column(JSON, nullable=True)
    source_refs = Column(JSON, nullable=True)
    primary_span_id = Column(String, nullable=True, index=True)
    trace_ids = Column(JSON, nullable=True)
    when_start = Column(Float, nullable=False)
    when_end = Column(Float, nullable=False)
    resource_usage = Column(JSON, nullable=True)
    status = Column(String, nullable=True, default="unknown")
    confidence = Column(Float, nullable=False, default=1.0)
    created_at = Column(DateTime, default=_utcnow)

    __table_args__ = (UniqueConstraint("session_id", "node_id"),)


class CausalEdgeRecord(Base):
    """Persisted causal edge for the causal behavior graph."""

    __tablename__ = "causal_edges"

    id = Column(String, primary_key=True, default=_new_id)
    edge_id = Column(String, nullable=False, index=True)
    session_id = Column(String, nullable=False, index=True)
    source_node_id = Column(String, nullable=False, index=True)
    target_node_id = Column(String, nullable=False, index=True)
    edge_type = Column(String, nullable=False)
    source_confidence = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)
    direction_reason = Column(Text, nullable=True)
    evidence_keys = Column(JSON, nullable=True)
    rule_id = Column(String, nullable=True)
    created_at = Column(DateTime, default=_utcnow)

    __table_args__ = (UniqueConstraint("session_id", "edge_id"),)


# ── Causal chain knowledge base ──


class CausalChainPattern(Base):
    """Causal chain pattern stored in the knowledge base.

    Each row is a distinct bad-behavior chain abstracted from one or more
    sessions.  Patterns are queried by current-state Harness to find
    matching running spans.
    """

    __tablename__ = "causal_chain_patterns"

    id = Column(String, primary_key=True, default=_new_id)
    chain_signature = Column(String, nullable=False, index=True)
    pattern_class = Column(String, nullable=False, index=True)
    verdict = Column(String, nullable=False)
    verdict_confidence = Column(Float, nullable=False, default=0.5)
    resource_profile = Column(JSON, nullable=True)
    nodes_to_clear = Column(JSON, nullable=True)
    prompt_hint = Column(Text, nullable=True)
    hook_rule = Column(Text, nullable=True)
    l1_l5_config = Column(Text, nullable=True)
    root_prompt_summary = Column(String, nullable=True)
    chain_summary = Column(String, nullable=True)
    occurrence_count = Column(Integer, default=1)
    first_seen_session_id = Column(String, nullable=True, index=True)
    last_seen_session_id = Column(String, nullable=True)
    observed_sessions = Column(JSON, nullable=True)
    false_positive_count = Column(Integer, default=0)
    enabled = Column(Boolean, default=True)
    # Set only when every contribution agrees on one kind; mixed or unknown
    # stays NULL (each nodes_to_clear entry carries its own kind).
    kind = Column(String, nullable=True)
    created_at = Column(DateTime, default=_utcnow)
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow)

    __table_args__ = (UniqueConstraint("chain_signature"),)


class CausalChainOutcome(Base):
    """Intervention outcome recorded for a causal chain pattern.

    Tracks what happened when a pattern was acted upon — killed, denied,
    injected, or allowed — and whether it was a false positive.
    """

    __tablename__ = "causal_chain_outcomes"

    id = Column(String, primary_key=True, default=_new_id)
    pattern_id = Column(
        String, ForeignKey("causal_chain_patterns.id"), nullable=False, index=True
    )
    session_id = Column(String, nullable=False, index=True)
    span_id = Column(String, nullable=True)
    outcome = Column(String, nullable=False)
    operation_id = Column(String, nullable=True, unique=True, index=True)
    is_false_positive = Column(Boolean, default=False)
    estimated_reduced_tokens = Column(Integer, nullable=True)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=_utcnow)


# ── Redundancy locator findings ──


class CleanupRequestRecord(Base):
    """Persistent ownership request for one preview cleanup action."""

    __tablename__ = "cleanup_requests"

    request_id = Column(String, primary_key=True, default=_new_id)
    session_id = Column(String, ForeignKey("sessions.id"), nullable=False, index=True)
    preview_id = Column(String, nullable=False)
    state = Column(String, nullable=False, default="requested")
    expires_at = Column(DateTime, nullable=False)
    created_at = Column(DateTime, nullable=False, default=_utcnow)
    settled_at = Column(DateTime, nullable=True)

    __table_args__ = (
        UniqueConstraint("preview_id", name="uq_cleanup_requests_preview_id"),
        CheckConstraint(
            "state IN ('requested', 'active', 'settled')",
            name="ck_cleanup_requests_state",
        ),
    )


class SupervisedExecutionRecord(Base):
    """A process owned by the supervised cleanup MCP execution path."""

    __tablename__ = "supervised_executions"

    execution_id = Column(String, primary_key=True, default=_new_id)
    session_id = Column(String, ForeignKey("sessions.id"), nullable=False)
    action_identity = Column(String(64), nullable=False)
    core_action_identity = Column(String(64), nullable=True)
    pid = Column(Integer, nullable=True)
    process_create_time = Column(Float, nullable=True)
    state = Column(String, nullable=False, default="running")
    heartbeat_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)

    __table_args__ = (
        CheckConstraint(
            "state IN ('running', 'completed', 'cancelled', 'failed')",
            name="ck_supervised_executions_state",
        ),
        Index(
            "ix_supervised_executions_session_action_identity",
            "session_id",
            "action_identity",
        ),
    )


class AgentSdkActiveTurnRecord(Base):
    """A leased Agent SDK generation turn eligible for D2 interruption."""

    __tablename__ = "agent_sdk_active_turns"

    active_turn_id = Column(String, primary_key=True, default=_new_id)
    session_id = Column(String, ForeignKey("sessions.id"), nullable=False)
    host_turn_id = Column(String, nullable=False)
    action_identity = Column(String(64), nullable=False)
    state = Column(String, nullable=False, default="active")
    lease_until = Column(DateTime, nullable=False)
    registered_at = Column(DateTime, nullable=False, default=_utcnow)
    renewed_at = Column(DateTime, nullable=False, default=_utcnow)
    closed_at = Column(DateTime, nullable=True)

    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "host_turn_id",
            name="uq_agent_sdk_active_turns_session_host_turn",
        ),
        CheckConstraint(
            "state IN ('active', 'closed', 'expired')",
            name="ck_agent_sdk_active_turns_state",
        ),
        CheckConstraint(
            "(state = 'active' AND closed_at IS NULL) OR "
            "(state IN ('closed', 'expired') AND closed_at IS NOT NULL)",
            name="ck_agent_sdk_active_turns_terminal_time",
        ),
        Index(
            "ix_agent_sdk_active_turns_claim_lookup",
            "session_id",
            "host_turn_id",
            "action_identity",
            "state",
            "lease_until",
        ),
    )


class CleanupTargetRecord(Base):
    """A cleanup target whose ownership is claimed by B1, B2, or D2."""

    __tablename__ = "cleanup_targets"

    target_id = Column(String, primary_key=True, default=_new_id)
    request_id = Column(
        String,
        ForeignKey("cleanup_requests.request_id"),
        nullable=False,
        index=True,
    )
    # The cleanup service validates findings against the request session; this
    # cannot be a DB FK because redundancy_findings is outside the Alembic chain.
    finding_id = Column(String, nullable=False, index=True)
    target_kind = Column(String, nullable=False)
    source_tool_use_id = Column(String, nullable=True)
    action_identity = Column(String(64), nullable=False)
    supervised_execution_id = Column(
        String,
        ForeignKey("supervised_executions.execution_id"),
        nullable=True,
        index=True,
    )
    host_turn_id = Column(String, nullable=True)
    observed_lifecycle = Column(String, nullable=True)
    state = Column(String, nullable=False, default="pending")
    claimed_by = Column(String, nullable=True)
    claim_token = Column(String, nullable=True)
    lease_until = Column(DateTime, nullable=True)
    completion_id = Column(String, nullable=True)
    outcome = Column(String, nullable=True)
    failure_reason = Column(Text, nullable=True)

    __table_args__ = (
        UniqueConstraint(
            "request_id",
            "finding_id",
            name="uq_cleanup_targets_request_finding",
        ),
        UniqueConstraint("completion_id", name="uq_cleanup_targets_completion_id"),
        CheckConstraint(
            "target_kind IN ('tool_execution', 'generation')",
            name="ck_cleanup_targets_target_kind",
        ),
        CheckConstraint(
            "state IN ('pending', 'claimed', 'completed', 'expired', 'failed')",
            name="ck_cleanup_targets_state",
        ),
        CheckConstraint(
            "claimed_by IN ('B1', 'B2', 'D2')",
            name="ck_cleanup_targets_claimed_by",
        ),
        Index(
            "ix_cleanup_targets_b1_lookup",
            "source_tool_use_id",
            "action_identity",
            "request_id",
        ),
        Index(
            "ix_cleanup_targets_d2_lookup",
            "host_turn_id",
            "action_identity",
            "request_id",
        ),
    )


class RedundancyFindingRecord(Base):
    """Persisted redundant-node finding from the redundancy locator.

    One row per (session_id, node_id) flagged as redundant by
    ``src.engine.detection.redundancy``.  Feeds the future kill step (not
    in scope here) and the ``CausalChainPattern`` knowledge base.
    """

    __tablename__ = "redundancy_findings"

    id = Column(String, primary_key=True, default=_new_id)
    session_id = Column(String, nullable=False, index=True)
    node_id = Column(String, nullable=False, index=True)
    span_id = Column(String, nullable=True)
    pid = Column(Integer, nullable=True)
    category = Column(String, nullable=False)
    decided_by = Column(String, nullable=True)
    criteria = Column(JSON, nullable=True)
    evidence = Column(JSON, nullable=True)
    chain_signature = Column(String, nullable=True, index=True)
    wasted_tokens = Column(Integer, nullable=True)
    rationale = Column(Text, nullable=True)
    kind = Column(String, nullable=True)
    created_at = Column(DateTime, default=_utcnow)

    __table_args__ = (UniqueConstraint("session_id", "node_id"),)


class RedundancyDecisionCacheRecord(Base):
    """Semantic decision cache for redundancy analysis.

    Caches REDUNDANT / NOT_REDUNDANT verdicts keyed by
    ``(session_id, node_id)``.  CANNOT_DECIDE and transport failures are
    never cached.
    """

    __tablename__ = "redundancy_decision_cache"

    id = Column(String, primary_key=True, default=_new_id)
    session_id = Column(String, nullable=False, index=True)
    node_id = Column(String, nullable=False)
    decision_fingerprint = Column(String, nullable=False, index=True)
    verdict = Column(String, nullable=False)
    redundant_node_ids_json = Column(JSON, nullable=True)
    category = Column(String, nullable=True)
    decided_by = Column(String, nullable=True)
    rationale = Column(Text, nullable=True)
    provider_key = Column(String, nullable=True)
    policy_version = Column(String, nullable=True)
    kind = Column(String, nullable=True)
    created_at = Column(DateTime, default=_utcnow)
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow)

    __table_args__ = (
        UniqueConstraint("session_id", "node_id"),
    )


class RedundancyIntentChecklistRecord(Base):
    """Persisted intent-checklist derivation cache.

    Avoids re-deriving the same checklist for identical intent prefixes.
    Keyed by ``(session_id, intent_prefix_hash, provider_key, prompt_version)``.
    """

    __tablename__ = "redundancy_intent_checklists"

    id = Column(String, primary_key=True, default=_new_id)
    session_id = Column(String, nullable=False, index=True)
    intent_prefix_hash = Column(String, nullable=False)
    checklist_json = Column(JSON, nullable=True)
    provider_key = Column(String, nullable=False, default="")
    prompt_version = Column(String, nullable=False, default="")
    created_at = Column(DateTime, default=_utcnow)
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow)

    __table_args__ = (
        UniqueConstraint(
            "session_id", "intent_prefix_hash", "provider_key", "prompt_version"
        ),
    )


class RedundancyFindingContributionRecord(Base):
    """Per-source-candidate finding contribution.

    Decouples "which source candidate produced which target findings" from
    the materialized ``RedundancyFindingRecord`` so that incremental
    re-judgment of a single source candidate can atomically replace or
    remove only *its* contributions without affecting materialized findings
    that are still supported by other source contributions.
    """

    __tablename__ = "redundancy_finding_contributions"

    id = Column(String, primary_key=True, default=_new_id)
    session_id = Column(String, nullable=False, index=True)
    source_candidate_node_id = Column(String, nullable=False)
    target_node_id = Column(String, nullable=False, index=True)
    decision_fingerprint = Column(String, nullable=True)
    category = Column(String, nullable=True)
    decided_by = Column(String, nullable=True)
    criteria_json = Column(JSON, nullable=True)
    evidence_json = Column(JSON, nullable=True)
    chain_signature = Column(String, nullable=True)
    wasted_tokens = Column(Integer, nullable=True)
    rationale = Column(Text, nullable=True)
    kind = Column(String, nullable=True)
    created_at = Column(DateTime, default=_utcnow)
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow)

    __table_args__ = (
        UniqueConstraint("session_id", "source_candidate_node_id", "target_node_id"),
    )


class CausalChainPatternContributionRecord(Base):
    """Per-source pattern contribution for the causal-chain knowledge base.

    Each (chain_signature, session_id, source_kind, source_key) tuple
    records one source's contribution to a KB pattern.  Historical locator
    and realtime guard write through the same repository; the materialized
    ``CausalChainPattern`` row is rebuilt from all active contributions.
    """

    __tablename__ = "causal_chain_pattern_contributions"

    id = Column(String, primary_key=True, default=_new_id)
    chain_signature = Column(String, nullable=False, index=True)
    session_id = Column(String, nullable=False, index=True)
    source_kind = Column(String, nullable=False)
    source_key = Column(String, nullable=False)
    payload_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=_utcnow)
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow)

    __table_args__ = (
        UniqueConstraint(
            "chain_signature", "session_id", "source_kind", "source_key"
        ),
    )
