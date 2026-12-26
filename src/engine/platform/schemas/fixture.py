from typing import Any, Literal

from pydantic import BaseModel, Field

# ── Usage format variant and consistency status ──

UsageFormatVariant = Literal["real_short", "legacy_tokens", "mixed", "unknown"]
UsageConsistencyStatus = Literal["matched", "computed_missing_raw_total", "mismatch"]


# ── NormalizedUsage: fixture-layer usage normalization result ──

class NormalizedUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    total_tokens: int = 0
    raw_total_tokens: int | None = None
    raw_cost: dict[str, int | float] | None = None
    format_variant: UsageFormatVariant = "unknown"
    consistency_status: UsageConsistencyStatus = "computed_missing_raw_total"


# ── OpenClaw usage field maps ──

# Real TBKY short fields (input/output/cacheRead/cacheWrite)
OPENCLAW_SHORT_USAGE_FIELD_MAP: list[tuple[str, str]] = [
    ("input", "input_tokens"),
    ("output", "output_tokens"),
    ("cacheRead", "cache_read_tokens"),
    ("cacheWrite", "cache_write_tokens"),
]

# Legacy synthetic fields (inputTokens/outputTokens/cacheReadTokens/cacheWriteTokens)
OPENCLAW_LEGACY_USAGE_FIELD_MAP: list[tuple[str, str]] = [
    ("inputTokens", "input_tokens"),
    ("outputTokens", "output_tokens"),
    ("cacheReadTokens", "cache_read_tokens"),
    ("cacheWriteTokens", "cache_write_tokens"),
]

# Combined map for backward compat (legacy only; short fields handled separately)
OPENCLAW_USAGE_FIELD_MAP: list[tuple[str, str]] = OPENCLAW_LEGACY_USAGE_FIELD_MAP.copy()


def normalize_openclaw_usage_for_fixture(usage: dict[str, Any]) -> NormalizedUsage:
    """Normalize OpenClaw usage dict into a fixture-layer NormalizedUsage.

    Rules:
    - Short fields (input/output/cacheRead/cacheWrite) take priority over legacy fields.
    - total_tokens is always computed as the sum of the four token components.
    - usage.totalTokens is preserved as raw_total_tokens for consistency checking.
    - raw cost is preserved as-is; never used for estimation.
    """
    has_short = any(usage.get(k) is not None for k, _ in OPENCLAW_SHORT_USAGE_FIELD_MAP)
    has_legacy = any(usage.get(k) is not None for k, _ in OPENCLAW_LEGACY_USAGE_FIELD_MAP)

    if has_short and has_legacy:
        format_variant: UsageFormatVariant = "mixed"
    elif has_short:
        format_variant = "real_short"
    elif has_legacy:
        format_variant = "legacy_tokens"
    else:
        format_variant = "unknown"

    # Pick the active field map: short fields take priority
    active_map = OPENCLAW_SHORT_USAGE_FIELD_MAP if has_short else OPENCLAW_LEGACY_USAGE_FIELD_MAP

    components: dict[str, int] = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
    }
    for src, dst in active_map:
        val = usage.get(src)
        if isinstance(val, (int, float)):
            components[dst] = int(val)

    total_tokens = (
        components["input_tokens"]
        + components["output_tokens"]
        + components["cache_read_tokens"]
        + components["cache_write_tokens"]
    )

    raw_total = usage.get("totalTokens")
    raw_total_tokens: int | None = int(raw_total) if isinstance(raw_total, (int, float)) else None

    if raw_total_tokens is None:
        consistency_status: UsageConsistencyStatus = "computed_missing_raw_total"
    elif raw_total_tokens == total_tokens:
        consistency_status = "matched"
    else:
        consistency_status = "mismatch"

    raw_cost = usage.get("cost")
    raw_cost_val: dict[str, int | float] | None = raw_cost if isinstance(raw_cost, dict) else None

    return NormalizedUsage(
        input_tokens=components["input_tokens"],
        output_tokens=components["output_tokens"],
        cache_read_tokens=components["cache_read_tokens"],
        cache_write_tokens=components["cache_write_tokens"],
        total_tokens=total_tokens,
        raw_total_tokens=raw_total_tokens,
        raw_cost=raw_cost_val,
        format_variant=format_variant,
        consistency_status=consistency_status,
    )


# ── Fixture Manifest ──

class FixtureManifestItem(BaseModel):
    id: str
    title: str
    path: str
    expected_path: str = ""
    format: Literal["jsonl", "otel_canonical_json"]
    source_kind: Literal[
        "synthetic_sanitized", "real_sanitized", "otel_claude_code", "otel_openclaw"
    ]
    scenario: Literal["single_turn", "multi_turn", "edge_cases", "subagent_lifecycle"]
    sanitized: bool
    covers: list[str] = Field(min_length=1)
    notes: str = ""


class FixtureManifest(BaseModel):
    version: str
    fixtures: list[FixtureManifestItem] = Field(min_length=1)


# ── OTel canonical JSON fixture schemas ──

class OtelSpanFixtureRecord(BaseModel):
    """A single decoded OTel span in canonical JSON fixture format."""

    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    name: str
    kind: int = 1
    start: int = 0
    end: int = 0
    status: int = 0
    resource: dict = Field(default_factory=dict)
    scope: str = ""
    attributes: dict = Field(default_factory=dict)


class OtelTraceFixture(BaseModel):
    """A complete OTel trace fixture: a list of span records sharing one trace_id."""

    spans: list[OtelSpanFixtureRecord] = Field(min_length=1)

    @property
    def trace_id(self) -> str:
        return self.spans[0].trace_id

    @property
    def root_spans(self) -> list[OtelSpanFixtureRecord]:
        return [s for s in self.spans if s.parent_span_id is None]


# ── Token totals ──

class FixtureTokenTotals(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    total_tokens: int = 0

    def add_openclaw_usage(self, usage: dict[str, Any]) -> None:
        """Add an OpenClaw usage dict, normalizing via normalize_openclaw_usage_for_fixture.

        total_tokens is always the sum of the four token components (validated against raw total).
        """
        normalized = normalize_openclaw_usage_for_fixture(usage)
        self.input_tokens += normalized.input_tokens
        self.output_tokens += normalized.output_tokens
        self.cache_read_tokens += normalized.cache_read_tokens
        self.cache_write_tokens += normalized.cache_write_tokens
        self.total_tokens += normalized.total_tokens


# ── Tree shape ──

class FixtureTreeShape(BaseModel):
    has_session: bool = True
    min_turns: int = 1
    min_agent_runs: int = 1
    min_segments: int = 1
    min_api_calls: int = 1
    min_actions: int = 1
    min_responses: int = 1


# ── Pattern class hint (maps to architecture §2.3 five waste pattern classes) ──

FixturePatternClassHint = Literal[
    "repeated_read",
    "low_benefit_call",
    "wide_context",
    "over_interaction",
    "behavior_loop",
    "blind_retry",
    "shell_loop",
]

# ── Redundancy candidate (expected facts, NOT final judgements) ──

FixtureInterventionGranularity = Literal[
    "complete_action",
    "action_parameter",
    "action_result",
    "subsequent_behavior",
    "policy_memory",
]


class FixtureExpectedRedundancyCandidate(BaseModel):
    pattern_hint: str
    redundancy_type: Literal[
        "result_equivalent_redundancy",
        "causal_no_contribution_redundancy",
        "overwide_encoding_redundancy",
        "exploratory_path_redundancy",
    ]
    pattern_class_hint: FixturePatternClassHint | None = None
    intervention_object_granularity: FixtureInterventionGranularity
    evidence_kind: str
    expected_confidence_band: Literal["low", "medium", "high"]
    deletion_or_replacement_risk: Literal["low", "medium", "high"] = "low"


# ── Expected summary ──

class FixtureExpectedSummary(BaseModel):
    fixture_id: str
    format: Literal["jsonl"]
    expected_session_count: int = 1
    expected_turn_count: int = 1
    expected_api_call_count: int = 0
    expected_action_count: int = 0
    expected_response_count: int = 0
    expected_unknown_event_count: int = 0
    expected_token_totals: FixtureTokenTotals = Field(default_factory=FixtureTokenTotals)
    expected_action_types: list[str] = Field(default_factory=list)
    expected_redundancy_candidates: list[FixtureExpectedRedundancyCandidate] = Field(
        default_factory=list
    )
    expected_intervention_object_granularities: list[FixtureInterventionGranularity] = Field(
        default_factory=list
    )
    expected_lifecycle_events: list[str] = Field(default_factory=list)
    expected_tree_shape: FixtureTreeShape = Field(default_factory=FixtureTreeShape)
