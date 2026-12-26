"""Incremental E5–E8 edges kept outside the legacy graph readers."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from src.engine.modeling.graph.edges import CausalEdge, SpecEdgeStore
from src.engine.modeling.graph.events import AgentEvent
from src.engine.modeling.graph.facts import GraphFacts, result_outcome
from src.engine.modeling.graph.indexes import ResourceAccess
from src.engine.modeling.observation.actions import AdaptedCall
from src.engine.modeling.observation.records import PendingCall
from src.engine.semantics.message_origin import is_human_message

if TYPE_CHECKING:
    from src.engine.modeling.graph.direct_agent import DirectGraphDialect


VALUE_TEXT_LIMIT = 200_000
VALUE_MIN_LENGTH = 8
VALUE_SOURCE_LIMIT = 5
VALUES_PER_EDGE_LIMIT = 5
_VALUE_WORD = re.compile(r"""[^\s"'`<>()\[\]{},;=]+""")


def _value_words(text: str):
    for word in _VALUE_WORD.findall(text):
        if len(word) >= VALUE_MIN_LENGTH and any(
                character in "/\\._:-" or character.isdigit() for character in word):
            yield word


def _string_leaves(value: Any):
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            yield item
        elif isinstance(item, Mapping):
            pending.extend(reversed(list(item.values())))
        elif isinstance(item, (list, tuple)):
            pending.extend(reversed(item))


def _region(previous, current) -> str | None:
    if previous is None and current is None:
        return None
    for span in (previous, current):
        if span is not None and (
            not isinstance(span, (tuple, list)) or len(span) != 2
            or not isinstance(span[0], int)
            or (span[1] is not None and not isinstance(span[1], int))
        ):
            return None
    old_start, old_end = previous if previous is not None else (1, None)
    new_start, new_end = current if current is not None else (1, None)
    if old_start <= new_start and (old_end is None or (new_end is not None and new_end <= old_end)):
        return "cover"
    if (old_end is not None and old_end < new_start) or (new_end is not None and new_end < old_start):
        return "disjoint"
    return "overlap"


class SpecEdgeBuilder:
    """Append observed edges once; projected calls only write to their overlay."""

    def __init__(
        self, facts: GraphFacts, dialect: DirectGraphDialect, session_id: str,
        call_keys: Callable[[AdaptedCall], Mapping[str, str]],
    ) -> None:
        self.facts = facts
        self.dialect = dialect
        self.session_id = session_id
        self._call_keys = call_keys
        self._prompt: str | None = None
        self._call_nodes: dict[str, str] = {}
        self._latest_failed: dict[str, AgentEvent] = {}
        self._results_by_id: dict[str, list[tuple[int, AgentEvent]]] = {}
        self._values: dict[str, dict[str, tuple[str, str | None]]] = {}

    def _node(self, kind: str, identifier: str) -> str:
        return self.dialect.node(kind, f"{self.session_id}:{identifier}")

    def _event_node(self, event: AgentEvent) -> str | None:
        if event.kind == "tool_call":
            return self._node("tool-execution", event.call_id) if event.call_id is not None else None
        kind = {
            "message": "prompt", "tool_result": "tool-result",
            "context_reset": "context-reset", "background_end": "background-end",
        }.get(event.kind)
        return self._node(kind, event.event_id) if kind is not None else None

    def _add(
        self, store: SpecEdgeStore, edge_type: str, subkind: str, source: str, target: str,
        rule: str, evidence: str, evidence_keys: list[str], reason: str,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        edge_id = f"spec-{edge_type}-{subkind}:{source}:{target}"
        if edge_type == "coaccess":
            edge_id += ":" + hashlib.sha256(attributes["resource_key"].encode("utf-8")).hexdigest()[:12]
        store.add(CausalEdge(
            edge_id=edge_id, source_node_id=source, target_node_id=target,
            edge_type=edge_type, subkind=subkind, rule_id=rule, evidence=evidence,
            source_confidence="deterministic" if evidence == "key" else "heuristic",
            confidence=1.0, evidence_keys=evidence_keys, direction_reason=reason,
            session_id=self.session_id, attributes={} if attributes is None else attributes,
        ))

    def observe(self, event: AgentEvent, position: int, store: SpecEdgeStore) -> None:
        node_id = self._event_node(event)
        if node_id is None:
            return
        if is_human_message(event):
            self._prompt = node_id
        self._contains(event, node_id, store)
        run_id = event.agent_run or "main"
        if event.kind == "tool_call" and event.call_id is not None:
            adapted = self.facts.adapted[event.call_id]
            self._call_edges(event, adapted, position,
                             self.facts.resources.of_call(event.call_id), store)
            self._call_nodes[event.call_id] = node_id
        elif event.kind == "tool_result":
            if result_outcome(event) == "failed":
                self._latest_failed[run_id] = event
            for name in dict.fromkeys((event.event_id, event.call_id, event.original_call_id)):
                if name is not None:
                    self._results_by_id.setdefault(name, []).append((position, event))
            values = self._values.setdefault(run_id, {})
            for word in _value_words((event.content or "")[:VALUE_TEXT_LIMIT]):
                values[word] = (node_id, event.call_id)
        elif event.kind == "message" and str(event.role or "").casefold() in {"assistant", "agent"}:
            matched = {}
            for name in event.request_result_ids or ():
                for result_at, result in self._results_by_id.get(name, ()):
                    matched[result.event_id] = (result_at, result)
            for _, result in sorted(matched.values(), key=lambda item: item[0]):
                self._add(store, "consume", "into_request", self._node("tool-result", result.event_id),
                          node_id, "E8", "key", ["request_result_ids", "event_id", "call_id", "original_call_id"],
                          "The assistant request explicitly names this earlier result.")

    def project_pending(
        self, call: PendingCall, adapted: AdaptedCall, request_event: AgentEvent | None,
        position: int, store: SpecEdgeStore,
    ) -> None:
        event = request_event if request_event is not None else AgentEvent(
            event_id=f"pending:{call.call_id}", trace_id=self.session_id,
            order_key=(position,), kind="tool_call", call_id=call.call_id,
            original_call_id=call.original_call_id, tool_name_raw=call.tool_name_raw,
            arguments=call.arguments, arguments_raw=call.arguments_raw,
            argument_status=call.argument_status,
        )
        pending_facts = GraphFacts([], {call.call_id: adapted})
        pending_facts.observe(event, position)
        self._contains(event, self._node("tool-execution", call.call_id), store)
        self._call_edges(event, adapted, position, pending_facts.resources.of_call(call.call_id), store)

    def _contains(self, event: AgentEvent, node_id: str, store: SpecEdgeStore) -> None:
        if self._prompt is not None and self._prompt != node_id:
            self._add(store, "contains", "turn", self._prompt, node_id, "E5", "key",
                      ["prompt_id", "order_key"], "The prompt starts the human turn containing this later event.")
        if event.agent_run and event.agent_run != "main":
            spawn = self._call_nodes.get(event.agent_run)
            if spawn is not None and spawn != node_id:
                self._add(store, "contains", "subagent", spawn, node_id, "E5", "key",
                          ["agent_run", "call_id"], "The agent run names the observed call that spawned it.")

    def _call_edges(
        self, event: AgentEvent, adapted: AdaptedCall, position: int,
        accesses: list[ResourceAccess], store: SpecEdgeStore,
    ) -> None:
        target = self._node("tool-execution", event.call_id)
        self._feedback(event, adapted, accesses, target, store)
        seen = set()
        for access in accesses:
            key = access.resource_key
            if not key or key in seen:
                continue
            seen.add(key)
            previous = self.facts.resources.previous(key, before=position)
            if previous is None or previous.call_id == event.call_id:
                continue
            source_kind = "write" if previous.kind == "write" else "read"
            target_kind = "write" if access.kind == "write" else "read"
            attributes = {"resource_key": key, "source_kind": previous.kind, "target_kind": access.kind}
            region = _region(previous.requested_range, access.requested_range)
            if region is not None:
                attributes["region"] = region
            self._add(store, "coaccess", f"{source_kind}_{target_kind}",
                      self._node("tool-execution", previous.call_id), target, "E7",
                      "key" if previous.key_evidence == access.key_evidence == "key" else "content",
                      ["resource_key", "kind", "requested_range"],
                      "This call follows the previous access to the same resource.", attributes)
        values = self._values.get(event.agent_run or "main", {})
        matched: dict[str, list[str]] = {}
        for text in _string_leaves(adapted.parameters):
            for word in _value_words(text):
                source = values.get(word)
                if source is None or source[1] == event.call_id:
                    continue
                result_id = source[0]
                if result_id not in matched:
                    if len(matched) >= VALUE_SOURCE_LIMIT:
                        continue
                    matched[result_id] = []
                words = matched[result_id]
                if len(words) < VALUES_PER_EDGE_LIMIT and word not in words:
                    words.append(word)
        for result_id, words in matched.items():
            self._add(store, "consume", "value_source", result_id, target, "E8", "content",
                      ["content", "arguments", "agent_run"],
                      "Values in an earlier result also occur in this call's string arguments.",
                      {"values": words})

    def _feedback(
        self, event: AgentEvent, adapted: AdaptedCall, accesses: list[ResourceAccess],
        target: str, store: SpecEdgeStore,
    ) -> None:
        failed = self._latest_failed.get(event.agent_run or "main")
        if failed is None or failed.call_id not in self._call_nodes:
            return
        origin = self.facts.adapted.get(failed.call_id)
        if (origin is None or not origin.request_complete or not adapted.request_complete
                or origin.parameter_status != "valid" or adapted.parameter_status != "valid"):
            return
        old_identity, new_identity = origin.tool_action.action_identity, adapted.tool_action.action_identity
        if old_identity and new_identity:
            same = old_identity == new_identity
            compared = "action_identity"
        else:
            old_signature = self._call_keys(origin).get("request_signature")
            new_signature = self._call_keys(adapted).get("request_signature")
            if not old_signature or not new_signature:
                return
            same = old_signature == new_signature
            compared = "request_signature"
        evidence_keys = ["result_outcome", "call_id", "agent_run", compared]
        if not same:
            old_name, new_name = origin.tool_action.tool_name, adapted.tool_action.tool_name
            if not (old_name and new_name and old_name == new_name):
                old_resources = {item.resource_key for item in self.facts.resources.of_call(failed.call_id)
                                 if item.resource_key}
                if not old_resources.intersection(item.resource_key for item in accesses if item.resource_key):
                    return
                evidence_keys.append("resource_key")
            else:
                evidence_keys.append("tool_name")
        self._add(store, "feedback", "same_retry" if same else "changed_retry",
                  self._node("tool-result", failed.event_id), target, "E6", "content", evidence_keys,
                  "The nearest ordinary failure in this agent run precedes this comparable retry.")
