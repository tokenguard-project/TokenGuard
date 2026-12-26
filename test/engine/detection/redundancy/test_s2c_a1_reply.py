"""Stage 2C focused tests: A.1 reply live-status/plan barriers.

Covers the Blueprint Increment 2 mechanisms (R-A1-REPLY / R-G6-ASK witness
ownership): a reply that reports an ongoing wait or in-flight process never
witnesses D1 and never counts as a near-verbatim/same-text repeat; a repeated
plan announcement with real tool work between the two narrates progress while
the same pair with nothing between stays a repeat; a settled identical reply
remains a true idle repeat control.
"""
import json
import unittest

from src.engine.modeling.graph.edges import CausalGraph
from src.engine.modeling.graph.nodes import BehaviorNode
from src.engine.detection.redundancy.structural_facts import (
    GraphIndex,
    compute_structural_facts,
)
from src.engine.semantics.reply_conditions import reply_conditions

SESSION = "s2c-a1-reply"


def event(event_id, text, *, task=None, role="assistant"):
    value = {
        "event_id": event_id,
        "kind": "message",
        "role": role,
        "content": text,
        "source_ref": {"operator": "agent"},
    }
    if task:
        value["task"] = task
    return value


def reply_node(graph, tag, when, text, keys=None):
    node_keys = {"visible_text": text}
    if keys:
        node_keys.update(keys)
    node = BehaviorNode(
        node_id=f"prompt:{SESSION}:{tag}", kind="llm_decision",
        node_mode="derived", what="reply: " + text, entity_keys=node_keys,
        source_refs=[], when_start=when, when_end=when, status="unknown",
        session_id=SESSION)
    graph.add_node(node)
    return node


def tool_node(graph, tag, when, change="none"):
    node = BehaviorNode(
        node_id=f"tool-execution:{SESSION}:{tag}", kind="tool_execution",
        node_mode="derived", what="tool call", entity_keys={
            "tool_name": "Read", "evidence_change": change,
            "action_detail": json.dumps({"file_path": "x.swift"}),
        }, source_refs=[], when_start=when, when_end=when, status="unknown",
        session_id=SESSION)
    graph.add_node(node)
    return node


class ReplyConditionWaitTests(unittest.TestCase):
    def test_waiting_reply_keeps_d1_witness_contract(self):
        # D1 keeps its historical contract (identical text + same task) so the
        # large settled-wait TP cohort is preserved; the live-status barrier
        # lives in the reply_repeat producers instead.
        waiting = "I am waiting for `sidecar.test.ts` to finish."
        history = [event("e1", waiting, task="t1")]
        current = event("e2", waiting, task="t1")
        found = reply_conditions(current, history)
        self.assertEqual([item["condition"] for item in found], ["D1"])

    def test_settled_identical_reply_keeps_d1(self):
        history = [event("e1", "The build passed.", task="t1")]
        current = event("e2", "The build passed.", task="t1")
        found = reply_conditions(current, history)
        self.assertEqual([item["condition"] for item in found], ["D1"])


def repeat_facts(graph):
    return compute_structural_facts(graph, detectors=["reply_repeat"])


def reply_id(graph, tag):
    return f"prompt:{SESSION}:{tag}"


class ReplyRepeatLiveStatusTests(unittest.TestCase):
    def test_waiting_replies_are_not_near_verbatim_repeats(self):
        graph = CausalGraph()
        reply_node(graph, "a", 1, "I am waiting for `sidecar.test.ts` to finish.")
        reply_node(graph, "b", 2, "I am waiting for `sidecar.test.ts` to finish.")
        facts = repeat_facts(graph)
        self.assertNotIn(reply_id(graph, "b"), facts)

    def test_waiting_on_reviewer_replies_are_not_repeats(self):
        graph = CausalGraph()
        reply_node(graph, "a", 1, "Waiting on the Task 13 quality reviewer.")
        reply_node(graph, "b", 2, "Waiting on the Task 13 quality reviewer.")
        facts = repeat_facts(graph)
        self.assertNotIn(reply_id(graph, "b"), facts)

    def test_settled_reply_repeat_is_still_flagged(self):
        graph = CausalGraph()
        reply_node(graph, "a", 1, "The build passed.")
        reply_node(graph, "b", 2, "The build passed.")
        facts = repeat_facts(graph)
        self.assertIn(reply_id(graph, "b"), facts)

    def test_plan_announcement_with_tool_work_narrates_progress(self):
        graph = CausalGraph()
        reply_node(
            graph, "a", 1,
            "Now I need to add the playback rate property to the VideoMetadata "
            "model. Let me check and update it:")
        tool_node(graph, "read", 2, change="none")
        reply_node(
            graph, "b", 3,
            "Now I'll add the playback rate property to VideoMetadata:")
        facts = repeat_facts(graph)
        self.assertNotIn(reply_id(graph, "b"), facts)

    def test_plan_announcement_without_tool_work_is_repeat(self):
        graph = CausalGraph()
        reply_node(
            graph, "a", 1,
            "Now I need to add the playback rate property to the VideoMetadata "
            "model. Let me check and update it:")
        reply_node(
            graph, "b", 2,
            "Now I'll add the playback rate property to VideoMetadata:")
        facts = repeat_facts(graph)
        self.assertIn(reply_id(graph, "b"), facts)


if __name__ == "__main__":
    unittest.main()
