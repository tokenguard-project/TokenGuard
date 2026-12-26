"""Regression checks for internal-reasoning messages in reply evidence.

A.1's repeated-reply form needs a repeated *visible* reply (scope.md evidence
table).  MiMo/ZCode exports record reasoning blocks as separate assistant
messages with ``source_ref.part_type == 'reasoning'``; those blocks are not
visible replies and must not become reply witnesses or reply targets.
"""
import unittest

from src.engine.semantics.reply_conditions import reply_conditions


def event(event_id, text, *, part=None, task=None, role="assistant"):
    value = {
        "event_id": event_id,
        "kind": "message",
        "role": role,
        "content": text,
        "source_ref": {"operator": "agent"},
    }
    if part:
        value["source_ref"]["part_type"] = part
    if task:
        value["task"] = task
    return value


class ReplyReasoningTests(unittest.TestCase):
    def test_reasoning_target_is_not_a_repeated_visible_reply(self):
        history = [event("e1", "Let me run this script.", part="reasoning", task="t1")]
        current = event("e3", "Let me run this script.", part="reasoning", task="t1")
        self.assertEqual(reply_conditions(current, history), [])

    def test_reasoning_source_is_not_earlier_reply_evidence(self):
        history = [event("e1", "Let me run this script.", part="reasoning", task="t1")]
        current = event("e3", "Let me run this script.", task="t1")
        self.assertEqual(reply_conditions(current, history), [])

    def test_visible_reply_repeat_is_still_detected(self):
        history = [event("e1", "Let me run this script.", task="t1")]
        current = event("e3", "Let me run this script.", task="t1")
        found = reply_conditions(current, history)
        self.assertEqual([item["condition"] for item in found], ["D1"])


if __name__ == "__main__":
    unittest.main()
