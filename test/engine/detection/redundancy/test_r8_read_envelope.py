from types import SimpleNamespace
from unittest.mock import patch

from src.engine.detection.redundancy import fixes_1126d as rules


def test_read_receipt_lines_follow_the_harness():
    receipt = "<path>example</path>\n<content>\nbody\n</content>"
    for session, expected in (("gh-entire-example", receipt.splitlines()),
                              ("newh-mimo-example", ["body"])):
        node = SimpleNamespace(node_id=session, session_id=session)
        with patch.object(rules, "_text", return_value=receipt):
            assert rules._node_lines(node, object()) == expected


def test_missing_session_keeps_literal_content_tags():
    node = SimpleNamespace(node_id="no-session")
    receipt = "<content>\n<path>literal</path>\n</content>"
    with patch.object(rules, "_text", return_value=receipt):
        assert rules._node_lines(node, object()) == receipt.splitlines()


def test_soft_success_requires_a_supported_receipt():
    call = SimpleNamespace(session_id="gh-native_codex-example")
    result = SimpleNamespace(status="unknown", what="Script completed", entity_keys={})
    index = SimpleNamespace(results_for=lambda node: [result])
    assert rules._settled_success(call, index)
    call.session_id = "newh-example"
    assert not rules._settled_success(call, index)
    call.session_id = "gh-native_codex-example"
    result.what = "Script completed: patch failed"
    assert not rules._settled_success(call, index)
