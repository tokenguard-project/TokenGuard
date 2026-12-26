"""Boundary checks for the domestic replay's result- and command-based proofs."""
from types import SimpleNamespace
import unittest

from src.engine.detection.redundancy import structural_facts as sf
from src.engine.modeling.graph.edges import CausalGraph
from src.engine.modeling.graph.nodes import BehaviorNode
from src.engine.modeling.graph.queries import GraphIndex


def _synthetic_node(node_id, kind, *, when, what="", keys=None, status="unknown",
                    session="newh-synthetic"):
    return BehaviorNode(
        node_id=node_id, kind=kind, node_mode="derived", what=what,
        entity_keys=keys or {}, source_refs=[], when_start=when,
        when_end=when, status=status, session_id=session)


def _signature_hits(command, text, session="newh-synthetic"):
    """Run the real C.2.1 detector over a minimal synthetic two-call graph."""
    calls, nodes = [], []
    for index in (1, 2):
        call = _synthetic_node(
            f"tool-execution:synthetic:t{index}", "tool_execution",
            when=float(index * 10), what="tool call",
            keys={"tool_use_id": f"t{index}", "action_command": command},
            session=session)
        result = _synthetic_node(
            f"tool-result:synthetic:t{index}", "tool_result",
            when=float(index * 10) + 1, what="tool result: " + text,
            keys={"tool_use_id": f"t{index}"}, session=session)
        calls.append(call)
        nodes.extend((call, result))
    graph = CausalGraph()
    for node in nodes:
        graph.add_node(node)
    return sf._detect_repeated_error_signature(
        graph, calls=calls, idx=GraphIndex(graph))


class RepeatedErrorSignatureTests(unittest.TestCase):
    def test_repeated_statistics_command_timeout_is_not_a_known_premise(self):
        hits = _signature_hits(
            "$s = netstat -s -p tcp 2>&1", "[timed out after 60000ms]")
        self.assertEqual(hits, {})

    def test_genuine_shell_parse_premise_survives_the_same_timeout_text(self):
        command = (
            "wsl.exe -d Ubuntu -- bash -lc "
            "\"curl -d '{\\\"a\\\":1}' http://127.0.0.1/x\"")
        text = "ParserError: unexpected token\n[timed out after 60000ms]"
        hits = _signature_hits(command, text)
        self.assertEqual(set(hits), {"tool-execution:synthetic:t2"})

    def test_unrelated_command_timeout_is_not_a_known_premise(self):
        hits = _signature_hits("ls -la /tmp", "[timed out after 60000ms]")
        self.assertEqual(hits, {})


class ReadEvidenceTests(unittest.TestCase):
    def test_quoted_pipe_in_diagnostic(self):
        self.assertTrue(sf._tmux_probe_readonly('ps aux | grep -E "(one|two)" | grep -v grep'))
        self.assertTrue(sf._tmux_probe_readonly('ls /tmp/socket 2>/dev/null || echo "absent"'))

    def test_state_changing_or_unknown_shell_stage_resets_history(self):
        for text in ('ls ; tmux new-session', 'echo hi >out', 'ls | custom-filter',
                     'echo $(touch f)', 'ls 2>/dev/null.extra', 'grep "unclosed'):
            with self.subTest(text=text):
                self.assertFalse(sf._tmux_probe_readonly(text))

    def test_only_literal_bounded_wsl_read(self):
        good = """wsl.exe -d Ubuntu -- bash -lc "sed -n '10,24p' /home/u/file.c" """
        self.assertIsNotNone(sf._WSL_SED.fullmatch(good))
        for text in (good.replace("-n", "-i"), good.replace("24p", "$p"),
                     good.replace("/file.c", "/file.c; echo extra")):
            with self.subTest(text=text):
                self.assertIsNone(sf._WSL_SED.fullmatch(text))


class PremiseTests(unittest.TestCase):
    writer = "cat > /tmp/sample.py <<'PY'\nprint('REPLY:', reply[:64], flush=True)\nPY"
    reader = """python3 /tmp/sample.py | python3 -c "if s.startswith('REPLY:'): json.loads(s[7:])" """
    error = "JSONDecodeError: Invalid control character at: line 1 column 65 (char 64)"

    def test_json_offset_agrees_with_producer(self):
        self.assertTrue(sf._clipped_json_from_script(self.writer, self.reader, self.error))

    def test_other_producer_offset_or_consumer(self):
        for reader, error in ((self.reader.replace("sample.py", "other.py"), self.error),
                              (self.reader, self.error.replace("char 64", "char 63")),
                              (self.reader.replace("REPLY:", "RESULT:"), self.error)):
            with self.subTest(reader=reader,error=error):
                self.assertIsNone(sf._clipped_json_from_script(self.writer, reader, error))

    def test_failure_signature_requires_the_specific_operation(self):
        call = SimpleNamespace(entity_keys={"action_command": "$s = netstat -s -p tcp 2>&1"})
        self.assertIsNone(sf._domestic_form_signature(call, ["[timed out after 60000ms]"]))
        self.assertIsNone(sf._domestic_form_signature(call, ["TCP statistics"]))
        call.entity_keys["action_command"] = "sleep 180; ls /tmp"
        self.assertIsNone(sf._domestic_form_signature(call, ["Command timed out after 2m"]))

    def test_signal_signature_binds_capture_device(self):
        def signature(device):
            node=SimpleNamespace(entity_keys={"action_command":f'pgrep -f "cat /dev/{device}" | xargs -r kill'})
            return sf._domestic_form_signature(node, ["[killed by signal: SIGTERM]"])
        self.assertNotEqual(signature("ttyA"), signature("ttyB"))
