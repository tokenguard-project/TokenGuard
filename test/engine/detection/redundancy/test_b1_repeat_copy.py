"""B.1 repeated-copy facts: command-parser and synthetic-graph boundaries.

The real-record red/green cases live in the source benchmark job and require
its signed input index; only the offline parser and synthetic-graph cases are
ported here.  The synthetic cases pin the command parser (operand direction,
quoting, options, platform path spelling, variables) and the detector's
abstentions (writes, failures, substantive user turns, unknown-effect calls).
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.engine.detection.redundancy import copy_facts  # noqa: E402
from src.engine.modeling.graph.edges import CausalGraph  # noqa: E402
from src.engine.modeling.graph.nodes import BehaviorNode  # noqa: E402
from src.engine.modeling.graph.queries import GraphIndex  # noqa: E402


# ---------------------------------------------------------------------------
# Command parser boundaries
# ---------------------------------------------------------------------------

def _cmd(command: str, platform: str | None = "windows", cwd: str | None = None):
    return copy_facts.parse_command(command, platform, cwd)


class CopyParserTests(unittest.TestCase):
    def test_source_target_order(self):
        parsed = _cmd('Copy-Item "C:/work/a.md" "C:/work/b.md"')
        self.assertEqual(len(parsed.copies), 1)
        self.assertTrue(parsed.copies[0].src.endswith("a.md"))
        self.assertTrue(parsed.copies[0].dst.endswith("b.md"))

    def test_named_destination_before_path(self):
        parsed = _cmd('Copy-Item -Destination "C:/work/report.md" -Path "C:/work/source.md"')
        self.assertTrue(parsed.copies[0].src.endswith("source.md"))
        self.assertTrue(parsed.copies[0].dst.endswith("report.md"))

    def test_named_positional_mix_rejected(self):
        with self.assertRaises(copy_facts.Unresolved):
            _cmd('Copy-Item "C:/work/source.md" -Destination "C:/work/report.md"')

    def test_double_dash_cp(self):
        parsed = _cmd('cp -- "C:/work/source.md" "C:/work/report.md"')
        self.assertEqual(len(parsed.copies), 1)

    def test_double_space_inside_quotes_is_preserved(self):
        first = _cmd('Copy-Item "C:/work/source  draft.md" "C:/work/report.md"')
        second = _cmd('Copy-Item "C:/work/source draft.md" "C:/work/report.md"')
        self.assertNotEqual(first.copies[0].src, second.copies[0].src)
        self.assertIn("  ", Path(first.copies[0].src).name)

    def test_windows_case_insensitive(self):
        self.assertEqual(copy_facts.norm_path("C:/Work/Source.md", "windows"),
                         copy_facts.norm_path("c:/work/source.md", "windows"))

    def test_posix_case_sensitive(self):
        self.assertNotEqual(copy_facts.norm_path("/work/Source.md", "posix"),
                            copy_facts.norm_path("/work/source.md", "posix"))

    def test_variable_expansion(self):
        parsed = _cmd('$s = "C:/work/source.md"; Copy-Item $s "$s.bak" -Force')
        self.assertTrue(parsed.copies[0].src.endswith("source.md"))
        self.assertTrue(parsed.copies[0].dst.endswith("source.md.bak"))

    def test_env_variable_placeholder(self):
        parsed = _cmd('$s="$env:USERPROFILE\\.dsh\\settings.yaml"; Copy-Item $s "$s.bak"')
        self.assertEqual(len(parsed.copies), 1)
        self.assertTrue(parsed.copies[0].dst.endswith("settings.yaml.bak"))

    def test_relative_path_with_cwd(self):
        parsed = _cmd('cp source.md report.md', "posix", "/work")
        self.assertEqual(parsed.copies[0].src, "/work/source.md")

    def test_relative_path_without_cwd_rejected(self):
        with self.assertRaises(copy_facts.Unresolved):
            _cmd('cp source.md report.md', "posix", None)

    def test_whatif_rejected(self):
        with self.assertRaises(copy_facts.Unresolved):
            _cmd('Copy-Item "C:/work/source.md" "C:/work/report.md" -WhatIf')

    def test_recurse_rejected(self):
        with self.assertRaises(copy_facts.Unresolved):
            _cmd('Copy-Item "C:/work/src" "C:/work/dst" -Recurse')

    def test_unknown_option_rejected(self):
        with self.assertRaises(copy_facts.Unresolved):
            _cmd('Copy-Item "C:/work/source.md" "C:/work/report.md" -ErrorAction Stop')

    def test_multiple_copies_in_one_command(self):
        parsed = _cmd('Copy-Item "C:/work/a.md" "C:/work/b.md"; '
                      'Copy-Item "C:/work/c.md" "C:/work/d.md"')
        self.assertEqual(len(parsed.copies), 2)

    def test_extra_action_recorded(self):
        parsed = _cmd('Copy-Item "C:/work/source.md" "C:/work/report.md" -Force; '
                      'Invoke-Item "C:/work/report.md"')
        self.assertEqual([head.casefold() for head in parsed.actions], ["invoke-item"])

    def test_extra_readonly_is_allowed(self):
        parsed = _cmd('Copy-Item "C:/work/source.md" "C:/work/report.md" -Force; '
                      'Get-Item "C:/work/report.md" | Select-Object Length')
        self.assertEqual(parsed.actions, [])
        self.assertEqual(parsed.unknown, [])

    def test_redirect_is_a_write(self):
        parsed = _cmd('echo x > "C:/work/report.md"')
        self.assertIn("c:/work/report.md", parsed.post_writes)

    def test_redirect_2_to_1_is_not_a_write(self):
        parsed = _cmd('openscad -o "C:/work/out.png" model.scad 2>&1')
        self.assertEqual(parsed.post_writes, {"c:/work/out.png"})

    def test_python_open_write_is_a_write(self):
        parsed = _cmd('python -c "open(\'C:/work/out.txt\', \'w\').write(\'x\')"')
        self.assertIn("c:/work/out.txt", parsed.post_writes)

    def test_heredoc_body_copy_is_not_a_command(self):
        parsed = _cmd("cat > /tmp/notes.txt <<'EOF'\ncp /a /b\nEOF", "posix")
        self.assertEqual(parsed.copies, [])
        self.assertIn("/tmp/notes.txt", parsed.post_writes)

    def test_backup_restore_direction_is_not_the_same_copy(self):
        first = _cmd('Copy-Item "C:/work/settings.yaml" "C:/work/settings.yaml.bak"')
        second = _cmd('Copy-Item "C:/work/settings.yaml.bak" "C:/work/settings.yaml"')
        self.assertEqual(first.copies[0].src, second.copies[0].dst)
        self.assertEqual(first.copies[0].dst, second.copies[0].src)

    def test_unresolved_variable_rejected(self):
        with self.assertRaises(copy_facts.Unresolved):
            _cmd('Copy-Item $unknown "C:/work/report.md"')

    def test_directory_like_target_rejected(self):
        with self.assertRaises(copy_facts.Unresolved):
            _cmd('Copy-Item "C:/work/source.md" "C:/work/output/"')

    def test_mutating_copy_flags_rejected(self):
        for command in (
            'cp -u "C:/work/source.md" "C:/work/report.md"',
            'cp -t "C:/work" "C:/work/source.md"',
            'Copy-Item "C:/work/source.md" "C:/work/report.md" -Container',
            'Copy-Item "C:/work/source.md" "C:/work/report.md" -Filter *.md',
        ):
            with self.assertRaises(copy_facts.Unresolved, msg=command):
                _cmd(command)

    def test_external_process_copy_is_not_a_copy(self):
        parsed = _cmd('Start-Process Copy-Item -ArgumentList '
                      '"C:/work/source.md","C:/work/report.md"')
        self.assertEqual(parsed.copies, [])
        self.assertEqual([head.casefold() for head in parsed.actions],
                         ["start-process"])


# ---------------------------------------------------------------------------
# Synthetic graph boundaries
# ---------------------------------------------------------------------------

def _node(node_id, kind, when, *, what="", keys=None, status="unknown",
          session="s1"):
    return BehaviorNode(
        node_id=node_id, kind=kind, node_mode="derived", what=what,
        entity_keys=keys or {}, source_refs=[], when_start=when,
        when_end=when, status=status, session_id=session)


def _call_node(index: int, command: str, when: float, *, tool_use_id=None,
               protocol=True, session="s1"):
    tool_use_id = tool_use_id or f"t{index}"
    keys = {
        "tool_use_id": tool_use_id,
        "call_id": f"u{index}",
        "executed": "true",
        "failure_cause": "{}",
        "call_status": "success",
        "call_execution_ended_at": str(when + 1.0),
        "call_status_known_at": str(when + 1.0),
        "operation": "shell_command",
        "evidence_change": "unknown",
        "action_command": command,
        "action_detail": json.dumps({"command": command}),
        "path_platform": "windows",
    }
    if protocol:
        keys["evidence_protocol"] = "rq1-v1"
    return _node(f"tool-execution:s:{tool_use_id}", "tool_execution", when,
                 what="tool call", keys=keys, session=session)


def _result_node(index: int, when: float, *, status="completed",
                 tool_use_id=None, session="s1"):
    tool_use_id = tool_use_id or f"t{index}"
    return _node(f"tool-result:s:{tool_use_id}", "tool_result", when,
                 what="tool result: ok", status=status,
                 keys={"tool_use_id": tool_use_id}, session=session)


def _synthetic_graph(commands, *, times=None, statuses=None, prompts=(),
                     extra_nodes=()):
    graph = CausalGraph()
    times = times or [10.0 + 10.0 * index for index in range(len(commands))]
    statuses = statuses or ["completed"] * len(commands)
    for index, (command, when, status) in enumerate(zip(commands, times, statuses)):
        graph.add_node(_call_node(index, command, when))
        graph.add_node(_result_node(index, when + 1.0, status=status))
    for node in extra_nodes:
        graph.add_node(node)
    for index, (text, when) in enumerate(prompts):
        graph.add_node(_node(f"prompt:s:p{index}", "prompt", when,
                             what="prompt: " + text))
    return graph


def _detect(graph):
    return copy_facts.repeat_copy_noops(graph, idx=GraphIndex(graph))


COPY = 'Copy-Item "C:/work/source.md" "C:/work/report.md" -Force'


class RepeatCopySyntheticTests(unittest.TestCase):
    def test_identical_repeat_is_a_fact(self):
        facts = _detect(_synthetic_graph([COPY, COPY]))
        self.assertEqual(len(facts), 1)
        self.assertIn("tool-execution:s:t1", facts)

    def test_substantive_user_turn_rejects(self):
        facts = _detect(_synthetic_graph(
            [COPY, COPY], prompts=[("Please also update the readme and rerun tests", 15.0)]))
        self.assertEqual(facts, {})

    def test_bare_continuation_does_not_reject(self):
        facts = _detect(_synthetic_graph(
            [COPY, COPY], prompts=[("继续", 15.0)]))
        self.assertEqual(len(facts), 1)

    def test_failed_second_copy_rejects(self):
        facts = _detect(_synthetic_graph(
            [COPY, COPY], statuses=["completed", "failed"]))
        self.assertEqual(facts, {})

    def test_failed_first_copy_rejects(self):
        facts = _detect(_synthetic_graph(
            [COPY, COPY], statuses=["failed", "completed"]))
        self.assertEqual(facts, {})

    def test_different_source_rejects(self):
        other = 'Copy-Item "C:/work/other.md" "C:/work/report.md" -Force'
        self.assertEqual(_detect(_synthetic_graph([COPY, other])), {})

    def test_reversed_direction_rejects(self):
        reverse = 'Copy-Item "C:/work/report.md" "C:/work/source.md" -Force'
        self.assertEqual(_detect(_synthetic_graph([COPY, reverse])), {})

    def test_extra_action_in_second_rejects(self):
        second = COPY + '; Invoke-Item "C:/work/report.md"'
        self.assertEqual(_detect(_synthetic_graph([COPY, second])), {})

    def test_read_between_copies_is_harmless(self):
        read = _node(
            "tool-execution:s:read", "tool_execution", 15.0,
            keys={"tool_use_id": "tr", "call_id": "ur", "executed": "true",
                  "failure_cause": "{}", "call_status": "success",
                  "call_execution_ended_at": "16.0",
                  "operation": "file_read", "evidence_change": "none",
                  "evidence_protocol": "rq1-v1"})
        graph = _synthetic_graph([COPY, COPY], extra_nodes=[read])
        self.assertEqual(len(_detect(graph)), 1)

    def test_write_to_target_between_rejects(self):
        write = _node(
            "tool-execution:s:write", "tool_execution", 15.0,
            keys={"tool_use_id": "tw", "call_id": "uw", "executed": "true",
                  "failure_cause": "{}", "call_status": "success",
                  "call_execution_ended_at": "16.0",
                  "operation": "file_write", "evidence_change": "files",
                  "file_path": "C:/work/report.md",
                  "evidence_protocol": "rq1-v1"})
        graph = _synthetic_graph([COPY, COPY], extra_nodes=[write])
        self.assertEqual(_detect(graph), {})

    def test_shell_write_to_source_between_rejects(self):
        shell = _call_node(
            9, 'Set-Content -Path "C:/work/source.md" -Value x', 15.0)
        graph = _synthetic_graph([COPY, COPY], extra_nodes=[shell])
        self.assertEqual(_detect(graph), {})

    def test_unknown_effect_command_between_rejects(self):
        shell = _call_node(9, "npm test", 15.0)
        graph = _synthetic_graph([COPY, COPY], extra_nodes=[shell])
        self.assertEqual(_detect(graph), {})

    def test_mere_readonly_command_between_is_harmless(self):
        shell = _call_node(9, 'Get-Item "C:/work/report.md"', 15.0)
        # A fully parsed read-only command has no write effect to prove.
        shell.entity_keys["evidence_change"] = "none"
        graph = _synthetic_graph([COPY, COPY], extra_nodes=[shell])
        self.assertEqual(len(_detect(graph)), 1)

    def test_posix_case_difference_rejects(self):
        first = 'cp "/work/Source.md" "/work/report.md"'
        second = 'cp "/work/source.md" "/work/report.md"'
        graph = _synthetic_graph([first, second])
        for node in graph.nodes.values():
            (node.entity_keys or {})["path_platform"] = "posix"
        self.assertEqual(_detect(graph), {})

    def test_same_relative_spelling_different_cwd_rejects(self):
        """The same literal relative operands under different cwds are two files."""
        graph = _synthetic_graph(["cp source.md report.md",
                                  "cp source.md report.md"])
        graph.nodes["tool-execution:s:t0"].entity_keys.update(
            {"path_platform": "posix", "resolved_cwd": "/work/a"})
        graph.nodes["tool-execution:s:t1"].entity_keys.update(
            {"path_platform": "posix", "resolved_cwd": "/work/b"})
        self.assertEqual(_detect(graph), {})


def _background_call_node(index, command, when, *, end=999.0, change="unknown",
                          file_path=None, session="s1"):
    """A detached background execution that covers the whole copy window."""
    node = _call_node(index, command, when, session=session)
    keys = node.entity_keys
    keys["call_background"] = "true"
    keys["evidence_change"] = change
    keys["call_execution_ended_at"] = str(end)
    if file_path is not None:
        keys["file_path"] = file_path
    return node


class BackgroundSpanTests(unittest.TestCase):
    """A detached task spanning the window is not blanket-harmless.

    "Not observed to finish" does not prove the source/target stayed stable:
    an observed write to either path, a visible result inside the window, or a
    failed result must reject.  A known write to another file, a read-only
    call, and an unknown-effect command that names neither path stay harmless
    (definition line 3: an unknown effect is not itself an invalidation).
    """

    def test_background_write_to_target_rejects(self):
        bg = _background_call_node(
            9, 'Set-Content -Path "C:/work/report.md" -Value x', 5.0,
            change="files", file_path="C:/work/report.md")
        self.assertEqual(
            _detect(_synthetic_graph([COPY, COPY], extra_nodes=[bg])), {})

    def test_background_write_to_source_rejects(self):
        bg = _background_call_node(
            9, 'Set-Content -Path "C:/work/source.md" -Value x', 5.0,
            change="files", file_path="C:/work/source.md")
        self.assertEqual(
            _detect(_synthetic_graph([COPY, COPY], extra_nodes=[bg])), {})

    def test_background_command_naming_target_rejects(self):
        bg = _background_call_node(
            9, 'python scripts/build.py --out "C:/work/report.md"', 5.0)
        self.assertEqual(
            _detect(_synthetic_graph([COPY, COPY], extra_nodes=[bg])), {})

    def test_background_external_process_naming_target_rejects(self):
        bg = _background_call_node(
            9, 'Start-Process powershell -ArgumentList "Copy-Item '
               'C:/work/source.md C:/work/report.md"', 5.0)
        self.assertEqual(
            _detect(_synthetic_graph([COPY, COPY], extra_nodes=[bg])), {})

    def test_background_dry_run_copy_naming_target_rejects(self):
        bg = _background_call_node(
            9, 'Copy-Item "C:/work/source.md" "C:/work/report.md" -WhatIf', 5.0)
        self.assertEqual(
            _detect(_synthetic_graph([COPY, COPY], extra_nodes=[bg])), {})

    def test_background_visible_result_in_window_rejects(self):
        bg = _background_call_node(
            9, 'Get-Item "C:/work/report.md"', 5.0, change="none")
        visible = _result_node(9, 15.0, status="completed")
        self.assertEqual(
            _detect(_synthetic_graph([COPY, COPY],
                                     extra_nodes=[bg, visible])), {})

    def test_background_failed_result_rejects(self):
        bg = _background_call_node(
            9, 'Set-Content -Path "C:/work/other.txt" -Value x', 5.0,
            change="files", file_path="C:/work/other.txt")
        failed = _result_node(9, 9.0, status="failed")
        self.assertEqual(
            _detect(_synthetic_graph([COPY, COPY],
                                     extra_nodes=[bg, failed])), {})

    def test_background_write_to_other_file_is_harmless(self):
        bg = _background_call_node(
            9, 'Set-Content -Path "C:/work/other.txt" -Value x', 5.0,
            change="files", file_path="C:/work/other.txt")
        facts = _detect(_synthetic_graph([COPY, COPY], extra_nodes=[bg]))
        self.assertIn("tool-execution:s:t1", facts)

    def test_background_readonly_is_harmless(self):
        bg = _background_call_node(
            9, 'Get-Item "C:/work/report.md"', 5.0, change="none")
        facts = _detect(_synthetic_graph([COPY, COPY], extra_nodes=[bg]))
        self.assertIn("tool-execution:s:t1", facts)

    def test_background_unknown_unrelated_command_is_harmless(self):
        bg = _background_call_node(9, "npm run watch", 5.0)
        facts = _detect(_synthetic_graph([COPY, COPY], extra_nodes=[bg]))
        self.assertIn("tool-execution:s:t1", facts)

    def test_background_unknown_other_file_with_target_prefix_is_harmless(self):
        """Naming report.md.bak is not naming report.md."""
        bg = _background_call_node(
            9, 'node scripts/build.js "C:/work/report.md.bak"', 5.0)
        facts = _detect(_synthetic_graph([COPY, COPY], extra_nodes=[bg]))
        self.assertIn("tool-execution:s:t1", facts)


if __name__ == "__main__":
    unittest.main()
