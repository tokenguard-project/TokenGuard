"""F.6 condition 1: non-source writes must not become the checkable change.

The 1206 review found six F.6 false positives whose last checkable write is a
generated report/evidence file or an append-only JSONL event log.  The fix has
to stay semantic (the file's role in the graph), not a directory/suffix
blacklist: results/parser.py, evidence/schema.ts, a task-config .jsonl and a
real .git/hooks script are all source/config/script writes and must keep
counting.

The real-record trace regression cases live in the source benchmark job and
require its signed input index; only the semantic classifier boundaries are
ported here.
"""
from __future__ import annotations

import unittest


class _Node:
    kind = "tool_execution"

    def __init__(self, command, unit):
        self.entity_keys = {"raw_command": command, "call_id": unit}
        self.node_id = unit


class _View:
    """The little part of View that the semantic classifier reads."""

    def __init__(self, commands=()):
        self.by_kind = {"tool_execution": [_Node(cmd, "u%d" % i)
                                          for i, cmd in enumerate(commands)]}
        self.position = {node.node_id: index
                         for index, node in enumerate(self.by_kind["tool_execution"])}


class F6SemanticWriteTest(unittest.TestCase):
    """Boundary tests for `_f6_nonsource_write` (source kinds stay checkable)."""

    def _kind(self, path, command="", view=None, node=None):
        from src.engine.detection.redundancy import ineff_facts as fl
        view = view or _View([command])
        node = node or view.by_kind["tool_execution"][0]
        return fl._f6_nonsource_write(view, node, path)

    def test_source_file_in_results_directory_is_kept(self):
        self.assertIsNone(self._kind("results/parser.py", "print('x')"))

    def test_source_file_in_evidence_directory_is_kept(self):
        self.assertIsNone(self._kind("evidence/schema.ts", "export const x = 1"))

    def test_generated_python_in_results_directory_is_still_source(self):
        # A source/script kind is protected before the generated-output tests:
        # a code generator writing parser.py does not make it non-source.
        self.assertIsNone(self._kind("results/parser.py",
                                     "python gen.py > results/parser.py"))
        self.assertIsNone(self._kind(
            "results/parser.py",
            "cat >> results/parser.py <<'EOF'\ndef f():\n    pass\nEOF"))

    def test_plain_html_and_json_without_provenance_are_kept(self):
        # The 158 TP set contains hand-written .html pages and .json configs in
        # ordinary and output-looking directories; only generated provenance or
        # an append-only log excludes them.
        self.assertIsNone(self._kind("site/index.html", ""))
        self.assertIsNone(self._kind("_pages/introduction.html", ""))
        self.assertIsNone(self._kind("config/feature.json", ""))
        self.assertIsNone(self._kind("assets/Contents.json", ""))

    def test_task_config_jsonl_written_by_the_edit_tool_is_kept(self):
        # A .jsonl is not excluded by its suffix; only an append-only shell log
        # is.  A task config written through write/edit has no append evidence.
        self.assertIsNone(self._kind("tasks/task-config.jsonl", ""))

    def test_single_append_to_a_authored_jsonl_is_not_a_log(self):
        self.assertIsNone(self._kind(
            "tasks/task-config.jsonl",
            "printf '{\"task\":\"build\"}\\n' >> tasks/task-config.jsonl"))

    def test_real_git_hook_scripts_are_kept(self):
        self.assertIsNone(self._kind(".git/hooks/pre-commit.bat", "@echo off"))
        self.assertIsNone(self._kind(".git/hooks/pre-commit.sh", "#!/bin/sh"))
        self.assertIsNone(self._kind(".git/hooks/pre-commit.cmd", "@echo off"))
        # `_f6_source_path` already treats the extensionless hook name as not a
        # source path (unchanged); the new VCS rule must not add it to the
        # non-source exclusions either.
        self.assertIsNone(self._kind(".git/hooks/pre-commit", "#!/bin/sh"))
        self.assertIsNone(self._kind(".git/hooks/pre-commit.sample", "#!/bin/sh"))

    def test_git_commit_message_is_metadata(self):
        self.assertEqual(self._kind(".git/word051.msg", "release notes"),
                         "vcs_metadata")

    def test_echoed_config_json_is_kept(self):
        self.assertIsNone(self._kind(
            "config/app.json", "echo '{\"debug\":true}' > config/app.json"))

    def test_redirected_generator_output_is_generated(self):
        view = _View(["easyeda pcb dump --project speedometer > "
                      "docs/agent/evidence/opt-20261022/pcb_dump.json 2>&1"])
        node = view.by_kind["tool_execution"][0]
        self.assertEqual(
            self._kind("docs/agent/evidence/opt-20261022/pcb_dump.json",
                       view=view, node=node),
            "generated_redirect")

    def test_append_only_jsonl_event_log_is_a_log(self):
        view = _View([
            "printf '{\"type\":\"ordered\"}\\n' >> ~/.mcd-pet-feeder/feed_events.jsonl",
            "printf '{\"type\":\"paid\"}\\n' >> ~/.mcd-pet-feeder/feed_events.jsonl",
        ])
        self.assertEqual(
            self._kind("~/.mcd-pet-feeder/feed_events.jsonl",
                       view=view, node=view.by_kind["tool_execution"][0]),
            "append_log")

    def test_generator_script_provenance_marks_the_report(self):
        view = _View([
            "python3 - <<'PY'\n"
            "report_path = base / 'iaa_report.html'\n"
            "report_path.write_text(html, encoding='utf-8')\nPY",
            "*** Begin Patch\n*** Update File: Answers/results/iaa_report.html\n",
        ])
        self.assertEqual(
            self._kind("Answers/results/iaa_report.html",
                       view=view, node=view.by_kind["tool_execution"][1]),
            "generated_script")

    def test_a_later_generator_does_not_rewrite_the_past(self):
        # A build script that generates index.html after the edit does not make
        # the earlier hand edit a generated write (newh-zcode-513f7983 e000851).
        view = _View([
            "*** Begin Patch\n*** Update File: studio/index.html\n",
            "python3 - <<'PY'\n"
            "out = base / 'studio/index.html'\n"
            "out.write_text(build(), encoding='utf-8')\nPY",
        ])
        self.assertIsNone(self._kind("studio/index.html",
                                     view=view, node=view.by_kind["tool_execution"][0]))


if __name__ == "__main__":
    unittest.main()
