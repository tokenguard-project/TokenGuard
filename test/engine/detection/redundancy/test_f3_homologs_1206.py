"""Offline boundary tests for the F.3 (subagent over-dispatch) homolog fix.

The real-record facts cases live in the source benchmark job and require its
signed input index; only the path-parsing and authorization boundaries are
ported here.  These pin positive-evidence path parsing (real paths kept,
units/URLs dropped) and the rule that only this turn's own explicit user
request authorizes a subagent dispatch.
"""
from __future__ import annotations

import unittest


class F3PathBoundaryTest(unittest.TestCase):
    """Positive-evidence path parsing: real paths kept, units/URLs dropped."""

    @staticmethod
    def paths(task, known=()):
        from src.engine.detection.redundancy.ineff_facts import _f3_task_paths
        if known:
            return _f3_task_paths(task, known)
        return _f3_task_paths(task)

    def test_absolute_cjk_paths(self):
        self.assertEqual(self.paths("/data/项目/配置 的说明"),
                         ["/data/项目/配置"])
        self.assertEqual(self.paths("输出到 /目录/文件"), ["/目录/文件"])
        self.assertEqual(self.paths(r"打开 D:\项目\文件"), ["D:/项目/文件"])
        self.assertEqual(self.paths("查看 ~/资料/配置"), ["~/资料/配置"])

    def test_quoted_and_referenced_cjk(self):
        self.assertEqual(self.paths("修改 `目录/配置` 里的值"), ["目录/配置"])
        self.assertEqual(self.paths("目录/配置 需要同步"), ["目录/配置"])
        self.assertEqual(self.paths("文件 a/b 里的逻辑"), ["a/b"])
        self.assertEqual(self.paths("按 `src/ui` 的约定改"), ["src/ui"])

    def test_known_path_evidence(self):
        self.assertEqual(self.paths("更新 设计/评审 的说明"), [])
        self.assertEqual(self.paths("更新 设计/评审 的说明",
                                    {"docs/设计/评审/index.md"}), ["设计/评审"])

    def test_urls_are_not_repository_paths(self):
        self.assertEqual(
            self.paths("见 https://github.com/acme/repo/blob/main/app.py"), [])
        # Protocol-relative URLs are the case the first regex left as "//host".
        self.assertEqual(
            self.paths("脚本来自 //cdn.example.com/lib/app.js"), [])
        self.assertEqual(
            self.paths("参考 https://example.com/guide/start.md 再改 /tmp/out.txt"),
            ["/tmp/out.txt"])

    def test_narrative_units_are_not_paths(self):
        task = "渲染 100 ms/帧，心率/功率 正常，速度 43.0 km/h"
        self.assertEqual(self.paths(task), [])
        self.assertEqual(self.paths("启动/卡顿下降 都已处理"), [])

    def test_enumeration_counts_are_split(self):
        self.assertEqual(
            self.paths("PNG：/data/render/s-11.png、s-05.png"),
            ["/data/render/s-11.png", "s-05.png"])
        self.assertEqual(
            self.paths("改 plugins/pantoken/custom-theme-colors 和 source/protocol"),
            ["plugins/pantoken/custom-theme-colors", "source/protocol"])


class F3AuthorizationTest(unittest.TestCase):
    """Only this turn's own explicit user request counts (2.1 section 3 F.3-2)."""

    @staticmethod
    def requested(texts):
        from src.engine.detection.redundancy.ineff_facts import (
            _f3_user_requested_subagent)
        return _f3_user_requested_subagent(texts)

    def test_explicit_same_turn_request(self):
        self.assertTrue(self.requested(["请派一个子代理并行检查这两个模块"]))
        self.assertTrue(self.requested(["delegate this search to a subagent"]))
        # "别的" is "other", not the negative "别".
        self.assertTrue(self.requested(["别的任务交给子代理去做"]))

    def test_negation_is_not_a_request(self):
        self.assertFalse(self.requested(["不要用子代理，你自己直接改"]))
        self.assertFalse(self.requested(["do not use a subagent for this"]))

    def test_quoted_explanation_is_not_a_request(self):
        self.assertFalse(self.requested(['你之前说"可以用子代理"，这是什么意思？']))
        self.assertFalse(self.requested(["你之前说“可以用子代理”，这是什么意思？"]))
        self.assertFalse(self.requested(["解释一下 `subagent` 这个词"]))

    def test_url_mention_is_not_a_request(self):
        self.assertFalse(self.requested(
            ["看看 https://example.com/single-conversation-subagent-skill 这个链接"]))


if __name__ == "__main__":
    unittest.main()
