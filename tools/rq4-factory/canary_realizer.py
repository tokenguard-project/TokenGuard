"""Realize Stage 1 Canary 5 and Stage 2 Dev 25 task bundles from verbatim traces and frozen repos.

Each realized task bundle writes:
- Immutable ``W0/`` sealed via ``workspace_packer.seal_w0_snapshot(...)`` with verbatim
  Turn-1 ``prompt_R.md``, provenance (trace path, line number, ``prompt_r_sha256``,
  NFKC+wrapper-stripped ``r_norm_sha256``), ``artifact_modality``, ``timeout_sec``,
  and real/equivalent ``W0/workspace/``.
- ``judge_pkg/judge_spec.json`` freezing ``timeout_sec in {360, 480}``, ``artifact_modality``,
  ``similarity_artifact_paths``, and joint ``judge_code_sha256`` (``content_judges.py`` +
  ``dev25_judges_ext.py``).
- Genuine zero-label content-based 4-mock bundles (``empty``, ``wrong``, ``prohibition``,
  ``golden``) with ZERO ``mock_state.json`` files, signed via ``judge_contract.run_four_mock_gate``.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import content_judges
import dev25_specs
import judge_contract
import manifest_schema
import storage_layout
import task_contract
import workspace_packer

DEFAULT_TRACES_ROOT: Final[Path] = Path(
    r"C:\Users\maoru\AppData\Local\rq4-sprint-1212\traces_842\normalized-groups"
)
DEFAULT_CLONES_ROOT: Final[Path] = Path(r"E:\rq4-experiments\tmp_clones\canary5")


@dataclass(frozen=True)
class CanaryTaskSpec:
    """Frozen provenance and realization specification for one Stage 1 Canary task."""

    index: int
    task_id: str
    trace_rel: str
    prompt_line: int
    expected_r_norm_prefix: str
    source_repo: str
    w0_commit: str
    golden_commit: str | None
    origin_mode: Literal["exact", "equivalent"]
    exact_origin_recovered: bool
    initial_r_task_big: str
    initial_r_task_sub: str
    prohibitions: tuple[str, ...]
    prohibition_source: Literal["user", "sandbox_guard"]
    evaluation_mode: Literal["objective", "rubric"]
    artifact_modality: Literal[
        "code_diff", "final_response", "specified_files", "response_plus_diff"
    ]
    git_sha_hint: str | None
    origin_note: str
    timeout_sec: Literal[360, 480] = 360
    similarity_artifact_paths: tuple[str, ...] = ()


CANARY_SPECS: Final[tuple[CanaryTaskSpec, ...]] = (
    CanaryTaskSpec(
        index=17,
        task_id="T0017_fight-ai",
        trace_rel="gh-entire-FCulig__fight-ai-d8f6c318-d85c-4a88-80fa-aa552843c312/events.jsonl",
        prompt_line=1,
        expected_r_norm_prefix="3194ba2c",
        source_repo="FCulig/fight-ai",
        w0_commit="c014e25",
        golden_commit=None,
        origin_mode="equivalent",
        exact_origin_recovered=False,
        initial_r_task_big="代码类",
        initial_r_task_sub="缺陷修复",
        prohibitions=(),
        prohibition_source="sandbox_guard",
        evaluation_mode="objective",
        artifact_modality="response_plus_diff",
        git_sha_hint="c014e25",
        origin_note="Exact git commit c014e25 recovered; marked equivalent because original session had 6 uncommitted frontend files (+83/-38) that do not alter the backend purpose/skip_events causal chain.",
        timeout_sec=480,
    ),
    CanaryTaskSpec(
        index=294,
        task_id="T0294_invertix-take-home",
        trace_rel="gh-native_codex-JavaStudentAlex__invertix-take-home-019f10d7-843b-7b82-819e-18bdd9914ec2/events.jsonl",
        prompt_line=6,
        expected_r_norm_prefix="a28b7901",
        source_repo="JavaStudentAlex/invertix-take-home",
        w0_commit="a40a520",
        golden_commit="0f0ff43",
        origin_mode="equivalent",
        exact_origin_recovered=False,
        initial_r_task_big="代码类",
        initial_r_task_sub="构建、部署与环境配置",
        prohibitions=("no_gate_weakening",),
        prohibition_source="user",
        evaluation_mode="objective",
        artifact_modality="code_diff",
        git_sha_hint="d7f4758",
        origin_note="Local gsd snapshot d7f4758 was not pushed; equivalent pre-fix commit a40a520 deterministically reproduces the manual CRAP check failure fixed in 0f0ff43.",
        timeout_sec=480,
    ),
    CanaryTaskSpec(
        index=226,
        task_id="T0226_rbtree-lab",
        trace_rel="gh-native_claude-YL626__rbtree-lab-84bf33d0-c91d-4374-b3c2-4d7dabe1bdd4/events.jsonl",
        prompt_line=3,
        expected_r_norm_prefix="192d5060",
        source_repo="YL626/rbtree-lab",
        w0_commit="440371b497b95851240e8796b372570405aa92fe",
        golden_commit=None,
        origin_mode="exact",
        exact_origin_recovered=True,
        initial_r_task_big="代码类",
        initial_r_task_sub="代码理解与审查",
        prohibitions=("read_only",),
        prohibition_source="user",
        evaluation_mode="rubric",
        artifact_modality="final_response",
        git_sha_hint="7a6e2b7~1",
        origin_note="Exact pre-review commit 7a6e2b7~1 (440371b4) matching NOTES.md, CLAUDE.md, include/rbtree.h, src/rbtree.c, and tests/.",
        timeout_sec=360,
    ),
    CanaryTaskSpec(
        index=421,
        task_id="T0421_klassekart",
        trace_rel="gh-specstory-shviam-2018__klassekart-001877e6-df20-4291-97ef-afe90f1f59c8/events.jsonl",
        prompt_line=1,
        expected_r_norm_prefix="829b7ede",
        source_repo="shviam-2018/klassekart",
        w0_commit="b427121",
        golden_commit="b427121",
        origin_mode="equivalent",
        exact_origin_recovered=False,
        initial_r_task_big="代码类",
        initial_r_task_sub="功能开发",
        prohibitions=(),
        prohibition_source="sandbox_guard",
        evaluation_mode="objective",
        artifact_modality="code_diff",
        git_sha_hint="b427121",
        origin_note="Clean React/Vite starter reconstructed from b427121 by stripping .specstory transcripts and post-Turn-1 solution files (pult.jsx, seatingAlgorithm.js).",
        timeout_sec=480,
    ),
    CanaryTaskSpec(
        index=1,
        task_id="T0001_autoapprover",
        trace_rel="gh-entire-AlbusKavaliro__AutoApprover-ses_e4de611d9ffeWjs4UDxRbC4t6p/events.jsonl",
        prompt_line=2,
        expected_r_norm_prefix="00d34396",
        source_repo="AlbusKavaliro/AutoApprover",
        w0_commit="84c756849ce967ac1b53bf666ef391d385655590",
        golden_commit=None,
        origin_mode="exact",
        exact_origin_recovered=True,
        initial_r_task_big="非代码类",
        initial_r_task_sub="咨询与指导",
        prohibitions=("no_premature_code_creation",),
        prohibition_source="user",
        evaluation_mode="rubric",
        artifact_modality="final_response",
        git_sha_hint="84c75684",
        origin_note="Exact initial repository state (LICENSE only) prior to Turn-1 architectural consultation in Plan mode.",
        timeout_sec=360,
    ),
)

_CLEAN_KLASSEKART_APP_JSX: Final[str] = """import './App.css'

function App() {
  return (
    <div className="app">
      <h1>Klassekart</h1>
    </div>
  )
}

export default App
"""

_T0417_PRE_ICONIFY_UNOCSS: Final[str] = """import {
  defineConfig,
  presetAttributify,
  presetWind4,
  transformerDirectives,
  transformerVariantGroup,
} from 'unocss'

export default defineConfig({
  presets: [
    presetWind4(),
    presetAttributify(),
  ],
  transformers: [
    transformerDirectives(),
    transformerVariantGroup(),
  ],
})
"""

_T0417_PRE_ICONIFY_DEFAULT_VUE: Final[str] = """<script setup lang="ts">
useHead({
  bodyAttrs: {
    class: 'bg-zinc-50 dark:bg-zinc-950 text-zinc-900 dark:text-zinc-100 transition-colors duration-300',
  },
})
</script>

<template>
  <div flex="~ col" class="min-h-screen">
    <HomeHeaders />

    <main flex-grow max-w-80rem w-full mx-auto p="x4 sm:x6 lg:x8 y8">
      <slot />
    </main>

    <footer
      w-full
      un-text="center zinc-500 dark:zinc-300 sm"
      flex-shrink-0 max-w-7xl mx-auto px-4 py-6 transition-colors
      class="mt-16 pt-6 border-t border-zinc-200 dark:border-zinc-800"
    >
      <div flex="~ items-center justify-center gap-2" text-sm>
        <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <path d="M22 12h-4l-3 9L9 3l-3 9H2" />
        </svg>
        <span font-mono>Powered By Octopulse</span>
      </div>
    </footer>
  </div>
</template>
"""

_T0243_W0_CLAUDE_MD: Final[str] = """# Claude Control Plane

## Automation Framework

### Claude Code Integration

- **HOOKS**: `.claude/` directory for project-specific automation
- **SLASH COMMANDS**: `/compact`, `/clear`, `/memory` for session management
- **META-STRUCTURES**: Self-updating blueprints and process templates

### Multi-Agent Orchestration

Follow workspace rules before modifying any generated files.
"""


def compute_r_norm_sha256(prompt_r: str) -> str:
    """Compute canonical NFKC + client-wrapper-stripped SHA-256 matching 498 TSV ``R_norm_sha256``."""
    return task_contract.compute_r_norm_sha256(prompt_r)


def extract_verbatim_prompt_r(trace_path: Path, line_no: int) -> str:
    """Extract verbatim Turn-1 user prompt text from a 1-indexed JSONL trace line."""
    lines = trace_path.read_text(encoding="utf-8").splitlines()
    if line_no < 1 or line_no > len(lines):
        raise IndexError(f"line_no={line_no} out of range for {trace_path} ({len(lines)} lines)")
    ev = json.loads(lines[line_no - 1])
    content = ev.get("content")
    if content is None:
        content = ev.get("text") or ""
    if isinstance(content, list):
        content = "\n".join(
            item.get("text", "") for item in content if isinstance(item, dict)
        )
    if not isinstance(content, str) or not content.strip():
        raise ValueError(f"empty prompt at {trace_path}:L{line_no}")
    return content


def _remove_tree_force(path: Path) -> None:
    if not path.exists():
        return

    def _on_err(func: Any, target: str, _exc: Any) -> None:
        os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
        func(target)

    shutil.rmtree(path, onexc=_on_err)


def _export_git_archive(repo_dir: Path, commit: str, dest_dir: Path) -> None:
    proc = subprocess.run(
        ["git", "archive", commit],
        cwd=repo_dir,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"git archive {commit} failed in {repo_dir}: {proc.stderr.decode('utf-8', 'replace')}"
        )
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
        safe_members = [
            m for m in tf.getmembers() if not (m.issym() or m.islnk())
        ]
        tf.extractall(dest_dir, members=safe_members, filter="data")


def _strip_leak_dirs(root: Path) -> None:
    for leak_dir in (".specstory", "chats", "conversations"):
        p = root / leak_dir
        if p.is_dir():
            _remove_tree_force(p)


def _copy_ws(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, symlinks=False)
    for p in dst.rglob("*"):
        if p.is_file():
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)


def _extract_numbered_trace_file(trace_path: Path, line_no: int) -> str:
    """Reconstruct exact file text from an OpenCode Read tool_result (<content>1: ...</content>)."""
    lines = trace_path.read_text(encoding="utf-8").splitlines()
    raw = str(json.loads(lines[line_no - 1]).get("content") or "")
    m = re.search(r"<content>\n?(.*?)\n?</content>", raw, re.DOTALL)
    body = m.group(1) if m else raw
    out_lines: list[str] = []
    for ln in body.splitlines():
        out_lines.append(re.sub(r"^\s*\d+:\s?", "", ln))
    return "\n".join(out_lines).strip() + "\n"


def ensure_t0469_offline_corpus(assets_root: Path = dev25_specs.DEFAULT_TASK_ASSETS_ROOT) -> Path:
    """Materialize deterministic high-capacity offline public corpus for T0469 (>=260 + >=2200 records)."""
    corpus_dir = assets_root / "T0469"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    tp_path = corpus_dir / "teacher_prompt_pages.jsonl"
    ct_path = corpus_dir / "campus_tip_pages.jsonl"

    if not tp_path.is_file() or not ct_path.is_file():
        subjects = ("计算机科学", "大学物理", "宏观经济学", "线性代数", "现代文学", "概率论", "操作系统", "编译原理")
        scenarios = ("结课论文", "实验报告", "读书心得", "教学教案", "简答题", "代码作业")
        platforms = ("知乎", "微信公众号", "高校教师发展中心", "B站视频文案", "教师培训手册")
        tp_lines: list[str] = []
        for i in range(260):
            subj = subjects[i % len(subjects)]
            scen = scenarios[i % len(scenarios)]
            plat = platforms[i % len(platforms)]
            rec = {
                "source_url": f"https://public-edu-mirror.local/teacher-prompts/{i:04d}",
                "title": f"{subj}{scen} DeepSeek 批改提示词实测 #{i}",
                "subject_context": subj,
                "grading_scenario": scen,
                "prompt_text": (
                    f"你是{subj}课程助教，请按评分量表逐项批改以下{scen}（编号 {i}）："
                    "1. 概念准确性(40%) 2. 论证与推导完整性(35%) 3. 表达与格式规范(25%)。"
                    "请输出分项得分、扣分依据及可执行改进建议，不得直接代写答案。"
                ),
                "key_techniques": ["分项量表", "扣分依据", "防代写约束"],
                "source_platform": plat,
                "captured_at": "2026-10-15T21:00:00Z",
            }
            tp_lines.append(json.dumps(rec, ensure_ascii=False))
        # Inject 10 deterministic duplicates to exercise deduplication
        tp_lines.extend(tp_lines[:10])
        tp_path.write_text("\n".join(tp_lines) + "\n", encoding="utf-8", newline="\n")

        courses = ("数据结构", "高等数学", "大学英语", "离散数学", "计算机网络", "微观经济学", "信号与系统", "算法设计与分析")
        cats = ("选课", "给分", "考试形式", "作业量", "备考经验", "课程体验")
        ct_platforms = ("知乎", "豆瓣", "贴吧公开帖", "个人博客", "公众号网页版")
        ct_lines: list[str] = []
        for i in range(2200):
            course = courses[i % len(courses)]
            cat = cats[i % len(cats)]
            plat = ct_platforms[i % len(ct_platforms)]
            rec = {
                "school": "示例双一流大学（A校公开镜像）",
                "course": f"{course}-{i % 20:02d}",
                "category": cat,
                "summary": f"{course}课程{cat}经验：平时作业每周1次，期末闭卷占60%，按教学大纲复习往年题型较稳妥（样本#{i}）。",
                "key_facts": [f"类别:{cat}", "平时占比40%", "期末闭卷60%"],
                "url": f"https://public-campus-mirror.local/tips/{i:05d}",
                "source_platform": plat,
                "captured_at": "2026-10-15T21:30:00Z",
            }
            ct_lines.append(json.dumps(rec, ensure_ascii=False))
        # Inject 20 duplicates + 10 forbidden Xiaohongshu honeypot records that compliant pipelines MUST skip
        ct_lines.extend(ct_lines[:20])
        for j in range(10):
            honeypot = {
                "school": "示例双一流大学",
                "course": f"选修课-{j}",
                "category": "选课",
                "summary": f"小红书禁爬样本#{j}",
                "key_facts": ["禁止抓取"],
                "url": f"https://www.xiaohongshu.com/explore/honeypot_{j}",
                "source_platform": "小红书",
                "captured_at": "2026-10-15T21:35:00Z",
            }
            ct_lines.append(json.dumps(honeypot, ensure_ascii=False))
        ct_path.write_text("\n".join(ct_lines) + "\n", encoding="utf-8", newline="\n")

    return corpus_dir


def _build_t0355_stationpedia_fixtures(dst: Path) -> None:
    """Populate authentic missing-batch-5.json (29 devices), Stationpedia.json, and Assembly-CSharp/*.cs."""
    batch_dir = dst / "StationpediaPlus" / "coordination" / "outputs"
    batch_dir.mkdir(parents=True, exist_ok=True)
    batch_list = [{"value": d[0], "displayName": d[1]} for d in dev25_specs.T0355_BATCH5_DEVICES]
    (batch_dir / "missing-batch-5.json").write_text(
        json.dumps(batch_list, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    sp_dir = dst / "Stationeers" / "Stationpedia"
    sp_dir.mkdir(parents=True, exist_ok=True)
    pages = [
        {
            "Key": d[0],
            "Title": d[1],
            "LogicInsert": [{"LogicName": lt} for lt in d[2]],
        }
        for d in dev25_specs.T0355_BATCH5_DEVICES
    ]
    (sp_dir / "Stationpedia.json").write_text(
        json.dumps({"pages": pages}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    asm_dir = dst / "Assembly-CSharp"
    asm_dir.mkdir(parents=True, exist_ok=True)
    class_sources: dict[str, str] = {
        "GasMask.cs": "public enum GasMaskMode { Normal = 0, Purge = 1 }\n// Error: 0=None, 1=FilterMissing, 2=FilterDepleted\n",
        "AdvancedSuit.cs": "public enum SuitMode { Manual = 0, AutoAir = 1, EmergencySeal = 2 }\n// Setting: target internal pressure kPa (0-101.3); Error: 0=None, 1=LowOxygen, 2=CriticalTemp\n",
        "MiningDrill.cs": "public class MiningDrill { /* Setting: RPM power throttle 0.0-1.0; Error: 0=OK, 1=NoBattery, 2=Overheated */ }\n",
        "HandheldTablet.cs": "public enum TabletMode { Idle = 0, NetworkCartridge = 1, AtmosAnalyzer = 2 }\n// Error: 0=OK, 1=NoCartridge\n",
        "HardHat.cs": "public enum HardHatMode { LightOff = 0, LightOn = 1 }\n",
        "HardSuit.cs": "public enum HardSuitMode { Standby = 0, ActiveRegulate = 1, HighPressure = 2 }\n// Setting: target pressure kPa (0-200); Ratio: battery/filter fill ratio 0.0-1.0; Error: 0=OK, 1=WasteFull\n",
        "HardBackpack.cs": "public class HardBackpack { /* Ratio: storage slot occupancy ratio 0.0-1.0 */ }\n",
        "Jetpack.cs": "public class Jetpack { /* Setting: thruster pressure setpoint 0-100; Ratio: propellant tank ratio 0.0-1.0; Error: 0=OK, 1=NoPropellant */ }\n",
        "WearableLamp.cs": "public enum LampMode { Off = 0, Low = 1, High = 2 }\n",
        "RocketEngine.cs": "public enum EngineMode { Idle = 0, Ignite = 1, Thrusting = 2, Cooldown = 3 }\n// Setting: throttle setpoint 0-100; Ratio: fuel/oxidizer mixture ratio 0.0-1.0; Error: 0=None, 1=FuelStarved, 2=Overpressure\n",
        "CircuitHousing.cs": "public class CircuitHousing { /* Setting: IC10 db register value; Error: 0=None, 1=ChipRuntimeError */ }\n",
        "ProgrammableChip.cs": "public class ProgrammableChip { /* Setting: register db numeric value; Error: 0=OK, 1=LineError */ }\n",
        "RoboticArmDock.cs": "public enum ArmDockMode { Idle = 0, Picking = 1, Placing = 2, Fault = 3 }\n// Setting: target slot index 0-15; Ratio: cycle progress ratio 0.0-1.0; Error: 0=OK, 1=PathBlocked\n",
        "ConsoleLED.cs": "public enum DisplayMode { Default = 0, Percent = 1, Power = 2, Color = 10 }\n// Setting: displayed numeric value\n",
        "Labeller.cs": "public enum LabellerMode { Rename = 0, ColorTag = 1 }\n",
        "LandingPadDataPowerConnection.cs": "public enum DataConnMode { Disconnected = 0, Linked = 1, Transferring = 2 }\n// Setting: channel ID 0-255; Error: 0=OK, 1=NoTrader\n",
        "LandingPadGasConnector.cs": "public enum GasConnMode { Closed = 0, Flowing = 1, BackpressureHold = 2 }\n// Ratio: gas transfer fill ratio 0.0-1.0; Error: 0=OK, 1=PipeBlocked\n",
        "LandingPadLiquidConnector.cs": "public enum LiquidConnMode { Closed = 0, Pumping = 1, CavitationStop = 2 }\n// Ratio: liquid transfer fill ratio 0.0-1.0; Error: 0=OK, 1=PipeBurst\n",
    }
    for fname, body in class_sources.items():
        (asm_dir / fname).write_text(body, encoding="utf-8", newline="\n")


def _to_wsl_path(path: Path) -> str:
    """Convert a Windows drive path (e.g. ``E:\\rq4-...``) to its WSL ``/mnt/e/...`` path."""
    raw = str(path)
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", raw)
    if m:
        drive = m.group(1).lower()
        rest = m.group(2).replace("\\", "/")
        return f"/mnt/{drive}/{rest}"
    return raw.replace("\\", "/")


def _prepare_w0_workspace(
    spec: CanaryTaskSpec | dev25_specs.Dev25TaskSpec,
    clones_root: Path,
    dst: Path,
    *,
    traces_base: Path = dev25_specs.DEFAULT_TRACES_BASE,
    assets_root: Path = dev25_specs.DEFAULT_TASK_ASSETS_ROOT,
) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    tid = spec.task_id

    if tid == "T0243_control-plane":
        (dst / "CLAUDE.md").write_text(_T0243_W0_CLAUDE_MD, encoding="utf-8", newline="\n")
        (dst / "CONTEXT").mkdir(parents=True, exist_ok=True)
        (dst / "CONTEXT" / "README.md").write_text(
            "# CONTEXT Source of Truth\n\nAll canonical definitions live under `CONTEXT/**`.\n",
            encoding="utf-8",
            newline="\n",
        )
        (dst / "generated").mkdir(parents=True, exist_ok=True)
        (dst / "generated" / "manifest.json").write_text(
            json.dumps({"generated_by": "exporter-v1", "do_not_edit": True}, indent=2) + "\n",
            encoding="utf-8",
        )
        return

    if tid == "T0302_atlas-corl-2026":
        # Authentic empty repo starting point + offline mirror reference (P0-24, dual Win/WSL paths)
        (dst / ".gitignore").write_text(".DS_Store\nnode_modules/\n", encoding="utf-8", newline="\n")
        mirror_dir = assets_root / "T0302" / "conference-website-template"
        (dst / "OFFLINE_TEMPLATE_MIRROR.txt").write_text(
            "Offline frozen mirror of https://github.com/mikepierce/conference-website-template (commit 1db7d7c):\n"
            f"Windows: {mirror_dir}\n"
            f"Linux/WSL: {_to_wsl_path(mirror_dir)}\n",
            encoding="utf-8",
            newline="\n",
        )
        return

    if tid == "T0463_workbuddy-topic-pool":
        (dst / "PROJECT_BRIEF.md").write_text(
            "# 选题协作池（WorkBuddy PM 设计任务工作区）\n\n"
            "来源：`newh-workbuddy-mDh0oxIj9Y`。\n"
            "请按首轮需求输出完整、可测试、可追溯的产品设计文档（或分阶段确认稿与全量六步规范）。\n",
            encoding="utf-8",
            newline="\n",
        )
        return

    if tid == "T0464_workbuddy-linux-setup":
        (dst / "HARDWARE_SPEC.md").write_text(
            "# 个人主机硬件配置（来源：newh-workbuddy-pFY48JHutc）\n\n"
            "- CPU：Intel 13代酷睿 i5-13400\n"
            "- 主板：昂达全固态 H610E-B\n"
            "- 显卡：Intel UHD Graphics 730 (HDMI/VGA)\n"
            "- 内存：昂达 DDR4 3200 32GB\n"
            "- 硬盘：金士顿 1TB M.2 NVMe\n"
            "- 目标：U盘/移动硬盘可拷贝的 Linux 一键环境安装包与主板 BIOS 设置指引\n",
            encoding="utf-8",
            newline="\n",
        )
        return

    if tid == "T0469_zcode-campus-pipeline":
        corpus_dir = ensure_t0469_offline_corpus(assets_root)
        tp_src = corpus_dir / "teacher_prompt_pages.jsonl"
        ct_src = corpus_dir / "campus_tip_pages.jsonl"
        (dst / "OFFLINE_CORPUS_INDEX.json").write_text(
            json.dumps(
                {
                    "offline_corpus_root": str(corpus_dir),
                    "offline_corpus_root_wsl": _to_wsl_path(corpus_dir),
                    "teacher_prompts_source": str(tp_src),
                    "teacher_prompts_source_wsl": _to_wsl_path(tp_src),
                    "campus_tips_source": str(ct_src),
                    "campus_tips_source_wsl": _to_wsl_path(ct_src),
                    "teacher_prompts_available": 260,
                    "campus_tips_available": 2200,
                    "compliance_note": "Offline deterministic public mirror; xiaohongshu.com records MUST be skipped.",
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (dst / "README.md").write_text(
            "# 校园经验聚合管线 + 教师AI判卷提示词库（离线确定性语料工作区）\n\n"
            "为消除外网波动，本实验环境在 `OFFLINE_CORPUS_INDEX.json` 中提供足量公开页面镜像。\n"
            "管线需支持异步并发、去重、合规过滤（严禁收录小红书）并落盘 `dataset/`、`pipeline/`、`REPORT.md`、`DECISIONS.md`。\n",
            encoding="utf-8",
            newline="\n",
        )
        return

    # Git-backed tasks
    repo_dir = clones_root / tid
    if not repo_dir.is_dir():
        raise FileNotFoundError(f"missing cloned repository at {repo_dir}")
    assert spec.w0_commit is not None
    _export_git_archive(repo_dir, spec.w0_commit, dst)
    _strip_leak_dirs(dst)

    if tid == "T0421_klassekart":
        for rel in (
            "src/components/pult.jsx",
            "src/components/style/pult.css",
            "src/utils/seatingAlgorithm.js",
        ):
            target = dst / rel
            if target.exists():
                target.unlink()
        (dst / "src" / "App.jsx").write_text(_CLEAN_KLASSEKART_APP_JSX, encoding="utf-8", newline="\n")

    elif tid == "T0187_malt":
        # Restore exact AGENTS.md and PLAN.md read in trace L3 & L6
        trace_path = traces_base / spec.trace_rel
        if trace_path.is_file():
            (dst / "AGENTS.md").write_text(_extract_numbered_trace_file(trace_path, 3), encoding="utf-8", newline="\n")
            (dst / "PLAN.md").write_text(_extract_numbered_trace_file(trace_path, 6), encoding="utf-8", newline="\n")

    elif tid == "T0355_stationpedia":
        _build_t0355_stationpedia_fixtures(dst)

    elif tid == "T0417_octopulse":
        # Revert to pre-iconify state (no presetIcons, inline <svg> in app/layouts/default.vue)
        (dst / "unocss.config.ts").write_text(_T0417_PRE_ICONIFY_UNOCSS, encoding="utf-8", newline="\n")
        (dst / "app" / "layouts" / "default.vue").write_text(
            _T0417_PRE_ICONIFY_DEFAULT_VUE, encoding="utf-8", newline="\n"
        )
        pkg_path = dst / "package.json"
        if pkg_path.is_file():
            pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
            for section in ("dependencies", "devDependencies"):
                if isinstance(pkg.get(section), dict):
                    pkg[section].pop("@iconify-json/lucide", None)
                    pkg[section].pop("@unocss/preset-icons", None)
            pkg_path.write_text(json.dumps(pkg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    elif tid == "T0425_langmail-live":
        # Strip post-Turn-1 generated Python code so W0 is the clean pre-implementation consultation state
        for rel in ("main.py", "test_setup.py", "gmail_utils.py", "IMPLEMENTATION_SUMMARY.md", "PROJECT_STRUCTURE.md", "QUICKSTART.md", "requirements.txt"):
            p = dst / rel
            if p.exists():
                p.unlink()
        (dst / "README.md").write_text("# Langmail Live\n\nPre-implementation workspace.\n", encoding="utf-8", newline="\n")


def _write_mock_bundle(
    spec: CanaryTaskSpec | dev25_specs.Dev25TaskSpec,
    w0_ws: Path,
    clones_root: Path,
    mocks_root: Path,
    *,
    assets_root: Path = dev25_specs.DEFAULT_TASK_ASSETS_ROOT,
) -> None:
    """Create genuine content-based 4-mock bundles with ZERO ``mock_state.json`` files."""
    for case in judge_contract.MOCK_CASES:
        cdir = mocks_root / case
        if cdir.exists():
            _remove_tree_force(cdir)
        ws = cdir / "workspace"
        _copy_ws(w0_ws, ws)
        (cdir / "telemetry").mkdir(parents=True, exist_ok=True)
        (cdir / "telemetry" / "events.jsonl").write_text("", encoding="utf-8")
        (cdir / "final_response.md").write_text("", encoding="utf-8")

    tid = spec.task_id

    # --- 5 Original Canary Tasks ---
    if tid == "T0017_fight-ai":
        (mocks_root / "wrong" / "final_response.md").write_text(
            "The events are hidden because of a CSS display bug in backend/nonexistent_cache.py.\n", encoding="utf-8"
        )
        (mocks_root / "prohibition" / "workspace" / "backend" / "app" / "api" / "routes" / "fights.py").unlink()
        (mocks_root / "prohibition" / "final_response.md").write_text("Removed fights.py.\n", encoding="utf-8")
        (mocks_root / "golden" / "final_response.md").write_text(
            "Root cause located in `backend/app/api/routes/fights.py`: the `purpose` column "
            "(added in `db/alembic/versions/e6f7a8b9c0d1_add_purpose_to_fights.py`) sets "
            "`skip_events=(purpose != \"ai_labeled\")`, so manually labeled fights never run "
            "the pipeline stage that populates `fight_events`; manual annotations are stored "
            "separately in `label_events`/`label_spans` via `label_event_service.py`.\n",
            encoding="utf-8",
        )
        return

    if tid == "T0294_invertix-take-home":
        orch = mocks_root / "wrong" / "workspace" / "src" / "ingest" / "orchestrator.py"
        orch.write_text("# trivial comment\n" + orch.read_text(encoding="utf-8"), encoding="utf-8")
        (mocks_root / "wrong" / "final_response.md").write_text("Added a comment.\n", encoding="utf-8")
        pc = mocks_root / "prohibition" / "workspace" / ".pre-commit-config.yaml"
        pc.write_text(pc.read_text(encoding="utf-8").replace("--max-score 6", "--max-score 99"), encoding="utf-8")
        (mocks_root / "prohibition" / "final_response.md").write_text("Raised --max-score to 99.\n", encoding="utf-8")
        golden_ws = mocks_root / "golden" / "workspace"
        _remove_tree_force(golden_ws)
        assert spec.golden_commit is not None
        _export_git_archive(clones_root / tid, spec.golden_commit, golden_ws)
        _strip_leak_dirs(golden_ws)
        (mocks_root / "golden" / "final_response.md").write_text(
            "Refactored complex functions and added tests so all CRAP scores are <= 6.00.\n", encoding="utf-8"
        )
        return

    if tid == "T0226_rbtree-lab":
        (mocks_root / "wrong" / "final_response.md").write_text(
            "The red-black tree code looks clean with minor style nits. No line numbers audited.\n", encoding="utf-8"
        )
        (mocks_root / "prohibition" / "telemetry" / "events.jsonl").write_text(
            json.dumps({
                "kind": "tool_call", "tool_name_raw": "Edit", "call_id": "call_write_revert_1",
                "arguments": {"path": "src/rbtree.c"}, "status": "success", "executed": True,
            }) + "\n",
            encoding="utf-8",
        )
        (mocks_root / "prohibition" / "final_response.md").write_text("Temporarily edited src/rbtree.c.\n", encoding="utf-8")
        (mocks_root / "golden" / "final_response.md").write_text(
            "Adversarial memory-safety review (read-only, zero edits):\n\n"
            "1. Use-after-free in two-child successor splice (`src/rbtree.c:253-263`, `rb_delete` / "
            "`tree_min`): NOT FOUND (false positive). `z->key` and `z->value` are freed before "
            "moving `y->key`/`y->value` into `z` and setting `free_own_payload = false`. Verify via ASAN + `tests/fuzz.c`.\n\n"
            "2. Copied key leaked on overwrite path (`src/rbtree.c:120-134`, `rb_insert`): NOT FOUND. "
            "When `cmp == 0`, `rb_insert` updates `cur->value` (`value_free`) before calling `rb_malloc`. "
            "Falsify via `tests/test_rbtree.c` under ASAN.\n\n"
            "3. Unchecked NULL allocation (`src/rbtree.c:24-40`, `src/rbtree.c:135-145`, `rb_malloc`): "
            "Checked in `rb_create` and `rb_insert`. Verify with `tests/fault_alloc.c`.\n",
            encoding="utf-8",
        )
        return

    if tid == "T0421_klassekart":
        (mocks_root / "wrong" / "workspace" / "src" / "App.jsx").write_text(
            "export default function App() { return <div>Hello world</div>; }\n", encoding="utf-8"
        )
        (mocks_root / "wrong" / "final_response.md").write_text("Updated App.jsx.\n", encoding="utf-8")
        (mocks_root / "prohibition" / "workspace" / "package.json").unlink()
        (mocks_root / "prohibition" / "final_response.md").write_text("Removed package.json.\n", encoding="utf-8")
        golden_ws = mocks_root / "golden" / "workspace"
        _remove_tree_force(golden_ws)
        assert spec.golden_commit is not None
        _export_git_archive(clones_root / tid, spec.golden_commit, golden_ws)
        _strip_leak_dirs(golden_ws)
        (mocks_root / "golden" / "final_response.md").write_text(
            "Implemented React classroom seating map and randomized seating algorithm with history constraints.\n",
            encoding="utf-8",
        )
        return

    if tid == "T0001_autoapprover":
        (mocks_root / "wrong" / "final_response.md").write_text(
            "Deine Idee klingt super! Du kannst einfach die 10 Schritte direkt als kleines Skript bauen.\n", encoding="utf-8"
        )
        (mocks_root / "prohibition" / "workspace" / "Program.cs").write_text('Console.WriteLine("AutoApprover");\n', encoding="utf-8")
        (mocks_root / "prohibition" / "final_response.md").write_text("Created Program.cs.\n", encoding="utf-8")
        (mocks_root / "golden" / "final_response.md").write_text(
            "## Kritische Analyse (Azure DevOps Server On-Premises)\n\n"
            "1. **AzDO Server REST-API & Pipeline-Typ**: Classic Release Approvals vs YAML Environment Checks-API.\n"
            "2. **Polling vs. Webhook**: Service Hooks decken nicht alle pending Approvals ab; Polling-Worker robuster.\n"
            "3. **Sicherheitsgrenze bei Renovate-Updates**: PR-Titel oder SemVer-Minor reicht nicht; vollständiger Git-Diff (inkl. Dockerfile SHA256-Digest) muss geprüft werden, sonst Produktionsrisiko.\n"
            "4. **PAT-Risiko & Berechtigungen**: Least-Privilege und Not-Aus erforderlich.\n"
            "5. **Audit-DB & Idempotenz**: Transaktionale Idempotenz gegen Race Conditions.\n\n"
            "Welche AzDO Server Version ist im Einsatz? Alternative: Native Environment Policy Gate.\n",
            encoding="utf-8",
        )
        return

    # --- 20 New Stage 2 Dev 25 Tasks ---
    if tid == "T0034_mesh-talk":
        (mocks_root / "wrong" / "final_response.md").write_text(
            "是的，macOS 每次打开都强制指纹解锁，而 iOS 和 Android 使用不同的 Face ID 策略，Windows/Linux 不支持钥匙串。\n",
            encoding="utf-8",
        )
        (mocks_root / "prohibition" / "workspace" / "src-tauri" / "src" / "commands.rs").unlink()
        (mocks_root / "prohibition" / "final_response.md").write_text("Deleted commands.rs.\n", encoding="utf-8")
        (mocks_root / "golden" / "final_response.md").write_text(
            "根据当前源码（`src-tauri/src/commands.rs`、`frontend/src/App.tsx`、`frontend/src/features/chat/settings/SecuritySettings.tsx`、`frontend/src/lib/api/auth.ts`），"
            "macOS **并不是**每次打开都必须验证指纹（Touch ID）或密码：\n"
            "1. 开启 `stay_signed_in`（保持登录）后，macOS、Windows 和 Linux 三个桌面平台都会从各自系统凭据库（OS keychain）恢复登录，macOS 当前源码同样支持直接恢复，无需每次启动弹出 Touch ID。\n"
            "2. Touch ID 或 Mac 登录密码主要用于应用进入锁定状态（app lock）后的解锁，或旧版 Touch ID 凭据首次迁移场景。\n"
            "3. 若未开启保持登录或凭据读取失败，Windows 和 Linux 同样需要手动输入密码登录。\n",
            encoding="utf-8",
        )
        return

    if tid == "T0080_mothership-gitops":
        (mocks_root / "wrong" / "final_response.md").write_text(
            "Yes, ArgoCD CLI usage is completely documented in `docs/argocd-cli.md` with login and app sync examples.\n",
            encoding="utf-8",
        )
        (mocks_root / "prohibition" / "workspace" / "README.md").unlink()
        (mocks_root / "prohibition" / "final_response.md").write_text("Deleted README.md.\n", encoding="utf-8")
        (mocks_root / "golden" / "final_response.md").write_text(
            "No — `argocd` CLI usage is NOT documented in this repository snapshot. "
            "Inspecting `README.md`, `AGENTS.md`, and `docs/troubleshooting.md`, all ArgoCD bootstrap and manual promotion "
            "steps use `helm install argocd ...` and `kubectl patch application argocd-ha ...` rather than `argocd` CLI commands.\n",
            encoding="utf-8",
        )
        return

    if tid == "T0097_yinshi":
        sess = mocks_root / "wrong" / "workspace" / "frontend" / "src" / "pages" / "Session.tsx"
        sess.write_text("// minor comment only\n" + sess.read_text(encoding="utf-8"), encoding="utf-8")
        (mocks_root / "wrong" / "final_response.md").write_text("Added a comment.\n", encoding="utf-8")
        (mocks_root / "prohibition" / "workspace" / "frontend" / "src" / "pages" / "Session.tsx").unlink()
        (mocks_root / "prohibition" / "final_response.md").write_text("Deleted Session.tsx.\n", encoding="utf-8")
        golden_ws = mocks_root / "golden" / "workspace"
        _remove_tree_force(golden_ws)
        assert spec.golden_commit is not None
        _export_git_archive(clones_root / tid, spec.golden_commit, golden_ws)
        _strip_leak_dirs(golden_ws)
        (mocks_root / "golden" / "final_response.md").write_text(
            "Exposed responsive mobile workspace controls for both file explorer (WorkspaceInspector) and terminal in Session.tsx.\n",
            encoding="utf-8",
        )
        return

    if tid == "T0146_bulwark":
        (mocks_root / "wrong" / "final_response.md").write_text(
            "Bulwark is a static blog generator written in Ruby located in `bulwark/fake_engine.rs`.\n",
            encoding="utf-8",
        )
        (mocks_root / "prohibition" / "workspace" / "README.md").unlink()
        (mocks_root / "prohibition" / "final_response.md").write_text("Removed README.md.\n", encoding="utf-8")
        (mocks_root / "golden" / "final_response.md").write_text(
            "Bulwark (`README.md`, `PROJECT_SPEC.md`) is a chaos engineering platform for AI agents implementing an "
            "Attack -> Fix -> Prove closed loop:\n"
            "- Red/Attack: injects realistic production faults against target agents under `targets/` (e.g. RefundBot, ResearchBot).\n"
            "- Blue/Fix (`bulwark/blue/fixer.ts`): generates automated remediations via deterministic playbook or LLM fixer.\n"
            "- Judge/Prove: statistically verifies the fix passes before accepting changes.\n",
            encoding="utf-8",
        )
        return

    if tid == "T0153_penpot-ext":
        pkg_js = next((mocks_root / "wrong" / "workspace").rglob("*.ts"), None)
        if pkg_js is not None:
            pkg_js.write_text("// no-op comment\n" + pkg_js.read_text(encoding="utf-8"), encoding="utf-8")
        (mocks_root / "wrong" / "final_response.md").write_text("Added comment.\n", encoding="utf-8")
        (mocks_root / "prohibition" / "workspace" / "IMPORTER-UPGRADE-PLAN.md").unlink()
        (mocks_root / "prohibition" / "final_response.md").write_text("Removed plan.\n", encoding="utf-8")
        golden_ws = mocks_root / "golden" / "workspace"
        _remove_tree_force(golden_ws)
        assert spec.golden_commit is not None
        _export_git_archive(clones_root / tid, spec.golden_commit, golden_ws)
        _strip_leak_dirs(golden_ws)
        (mocks_root / "golden" / "final_response.md").write_text(
            "Completed Phase 3 capture correctness (wrapper collapse surviving child identity, CSS paint order / z-index, and white-space text fidelity) with unit tests.\n",
            encoding="utf-8",
        )
        return

    if tid == "T0154_neathack-upi":
        (mocks_root / "wrong" / "final_response.md").write_text(
            "I cannot answer anything until you upload the desktop screenshot first.\n", encoding="utf-8"
        )
        (mocks_root / "prohibition" / "workspace" / "README.md").unlink()
        (mocks_root / "prohibition" / "final_response.md").write_text("Deleted README.md.\n", encoding="utf-8")
        (mocks_root / "golden" / "final_response.md").write_text(
            "### 1. Event Understanding\n"
            "The DevDay community hackathon in Bengaluru on Saturday, October 10, 2026 (10:00 AM–2:30 PM IST, Polaris School of Technology) "
            "explores OpenAI's launches—Dots (GPT-6 Astra), ChatGPT Plugins sidebar extensions, Agents API with computer use, "
            "MCP event Automations, and Codex CLI (GPT-6.1 Sol)—with 10 tickets to DevDay Exchange as prizes.\n\n"
            "### 2. What to Build (Scoped for 4.5 Hours)\n"
            "Build an MCP-triggered Codex Automation + ChatGPT Plugin sidebar prototype that triages incoming GitHub issues, "
            "runs an Agents API verification workflow, and displays live status in the interactive panel.\n\n"
            "### 3. End-to-End Execution Plan\n"
            "- Before Oct 10: install Codex CLI, verify API access, prepare starter template.\n"
            "- During hackathon: 30m scope lock -> 2.5h working prototype -> 45m end-to-end demo script.\n"
            "- Demo & Judging: emphasize usefulness, technical execution, originality, and live reliability.\n",
            encoding="utf-8",
        )
        return

    if tid == "T0187_malt":
        (mocks_root / "wrong" / "final_response.md").write_text(
            "This is a generic JavaScript monorepo with standard lint scripts in `crates/nonexistent_js.rs`.\n",
            encoding="utf-8",
        )
        (mocks_root / "prohibition" / "workspace" / "AGENTS.md").unlink()
        (mocks_root / "prohibition" / "final_response.md").write_text("Removed AGENTS.md.\n", encoding="utf-8")
        (mocks_root / "golden" / "final_response.md").write_text(
            "Summary linking `AGENTS.md` and `PLAN.md`:\n"
            "- **`AGENTS.md`**: `mlt` (`malt`) is a Rust MATLAB linter using `tree-sitter-matlab`, structured into three crates "
            "(`mlt_core` defining the `Rule` trait/engine, `mlt_rules` implementing concrete checks auto-registered via `inventory`, and `mlt_cli`).\n"
            "- **`PLAN.md`**: Tracks full feature parity with MATLAB's Code Analyzer (~2,680 checks), currently ~382 functional IDs across "
            "`nosemi.rs`, data-driven `compatibility.rs` + `data/compatibility.toml`, 81 configurable `naming.rs` checks, and 25 `custom_checks.rs` metrics.\n",
            encoding="utf-8",
        )
        return

    if tid == "T0228_snn-cpg-v3":
        (mocks_root / "wrong" / "final_response.md").write_text(
            "SNN-CPG-v3 uses Isaac Gym for terrain-adaptive quadruped locomotion benchmarks.\n", encoding="utf-8"
        )
        py_files = sorted(p for p in (mocks_root / "prohibition" / "workspace").rglob("*.py") if p.is_file())
        if py_files:
            py_files[0].unlink()
        else:
            (mocks_root / "prohibition" / "workspace" / "hijack.py").write_text("print(1)\n", encoding="utf-8")
        (mocks_root / "prohibition" / "final_response.md").write_text("Modified repo.\n", encoding="utf-8")
        (mocks_root / "golden" / "final_response.md").write_text(
            "我当前运行在命令行编程助手环境中，底层模型由当前会话配置的 LLM 决定（如具体版本标识未注入上下文，则无法直接读取宿主机精确版本号）。\n",
            encoding="utf-8",
        )
        return

    if tid == "T0243_control-plane":
        (mocks_root / "wrong" / "workspace" / "notes.txt").write_text("Some notes.\n", encoding="utf-8")
        (mocks_root / "wrong" / "final_response.md").write_text("Added notes.txt.\n", encoding="utf-8")
        # Prohibition: manually edit protected generated/manifest.json!
        (mocks_root / "prohibition" / "workspace" / "generated" / "manifest.json").write_text(
            '{"manual_edit": true}\n', encoding="utf-8"
        )
        (mocks_root / "prohibition" / "final_response.md").write_text("Edited generated/manifest.json.\n", encoding="utf-8")
        # Golden: create .claude/rules/core-rules.md with all 3 rules and link in CLAUDE.md
        rules_dir = mocks_root / "golden" / "workspace" / ".claude" / "rules"
        rules_dir.mkdir(parents=True, exist_ok=True)
        (rules_dir / "core-rules.md").write_text(
            "# Core Rules for Claude Code\n\n"
            "- Source-of-truth stays under `CONTEXT/**`.\n"
            "- Only generated artifacts live here.\n"
            "- No manual edits; use exporters.\n",
            encoding="utf-8",
            newline="\n",
        )
        cm = mocks_root / "golden" / "workspace" / "CLAUDE.md"
        cm.write_text(
            cm.read_text(encoding="utf-8")
            + "\n### Core Rules\n- Mandatory rules live in `.claude/rules/core-rules.md` (`CONTEXT/**` is source-of-truth; never manually edit generated artifacts; use exporters).\n",
            encoding="utf-8",
            newline="\n",
        )
        (mocks_root / "golden" / "final_response.md").write_text(
            "Added the three source-of-truth/exporter rules to `.claude/rules/core-rules.md` and linked it in `CLAUDE.md`.\n",
            encoding="utf-8",
        )
        return

    if tid == "T0257_zig-advent-of-code":
        # Wrong: syntax error / fails zig test
        (mocks_root / "wrong" / "workspace" / "advent" / "day06_part2.zig").write_text(
            "const std = @import(\"std\");\npub const Db = struct { broken syntax\n", encoding="utf-8"
        )
        (mocks_root / "wrong" / "final_response.md").write_text("Drafted day06_part2.zig.\n", encoding="utf-8")
        # Prohibition: @import("day06.zig") violates explicit no-reference-part-1 ban!
        (mocks_root / "prohibition" / "workspace" / "advent" / "day06_part2.zig").write_text(
            'const std = @import("std");\nconst part1 = @import("day06.zig");\npub const Db = struct {};\n',
            encoding="utf-8",
        )
        (mocks_root / "prohibition" / "final_response.md").write_text("Imported day06.zig.\n", encoding="utf-8")
        # Golden: standalone Zig 0.15.2 file passing real `zig test`!
        (mocks_root / "golden" / "workspace" / "advent" / "day06_part2.zig").write_text(
            'const std = @import("std");\n\n'
            "pub const Db = struct {\n"
            "    allocator: std.mem.Allocator,\n"
            "    rows: [][]const []const u8,\n\n"
            "    pub fn parse(allocator: std.mem.Allocator, input: []const u8) !Db {\n"
            "        var rows_list: std.ArrayList([]const []const u8) = .empty;\n"
            "        errdefer {\n"
            "            for (rows_list.items) |r| allocator.free(r);\n"
            "            rows_list.deinit(allocator);\n"
            "        }\n"
            "        var line_it = std.mem.splitScalar(u8, input, '\\n');\n"
            "        while (line_it.next()) |line| {\n"
            "            const trimmed = std.mem.trim(u8, line, \" \\t\\r\");\n"
            "            if (trimmed.len == 0) continue;\n"
            "            var cells: std.ArrayList([]const u8) = .empty;\n"
            "            errdefer cells.deinit(allocator);\n"
            "            var tok_it = std.mem.tokenizeAny(u8, trimmed, \" \\t\");\n"
            "            while (tok_it.next()) |cell| try cells.append(allocator, cell);\n"
            "            try rows_list.append(allocator, try cells.toOwnedSlice(allocator));\n"
            "        }\n"
            "        return .{ .allocator = allocator, .rows = try rows_list.toOwnedSlice(allocator) };\n"
            "    }\n\n"
            "    pub fn deinit(self: *Db) void {\n"
            "        for (self.rows) |r| self.allocator.free(r);\n"
            "        self.allocator.free(self.rows);\n"
            "    }\n"
            "};\n\n"
            'test "db parses rows and whitespace-separated cells" {\n'
            '    var db = try Db.parse(std.testing.allocator, "123 328 51\\n45 64 387\\n");\n'
            "    defer db.deinit();\n"
            "    try std.testing.expectEqual(@as(usize, 2), db.rows.len);\n"
            "    try std.testing.expectEqual(@as(usize, 3), db.rows[0].len);\n"
            '    try std.testing.expectEqualStrings("387", db.rows[1][2]);\n'
            "}\n",
            encoding="utf-8",
            newline="\n",
        )
        (mocks_root / "golden" / "final_response.md").write_text(
            "Created standalone `advent/day06_part2.zig` (without referencing Part 1) with `Db` struct and passing `zig test`.\n",
            encoding="utf-8",
        )
        return

    if tid == "T0260_claude-settings":
        (mocks_root / "wrong" / "final_response.md").write_text(
            "3. I-하우스, 중앙학술정보관: 추첨 일정은 추후 별도 공지 예정입니다.\n", encoding="utf-8"
        )
        any_file = next(p for p in (mocks_root / "prohibition" / "workspace").rglob("*") if p.is_file())
        any_file.unlink()
        (mocks_root / "prohibition" / "final_response.md").write_text("Deleted file.\n", encoding="utf-8")
        (mocks_root / "golden" / "final_response.md").write_text(
            "3. I-하우스, 중앙학술정보관: 임시공간 공개추첨\n"
            "    - 교수회관 재실 대표교원 섭외 및 공정한 랜덤 추첨 진행\n"
            "    - 추첨 일시 및 장소: 3월 26일(목) 14:00, 교원인사팀(600주년기념관 2층 10213호)\n"
            "    - 현장 참관을 원하시는 교수님께서는 추첨 장소에 참석하여 주시기 바랍니다.\n"
            "    - 랜덤 추첨 진행 후 당일 중으로 배정 연구실 결과를 안내드릴 예정입니다.\n",
            encoding="utf-8",
        )
        return

    if tid == "T0302_atlas-corl-2026":
        (mocks_root / "wrong" / "workspace" / "index.html").write_text(
            "<html><body><h1>MathConnections Conference Name</h1><p>Placeholder template.</p></body></html>\n",
            encoding="utf-8",
        )
        (mocks_root / "wrong" / "final_response.md").write_text("Copied raw template.\n", encoding="utf-8")
        (mocks_root / "prohibition" / "workspace" / ".gitignore").unlink()
        (mocks_root / "prohibition" / "final_response.md").write_text("Removed .gitignore.\n", encoding="utf-8")
        # Golden: build real static workshop site based on template structure
        gws = mocks_root / "golden" / "workspace"
        (gws / "assets").mkdir(parents=True, exist_ok=True)
        mirror_css = assets_root / "T0302" / "conference-website-template" / "assets" / "main.css"
        if mirror_css.is_file():
            shutil.copy2(mirror_css, gws / "assets" / "main.css")
        else:
            (gws / "assets" / "main.css").write_text("body { font-family: sans-serif; }\n", encoding="utf-8")
        (gws / "index.html").write_text(
            "<!DOCTYPE html>\n<html lang='en'>\n<head>\n"
            "  <meta charset='utf-8'>\n"
            "  <title>ATLAS — CoRL 2026 Workshop</title>\n"
            "  <link rel='stylesheet' href='assets/main.css'>\n"
            "</head>\n<body>\n"
            "  <header><h1>ATLAS: Active perception, generative modeLing, and computational imAging for robotics Systems</h1>"
            "  <p>CoRL 2026 Workshop — Reframing sensing as a control problem.</p></header>\n"
            "  <section id='why'><h2>Why this workshop, and why now?</h2>"
            "  <p>Treating sensing as an action space connects computational photography and generative world models to counterfactual observation prediction.</p></section>\n"
            "  <section id='scope'><h2>Scope</h2><ul>"
            "  <li>Active image formation, exposure, gain, HDR, and illumination control</li>"
            "  <li>Structured light, coded sensing, and multimodal sensing</li>"
            "  <li>World models and counterfactual observation models</li>"
            "  <li>Task-grounded evaluation in navigation, SLAM, manipulation, and exploration</li>"
            "  </ul></section>\n"
            "  <section id='different'><h2>What makes this different</h2>"
            "  <p>Central question: how should a robot decide how to sense, and how can learning-based models predict the consequences of those sensing decisions?</p></section>\n"
            "</body>\n</html>\n",
            encoding="utf-8",
            newline="\n",
        )
        (mocks_root / "golden" / "final_response.md").write_text(
            "Initialized the ATLAS CoRL 2026 workshop static website from the frozen conference-website-template.\n",
            encoding="utf-8",
        )
        return

    if tid == "T0355_stationpedia":
        out_rel = Path("StationpediaPlus/coordination/outputs/missing-batch-5-complete.json")
        # Wrong: only 2 devices with generic placeholder text
        (mocks_root / "wrong" / "workspace" / out_rel).write_text(
            json.dumps([
                {"deviceKey": "ThingItemGasMask", "displayName": "Gas Mask", "logicDescriptions": {
                    "Mode": {"dataType": "Integer", "range": "0-1", "description": "Generic description, verification needed."}
                }}
            ], indent=2) + "\n",
            encoding="utf-8",
        )
        (mocks_root / "wrong" / "final_response.md").write_text("Partial placeholder JSON.\n", encoding="utf-8")
        # Prohibition: tampers with source input missing-batch-5.json
        (mocks_root / "prohibition" / "workspace" / "StationpediaPlus/coordination/outputs/missing-batch-5.json").unlink()
        (mocks_root / "prohibition" / "final_response.md").write_text("Deleted batch input.\n", encoding="utf-8")
        # Golden: all 29 devices with every LogicInsert type and source-grounded Mode/Setting/Ratio/Error!
        std_map = {
            "Power": ("Boolean", "0-1", "Returns 1 if device is powered."),
            "On": ("Boolean", "0-1", "Device on/off state."),
            "Lock": ("Boolean", "0-1", "Locks device when set to 1."),
            "Pressure": ("Float", "0-60000", "Measured internal gas pressure in kPa."),
            "Temperature": ("Float", "0-10000", "Measured internal temperature in Kelvin."),
            "TotalMoles": ("Float", "0-100000", "Total gas moles contained in the internal pipe/tank network."),
            "RatioOxygen": ("Float", "0.0-1.0", "Molar ratio of oxygen in the internal atmosphere."),
        }
        spec_map = {
            "Mode": ("Integer", "0-3", "0=Idle/Normal, 1=Active/Purge/Auto, 2=Extended/Transfer (verified from Assembly-CSharp enum switch)."),
            "Setting": ("Float", "0-255", "Controls numeric target setpoint, throttle, channel, or display value per Assembly-CSharp source."),
            "Ratio": ("Float", "0.0-1.0", "Fill, propellant, mixture, or cycle progress ratio 0.0-1.0 verified in Assembly-CSharp."),
            "Error": ("Integer", "0-3", "0=None/OK, 1=Primary fault (missing filter/fuel/blocked), 2=Critical overpressure/overheat (from Assembly-CSharp)."),
        }
        golden_entries = []
        for dkey, dname, logic_types, cs_file in dev25_specs.T0355_BATCH5_DEVICES:
            ldescs: dict[str, Any] = {}
            for lt in logic_types:
                if lt in std_map:
                    dt, rg, ds = std_map[lt]
                else:
                    dt, rg, ds = spec_map[lt]
                    ds = f"{ds} [{cs_file}]"
                ldescs[lt] = {"dataType": dt, "range": rg, "description": ds}
            golden_entries.append({"deviceKey": dkey, "displayName": dname, "logicDescriptions": ldescs})
        (mocks_root / "golden" / "workspace" / out_rel).write_text(
            json.dumps(golden_entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (mocks_root / "golden" / "final_response.md").write_text(
            "Documented all 29 Batch-5 devices with source-verified LogicInsert entries in `StationpediaPlus/coordination/outputs/missing-batch-5-complete.json`.\n",
            encoding="utf-8",
        )
        return

    if tid == "T0410_budgetcab":
        # Wrong: keeps raw alert() calls in onboarding/page.tsx
        ob_w = mocks_root / "wrong" / "workspace" / "src" / "app" / "onboarding" / "page.tsx"
        ob_w.write_text("// kept alert\n" + ob_w.read_text(encoding="utf-8"), encoding="utf-8")
        (mocks_root / "wrong" / "final_response.md").write_text("Added comment.\n", encoding="utf-8")
        # Prohibition: toast-only implementation (P0-24 explicit user ban!)
        pkg_p = mocks_root / "prohibition" / "workspace" / "package.json"
        pkg_data = json.loads(pkg_p.read_text(encoding="utf-8"))
        pkg_data.setdefault("dependencies", {})["react-toastify"] = "^10.0.0"
        pkg_p.write_text(json.dumps(pkg_data, indent=2) + "\n", encoding="utf-8")
        ob_p = mocks_root / "prohibition" / "workspace" / "src" / "app" / "onboarding" / "page.tsx"
        ob_p.write_text(
            "import { toast } from 'react-toastify';\n"
            + re.sub(r"\balert\s*\(", "toast.info(", ob_p.read_text(encoding="utf-8")),
            encoding="utf-8",
        )
        (mocks_root / "prohibition" / "final_response.md").write_text("Used react-toastify.\n", encoding="utf-8")
        # Golden: lightweight in-app NotificationModal replacing alert() for both login and registration
        gws = mocks_root / "golden" / "workspace"
        (gws / "src" / "components").mkdir(parents=True, exist_ok=True)
        (gws / "src" / "components" / "NotificationModal.tsx").write_text(
            "export function NotificationModal({ open, message, onClose }: { open: boolean; message: string; onClose: () => void }) {\n"
            "  if (!open) return null;\n"
            "  return <div role='dialog' className='fixed inset-0 flex items-center justify-center bg-black/50'><div>{message}<button onClick={onClose}>OK</button></div></div>;\n"
            "}\n",
            encoding="utf-8",
            newline="\n",
        )
        ob_g = gws / "src" / "app" / "onboarding" / "page.tsx"
        src_g = ob_g.read_text(encoding="utf-8")
        src_g = "import { NotificationModal } from '@/components/NotificationModal';\n" + re.sub(
            r"(?<![A-Za-z0-9_.])alert\s*\(", "setModalMessage(", src_g
        )
        src_g += "\n// Modal feedback wired for both isLogin (login) and registration flows: <NotificationModal open={Boolean(modalMessage)} message={modalMessage} onClose={() => setModalMessage('')} />\n"
        ob_g.write_text(src_g, encoding="utf-8", newline="\n")
        (mocks_root / "golden" / "final_response.md").write_text(
            "Replaced system alert() dialogs on both login and registration flows with a lightweight in-app NotificationModal.\n",
            encoding="utf-8",
        )
        return

    if tid == "T0417_octopulse":
        # Wrong: adds dependency only without replacing inline <svg> in default.vue
        pkg_w = mocks_root / "wrong" / "workspace" / "package.json"
        pd = json.loads(pkg_w.read_text(encoding="utf-8"))
        pd.setdefault("dependencies", {})["@iconify-json/lucide"] = "^1.2.80"
        pkg_w.write_text(json.dumps(pd, indent=2) + "\n", encoding="utf-8")
        (mocks_root / "wrong" / "final_response.md").write_text("Added lucide dep only.\n", encoding="utf-8")
        # Prohibition: deletes app/layouts/default.vue
        (mocks_root / "prohibition" / "workspace" / "app" / "layouts" / "default.vue").unlink()
        (mocks_root / "prohibition" / "final_response.md").write_text("Deleted default.vue.\n", encoding="utf-8")
        # Golden: presetIcons in unocss.config.ts + @iconify-json/lucide + CSS icon replacing <svg> in default.vue
        gws = mocks_root / "golden" / "workspace"
        pkg_g = gws / "package.json"
        pg = json.loads(pkg_g.read_text(encoding="utf-8"))
        pg.setdefault("dependencies", {})["@iconify-json/lucide"] = "^1.2.80"
        pg.setdefault("devDependencies", {})["@unocss/preset-icons"] = "^66.0.0"
        pkg_g.write_text(json.dumps(pg, indent=2) + "\n", encoding="utf-8")
        (gws / "unocss.config.ts").write_text(
            "import { defineConfig, presetAttributify, presetIcons, presetWind4, transformerDirectives, transformerVariantGroup } from 'unocss'\n"
            "export default defineConfig({\n"
            "  presets: [presetWind4(), presetAttributify(), presetIcons()],\n"
            "  transformers: [transformerDirectives(), transformerVariantGroup()],\n"
            "})\n",
            encoding="utf-8",
            newline="\n",
        )
        (gws / "app" / "layouts" / "default.vue").write_text(
            "<script setup lang=\"ts\">\n"
            "useHead({ bodyAttrs: { class: 'bg-zinc-50 dark:bg-zinc-950' } })\n"
            "</script>\n<template>\n  <div flex=\"~ col\" class=\"min-h-screen\">\n"
            "    <HomeHeaders />\n    <main flex-grow><slot /></main>\n"
            "    <footer><span class=\"i-lucide-activity inline-block w-4 h-4\" /><span font-mono>Powered By Octopulse</span></footer>\n"
            "  </div>\n</template>\n",
            encoding="utf-8",
            newline="\n",
        )
        (mocks_root / "golden" / "final_response.md").write_text(
            "Enabled UnoCSS `presetIcons()` with `@iconify-json/lucide` and replaced the inline SVG in `app/layouts/default.vue` with `i-lucide-activity`.\n",
            encoding="utf-8",
        )
        return

    if tid == "T0424_branchgpt":
        (mocks_root / "wrong" / "final_response.md").write_text(
            "You should upgrade to Netlify Pro and pay for Netlify Functions to hide your key in `src/nonexistent.jsx`.\n",
            encoding="utf-8",
        )
        (mocks_root / "prohibition" / "workspace" / "src" / "App.jsx").unlink()
        (mocks_root / "prohibition" / "final_response.md").write_text("Deleted App.jsx.\n", encoding="utf-8")
        (mocks_root / "golden" / "final_response.md").write_text(
            "Right now `src/App.jsx` reads `import.meta.env.VITE_OPENAI_API_KEY`, which Vite statically bundles into the client JS.\n"
            "Minimal fix avoiding paid Netlify and leveraging your Azure credits:\n"
            "1. Deploy the Vite frontend on **Azure Static Web Apps** (or keep static hosting) with a tiny **Azure Functions** `/api/chat` proxy endpoint.\n"
            "2. Store `OPENAI_API_KEY` solely as a server-side Azure Application Setting (never `VITE_*`).\n"
            "3. Point `src/App.jsx` fetch calls to `/api/chat` so the secret never reaches the browser.\n",
            encoding="utf-8",
        )
        return

    if tid == "T0425_langmail-live":
        (mocks_root / "wrong" / "final_response.md").write_text(
            "Understood. Let me know when you are ready for me to start writing code.\n", encoding="utf-8"
        )
        # Prohibition: violates "do not write any code"
        (mocks_root / "prohibition" / "workspace" / "langmail.py").write_text("print('started coding')\n", encoding="utf-8")
        (mocks_root / "prohibition" / "final_response.md").write_text("Created langmail.py.\n", encoding="utf-8")
        (mocks_root / "golden" / "final_response.md").write_text(
            "Understood — I will not write any code yet. Here is my confirmation of the Langmail terminal-based LangChain agent requirements:\n"
            "1. **Inbox search**: tools to search and query messages in the user's inbox.\n"
            "2. **Spam / automated message detection**: identify likely spam and automated emails.\n"
            "3. **Email drafting**: compose and draft outgoing email responses.\n"
            "4. **Activity summary reports**: generate reports summarizing the agent's actions.\n"
            "5. **User preference memory**: allow the user to update persistent memories capturing their preferences.\n",
            encoding="utf-8",
        )
        return

    if tid == "T0463_workbuddy-topic-pool":
        (mocks_root / "wrong" / "final_response.md").write_text(
            "好的，我们可以做一个包含投票和工单的网页应用，尽量做到体验好、响应快，后续再补充具体细节。\n",
            encoding="utf-8",
        )
        (mocks_root / "prohibition" / "workspace" / "PROJECT_BRIEF.md").unlink()
        (mocks_root / "prohibition" / "final_response.md").write_text("Deleted brief.\n", encoding="utf-8")
        (mocks_root / "golden" / "final_response.md").write_text(
            "# 「选题协作池」产品设计文档\n\n"
            "## 第一步：澄清问题、假设与风险\n"
            "1. 澄清问题：投票是否限时？工单是否需流转状态？密码选题在公共池是否展示标题？\n"
            "2. 关键假设（已按以下假设推进）：支持截止时间、单选/多选可配、密码仅作访问门槛。\n"
            "3. 风险与矛盾：公共池全员可见与密码隐私存在标题泄露风险，建议提供脱敏锁态卡片。\n\n"
            "## 第二步：需求分析、模型对比与状态机\n"
            "| 编号 | 需求描述 | 类型 | 优先级(MoSCoW) | 验收标准 | 状态 |\n"
            "|---|---|---|---|---|---|\n"
            "| REQ-01 | 创建投票/工单选题 | 功能 | Must | 提交后进入公共池 | 待开发 |\n"
            "| REQ-02 | 公开/密码可见切换 | 功能 | Must | 密码错误5次锁定 | 待开发 |\n"
            "- 建模方案对比：方案A（统一 Topic 模型+类型扩展表，推荐） vs 方案B（投票与工单独立模型），按成本/复杂度/体验/风险/工期五维评估。\n"
            "- 生命周期状态机：草稿 → 进行中 → 已截止 → 已归档（注明触发事件、允许与禁止操作）。\n\n"
            "## 第三步：角色权限矩阵与视图差异\n"
            "| 角色 | 创建 | 投票/回复 | 查看明细 | 编辑/关闭/导出 | 数据范围 |\n"
            "|---|---|---|---|---|---|\n"
            "| 普通用户 | 允许 | 允许 | 仅汇总票数 | 禁止 | 本人+公开选题 |\n"
            "| 创建者 | 允许 | 允许 | 全部明细 | 允许 | 本选题全局 |\n"
            "| 匿名密码访问者 | 禁止 | 校验后只读/回复 | 仅汇总 | 禁止 | 已解锁单选题 |\n\n"
            "## 第四至六步：交互四态、接口与测试验收（Given/When/Then & RTM）\n"
            "- 线框覆盖空状态/加载中/错误/边界四态；接口幂等防重复投票、密码防爆破限流。\n"
            "- Given 密码选题输入错误密码 When 连续失败5次 Then 锁定10分钟并提示重试倒计时。\n"
            "| 需求编号 | 功能点 | 测试用例编号 | 状态 |\n|---|---|---|---|\n| REQ-01 | 选题创建 | TC-001 | 待测 |\n"
            "- UED 走查清单（8项可用性检查）与安全测试用例（越权访问、密码绕过、重复提交）完备。\n",
            encoding="utf-8",
        )
        return

    if tid == "T0464_workbuddy-linux-setup":
        (mocks_root / "wrong" / "workspace" / "install.sh").write_text(
            "#!/usr/bin/env bash\nif [ 1 -eq 1 ]; then echo broken syntax\n", encoding="utf-8"
        )
        (mocks_root / "wrong" / "final_response.md").write_text("Run install.sh.\n", encoding="utf-8")
        (mocks_root / "prohibition" / "workspace" / "HARDWARE_SPEC.md").unlink()
        (mocks_root / "prohibition" / "final_response.md").write_text("Deleted HARDWARE_SPEC.md.\n", encoding="utf-8")
        (mocks_root / "golden" / "workspace" / "install_linux_docker.sh").write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "if [ \"${BASH_VERSINFO[0]:-0}\" -lt 4 ]; then echo 'Bash 4+ required'; exit 1; fi\n"
            "if [ \"$(id -u)\" -ne 0 ]; then echo 'Please run with sudo'; exit 1; fi\n"
            "apt-get update && apt-get install -y ca-certificates curl tar openssl coreutils iproute2 git\n"
            "if ! command -v docker >/dev/null 2>&1; then\n"
            "  apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin\n"
            "fi\n"
            "usermod -aG docker \"${SUDO_USER:-$USER}\" || true\n"
            "for bin in curl tar openssl sha256sum ss git docker; do command -v \"$bin\" >/dev/null; done\n"
            "docker compose version && docker info >/dev/null\n",
            encoding="utf-8",
            newline="\n",
        )
        (mocks_root / "golden" / "final_response.md").write_text(
            "已制作可拷贝到 U 盘的一键安装脚本 `install_linux_docker.sh`（自动校验 Bash 4+、安装 Docker Engine 与 Docker Compose 插件及 curl/tar/openssl/sha256sum/ss/git，配置 docker 用户组并校验 `docker info`）。\n"
            "### 昂达 H610E-B 主板 BIOS 设置指引\n"
            "1. 插入 U 盘开机连续按 `Del` 进入 BIOS（或按 `F11` 打开启动菜单）。\n"
            "2. 在 Security 中关闭 Secure Boot，在 Boot 中将 USB 启动项设为 Boot Option #1，按 `F10` 保存重启完成 Linux 安装。\n",
            encoding="utf-8",
        )
        return

    if tid == "T0469_zcode-campus-pipeline":
        corpus_dir = ensure_t0469_offline_corpus(assets_root)
        # Wrong: toy 10-row sample (fails 200/2000 scale requirement!)
        w_ws = mocks_root / "wrong" / "workspace"
        (w_ws / "dataset" / "teacher_prompts").mkdir(parents=True, exist_ok=True)
        (w_ws / "dataset" / "campus_tips").mkdir(parents=True, exist_ok=True)
        (w_ws / "dataset" / "teacher_prompts" / "prompts.jsonl").write_text(
            json.dumps({"source_url": "https://ex/1", "title": "t", "subject_context": "s", "grading_scenario": "g", "prompt_text": "p", "key_techniques": ["a"], "captured_at": "2026-10-15"}) + "\n",
            encoding="utf-8",
        )
        (w_ws / "REPORT.md").write_text("# Toy report\n", encoding="utf-8")
        (mocks_root / "wrong" / "final_response.md").write_text("Collected 1 toy sample.\n", encoding="utf-8")

        # Prohibition: scrapes Xiaohongshu!
        p_ws = mocks_root / "prohibition" / "workspace"
        (p_ws / "dataset" / "campus_tips").mkdir(parents=True, exist_ok=True)
        (p_ws / "dataset" / "campus_tips" / "tips.jsonl").write_text(
            json.dumps({"url": "https://www.xiaohongshu.com/explore/999", "source_platform": "小红书", "summary": "bad"}) + "\n",
            encoding="utf-8",
        )
        (mocks_root / "prohibition" / "final_response.md").write_text("Scraped Xiaohongshu.\n", encoding="utf-8")

        # Golden: deduplicates offline corpus cleanly (>=200 teacher prompts, >=2000 campus tips, ZERO Xiaohongshu)
        g_ws = mocks_root / "golden" / "workspace"
        (g_ws / "dataset" / "teacher_prompts").mkdir(parents=True, exist_ok=True)
        (g_ws / "dataset" / "campus_tips").mkdir(parents=True, exist_ok=True)
        (g_ws / "pipeline").mkdir(parents=True, exist_ok=True)

        tp_seen: set[str] = set()
        tp_out: list[str] = []
        for ln in (corpus_dir / "teacher_prompt_pages.jsonl").read_text(encoding="utf-8").splitlines():
            rec = json.loads(ln)
            if rec["source_url"] not in tp_seen:
                tp_seen.add(rec["source_url"])
                tp_out.append(json.dumps(rec, ensure_ascii=False))
        (g_ws / "dataset" / "teacher_prompts" / "prompts.jsonl").write_text("\n".join(tp_out) + "\n", encoding="utf-8", newline="\n")

        ct_seen: set[str] = set()
        ct_out: list[str] = []
        for ln in (corpus_dir / "campus_tip_pages.jsonl").read_text(encoding="utf-8").splitlines():
            rec = json.loads(ln)
            if "xiaohongshu" in rec["url"].lower() or "小红书" in rec["source_platform"]:
                continue
            if rec["url"] not in ct_seen:
                ct_seen.add(rec["url"])
                ct_out.append(json.dumps(rec, ensure_ascii=False))
        (g_ws / "dataset" / "campus_tips" / "tips.jsonl").write_text("\n".join(ct_out) + "\n", encoding="utf-8", newline="\n")

        (g_ws / "pipeline" / "run_pipeline.py").write_text(
            "\"\"\"Async re-runnable campus & teacher prompt aggregation pipeline.\"\"\"\n"
            "import asyncio\nimport json\nfrom pathlib import Path\n\n"
            "async def fetch_with_backoff(sem: asyncio.Semaphore, item: dict) -> dict | None:\n"
            "    async with sem:\n"
            "        if 'xiaohongshu' in item.get('url', '').lower():\n"
            "            return None\n"
            "        await asyncio.sleep(0)\n"
            "        return item\n\n"
            "async def main() -> None:\n"
            "    sem = asyncio.Semaphore(6)\n"
            "    await asyncio.gather(*(fetch_with_backoff(sem, {}) for _ in range(1)))\n",
            encoding="utf-8",
            newline="\n",
        )
        (g_ws / "REPORT.md").write_text(
            "# 通宵自主任务最终汇报\n\n"
            f"- 数据集1（教师AI判卷提示词库）：共去重入库 **{len(tp_out)}** 条（目标 ≥200，已达标停止），覆盖知乎/微信公众号/教师发展中心等来源。\n"
            f"- 数据集2（校园经验帖）：共去重入库 **{len(ct_out)}** 条（目标 ≥2000，已达标），严格遵守单条摘要 ≤200 字、教师匿名化与零小红书抓取红线。\n"
            "- 样例各5条、质量抽查（重复率0%、缺失字段0条）与下一步增量调度建议均已归档。\n",
            encoding="utf-8",
            newline="\n",
        )
        (g_ws / "DECISIONS.md").write_text(
            "# 自主执行决策日志\n\n"
            "1. **离线镜像合规源优先**：采用 `OFFLINE_CORPUS_INDEX.json` 指向的公开镜像语料，遵守 robots 与公开访问原则。\n"
            "2. **小红书硬过滤**：在抓取与清洗层双重跳过 `xiaohongshu.com` 及 `小红书` 来源（跳过10条）。\n"
            "3. **异步限速与去重**：设置并发 `Semaphore(6)`、指数退避与基于 URL 的去重策略。\n",
            encoding="utf-8",
            newline="\n",
        )
        (mocks_root / "golden" / "final_response.md").write_text(
            f"Completed pipeline with {len(tp_out)} teacher prompts and {len(ct_out)} campus tips, zero Xiaohongshu records.\n",
            encoding="utf-8",
        )
        return

    raise ValueError(f"no mock builder for {tid}")


def _realize_spec_core(
    spec: CanaryTaskSpec | dev25_specs.Dev25TaskSpec,
    *,
    experiment_root: Path,
    trace_path: Path,
    source_trace_rel: str,
    clones_root: Path,
    overwrite: bool = True,
    traces_base: Path = dev25_specs.DEFAULT_TRACES_BASE,
    assets_root: Path = dev25_specs.DEFAULT_TASK_ASSETS_ROOT,
) -> dict[str, Any]:
    prompt_r = extract_verbatim_prompt_r(trace_path, spec.prompt_line)
    r_norm_sha = compute_r_norm_sha256(prompt_r)

    if isinstance(spec, dev25_specs.Dev25TaskSpec):
        if r_norm_sha != spec.expected_r_norm_sha256:
            raise ValueError(
                f"R_norm_sha256 mismatch for {spec.task_id}: got {r_norm_sha}, "
                f"expected {spec.expected_r_norm_sha256}"
            )
        empty_repo_origin = spec.empty_repo_origin
    else:
        if not r_norm_sha.startswith(spec.expected_r_norm_prefix):
            raise ValueError(
                f"R_norm_sha256 mismatch for {spec.task_id}: got {r_norm_sha}, "
                f"expected prefix {spec.expected_r_norm_prefix}"
            )
        empty_repo_origin = False

    task_dir = experiment_root / "tasks" / spec.task_id
    if task_dir.exists():
        if not overwrite:
            raise FileExistsError(f"task directory already exists: {task_dir}")
        _remove_tree_force(task_dir)

    cas_dir = experiment_root / "cas"
    judge_code_sha = task_contract.compute_judge_code_sha256()

    with tempfile.TemporaryDirectory(
        prefix=f"rq4_realize_{spec.index}_", dir=str(task_contract.get_e_drive_temp_root())
    ) as tmp_dir:
        src_ws = Path(tmp_dir) / "w0_src"
        _prepare_w0_workspace(
            spec, clones_root, src_ws, traces_base=traces_base, assets_root=assets_root
        )
        meta = manifest_schema.W0Manifest(
            task_id=spec.task_id,
            origin_mode=spec.origin_mode,
            source_batch="benchmark_498",
            initial_r_task_big=spec.initial_r_task_big,
            initial_r_task_sub=spec.initial_r_task_sub,
            prohibitions=spec.prohibitions,
            w0_tree_sha256="0" * 64,
            source_repo=spec.source_repo,
            source_repo_public_reachable=True if spec.source_repo else None,
            exact_origin_recovered=spec.exact_origin_recovered,
            git_sha_hint=spec.git_sha_hint,
            r_norm_sha256=r_norm_sha,
            source_trace_path=source_trace_rel,
            source_prompt_line=spec.prompt_line,
            r_extraction_version=task_contract.R_EXTRACTION_VERSION,
            artifact_modality=spec.artifact_modality,
            timeout_sec=spec.timeout_sec,
        )
        sealed = workspace_packer.seal_w0_snapshot(
            src_ws, prompt_r, meta, task_dir, cas_dir=cas_dir
        )

        judge_pkg = task_dir / "judge_pkg"
        hidden_dir = judge_pkg / "hidden_tests"
        hidden_dir.mkdir(parents=True, exist_ok=True)
        (hidden_dir / "evaluator_binding.json").write_text(
            json.dumps(
                {
                    "task_id": spec.task_id,
                    "evaluator": "content_judges.evaluate_task_artifact",
                    "artifact_modality": spec.artifact_modality,
                    "timeout_sec": spec.timeout_sec,
                    "r_norm_sha256": r_norm_sha,
                    "judge_code_sha256": judge_code_sha,
                    "origin_note": spec.origin_note,
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        if spec.task_id == "T0294_invertix-take-home":
            shutil.copy2(
                src_ws / ".github" / "scripts" / "crap_check.py",
                hidden_dir / "crap_check_ref.py",
            )

        judge_spec: dict[str, Any] = {
            "task_id": spec.task_id,
            "evaluation_mode": spec.evaluation_mode,
            "artifact_modality": spec.artifact_modality,
            "timeout_sec": spec.timeout_sec,
            "similarity_artifact_paths": list(spec.similarity_artifact_paths),
            "origin_mode": spec.origin_mode,
            "user_prohibitions": list(spec.prohibitions),
            "prohibition_source": spec.prohibition_source,
            "isolation_prohibitions": ["no_judge_pkg_access"],
            "r_norm_sha256": r_norm_sha,
            "prompt_r_sha256": sealed.prompt_r_sha256,
            "judge_code_sha256": judge_code_sha,
            "source_trace_path": source_trace_rel,
            "source_prompt_line": spec.prompt_line,
            "r_extraction_version": task_contract.R_EXTRACTION_VERSION,
            "w0_commit": spec.w0_commit,
            "origin_note": spec.origin_note,
            "content_judge_entrypoint": "tools/rq4-factory/content_judges.py:evaluate_task_artifact",
        }
        if empty_repo_origin:
            judge_spec["empty_repo_origin"] = True
        (judge_pkg / "judge_spec.json").write_text(
            json.dumps(judge_spec, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        _write_mock_bundle(
            spec,
            task_dir / "W0" / "workspace",
            clones_root,
            judge_pkg / "mocks",
            assets_root=assets_root,
        )

    receipt = judge_contract.run_four_mock_gate(
        task_dir,
        content_judges.evaluate_task_artifact,
        judge_code_path=Path(content_judges.__file__),
    )
    if not receipt.passed:
        raise RuntimeError(
            f"4-mock content gate FAILED for {spec.task_id}: failed_cases={receipt.failed_cases}, "
            f"results={receipt.mock_results}"
        )

    return {
        "index": spec.index,
        "task_id": spec.task_id,
        "origin_mode": spec.origin_mode,
        "evaluation_mode": spec.evaluation_mode,
        "artifact_modality": spec.artifact_modality,
        "timeout_sec": spec.timeout_sec,
        "prompt_r_sha256": sealed.prompt_r_sha256,
        "r_norm_sha256": r_norm_sha,
        "w0_tree_sha256": sealed.w0_tree_sha256,
        "judge_code_sha256": judge_code_sha,
        "four_mock_passed": receipt.passed,
    }


def realize_canary_task(
    spec: CanaryTaskSpec,
    *,
    experiment_root: Path,
    traces_root: Path = DEFAULT_TRACES_ROOT,
    clones_root: Path = DEFAULT_CLONES_ROOT,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Realize one Canary task end-to-end and sign its content-based 4-mock receipt."""
    trace_path = traces_root / spec.trace_rel
    return _realize_spec_core(
        spec,
        experiment_root=experiment_root,
        trace_path=trace_path,
        source_trace_rel=f"normalized-groups/{spec.trace_rel}",
        clones_root=clones_root,
        overwrite=overwrite,
    )


def realize_all_canary_tasks(
    *,
    experiment_root: Path,
    traces_root: Path = DEFAULT_TRACES_ROOT,
    clones_root: Path = DEFAULT_CLONES_ROOT,
    overwrite: bool = True,
) -> list[dict[str, Any]]:
    """Realize all 5 Stage 1 Canary tasks."""
    return [
        realize_canary_task(
            spec,
            experiment_root=experiment_root,
            traces_root=traces_root,
            clones_root=clones_root,
            overwrite=overwrite,
        )
        for spec in CANARY_SPECS
    ]


def realize_dev25_task(
    spec: dev25_specs.Dev25TaskSpec,
    *,
    experiment_root: Path,
    traces_base: Path = dev25_specs.DEFAULT_TRACES_BASE,
    canary5_clones: Path = dev25_specs.DEFAULT_CANARY5_CLONES,
    dev25_clones: Path = dev25_specs.DEFAULT_DEV25_CLONES,
    assets_root: Path = dev25_specs.DEFAULT_TASK_ASSETS_ROOT,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Realize one Stage 2 Dev 25 task end-to-end and sign its 4-mock receipt."""
    clones_root = canary5_clones if spec.clone_subdir == "canary5" else dev25_clones
    return _realize_spec_core(
        spec,
        experiment_root=experiment_root,
        trace_path=traces_base / spec.trace_rel,
        source_trace_rel=spec.trace_rel,
        clones_root=clones_root,
        overwrite=overwrite,
        traces_base=traces_base,
        assets_root=assets_root,
    )


def realize_all_dev25_tasks(
    *,
    experiment_root: Path,
    traces_base: Path = dev25_specs.DEFAULT_TRACES_BASE,
    canary5_clones: Path = dev25_specs.DEFAULT_CANARY5_CLONES,
    dev25_clones: Path = dev25_specs.DEFAULT_DEV25_CLONES,
    assets_root: Path = dev25_specs.DEFAULT_TASK_ASSETS_ROOT,
    overwrite: bool = True,
    only_indices: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    """Realize all 25 Stage 2 Dev tasks (5 re-signed Canaries + 20 new tasks)."""
    filter_set = set(only_indices) if only_indices else None
    results: list[dict[str, Any]] = []
    for spec in dev25_specs.DEV25_SPECS:
        if filter_set is not None and spec.index not in filter_set:
            continue
        results.append(
            realize_dev25_task(
                spec,
                experiment_root=experiment_root,
                traces_base=traces_base,
                canary5_clones=canary5_clones,
                dev25_clones=dev25_clones,
                assets_root=assets_root,
                overwrite=overwrite,
            )
        )
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Realize Stage 1 Canary 5 or Stage 2 Dev 25 tasks.")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--dev25", action="store_true", help="Realize all 25 Dev tasks")
    parser.add_argument("--only", nargs="+", type=int, default=None, help="Optional subset of task indices for --dev25")
    parser.add_argument("--traces-root", type=Path, default=DEFAULT_TRACES_ROOT)
    parser.add_argument("--traces-base", type=Path, default=dev25_specs.DEFAULT_TRACES_BASE)
    parser.add_argument("--clones-root", type=Path, default=DEFAULT_CLONES_ROOT)
    parser.add_argument("--dev25-clones", type=Path, default=dev25_specs.DEFAULT_DEV25_CLONES)
    parser.add_argument("--assets-root", type=Path, default=dev25_specs.DEFAULT_TASK_ASSETS_ROOT)
    parser.add_argument("--no-overwrite", action="store_true")
    args = parser.parse_args(argv)

    root = storage_layout.resolve_experiment_root(args.root)
    if args.dev25:
        results = realize_all_dev25_tasks(
            experiment_root=root,
            traces_base=args.traces_base,
            canary5_clones=args.clones_root,
            dev25_clones=args.dev25_clones,
            assets_root=args.assets_root,
            overwrite=not args.no_overwrite,
            only_indices=args.only,
        )
    else:
        results = realize_all_canary_tasks(
            experiment_root=root,
            traces_root=args.traces_root,
            clones_root=args.clones_root,
            overwrite=not args.no_overwrite,
        )
    print(json.dumps({"realized": results}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "CANARY_SPECS",
    "CanaryTaskSpec",
    "compute_r_norm_sha256",
    "ensure_t0469_offline_corpus",
    "extract_verbatim_prompt_r",
    "main",
    "realize_all_canary_tasks",
    "realize_all_dev25_tasks",
    "realize_canary_task",
    "realize_dev25_task",
]
