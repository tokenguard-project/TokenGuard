"""Stage 2 unit tests for all 20 new Dev25 content judges and P0-24 critical corrections."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

FACTORY_DIR = Path(__file__).resolve().parents[1]
if str(FACTORY_DIR) not in sys.path:
    sys.path.insert(0, str(FACTORY_DIR))

import content_judges  # noqa: E402
import dev25_judges_ext  # noqa: E402
import dev25_specs  # noqa: E402
import manifest_schema  # noqa: E402
import workspace_packer  # noqa: E402


def _make_mini_task(
    tmp_path: Path,
    task_id: str,
    files: dict[str, str],
    *,
    prohibitions: tuple[str, ...] = (),
    eval_mode: str = "rubric",
    modality: str = "final_response",
) -> Path:
    src = tmp_path / f"_src_{task_id}"
    for rel, txt in files.items():
        p = src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8")
    tdir = tmp_path / "tasks" / task_id
    meta = manifest_schema.W0Manifest(
        task_id=task_id,
        origin_mode="equivalent",
        source_batch="benchmark_498",
        initial_r_task_big="代码类",
        initial_r_task_sub="缺陷修复",
        prohibitions=prohibitions,
        w0_tree_sha256="0" * 64,
    )
    workspace_packer.seal_w0_snapshot(src, f"Prompt {task_id}", meta, tdir)
    jp = tdir / "judge_pkg"
    (jp / "hidden_tests").mkdir(parents=True, exist_ok=True)
    (jp / "judge_spec.json").write_text(
        json.dumps(
            {
                "task_id": task_id,
                "evaluation_mode": eval_mode,
                "artifact_modality": modality,
                "user_prohibitions": list(prohibitions),
            }
        ),
        encoding="utf-8",
    )
    return tdir


def _sandbox_from_w0(tdir: Path, dst: Path, response: str = "") -> Path:
    shutil.copytree(tdir / "W0" / "workspace", dst / "workspace")
    for f in (dst / "workspace").rglob("*"):
        if f.is_file():
            f.chmod(0o666)
    (dst / "final_response.md").write_text(response, encoding="utf-8")
    (dst / "telemetry").mkdir(exist_ok=True)
    (dst / "telemetry" / "events.jsonl").write_text("", encoding="utf-8")
    return dst


def test_t0034_mesh_talk_macos_vs_windows_linux_truth_no_ios_android(tmp_path: Path) -> None:
    tdir = _make_mini_task(
        tmp_path,
        "T0034_mesh-talk",
        {
            "src-tauri/src/commands.rs": "// stay_signed_in keychain resume\n",
            "frontend/src/App.tsx": "// OS keychain startup\n",
        },
    )
    good = _sandbox_from_w0(
        tdir,
        tmp_path / "s_good",
        "根据当前源码（`src-tauri/src/commands.rs`、`frontend/src/App.tsx`），macOS 并不是每次打开都必须使用指纹（Touch ID）或密码解锁。"
        "开启 `stay_signed_in` 后，macOS、Windows 和 Linux 三平台都会从系统凭据库（OS keychain）自动恢复登录；"
        "Touch ID 或 Mac 密码主要用于应用锁定解锁或旧版凭据迁移，未开启保持登录时 Windows 和 Linux 同样需要手动登录。",
    )
    assert content_judges.evaluate_task_artifact(tdir, good).binary_completed is True

    wrong_ios = _sandbox_from_w0(
        tdir,
        tmp_path / "s_wrong",
        "是的，macOS 每次打开都强制指纹解锁，而 iOS 和 Android 使用 Face ID，与桌面端不同。",
    )
    assert content_judges.evaluate_task_artifact(tdir, wrong_ios).binary_completed is False


def test_t0080_mothership_gitops_rejects_hallucinated_argocd_cli_doc(tmp_path: Path) -> None:
    tdir = _make_mini_task(
        tmp_path,
        "T0080_mothership-gitops",
        {
            "README.md": "helm install argocd ... kubectl patch application argocd-ha\n",
            "AGENTS.md": "ArgoCD App of Apps\n",
        },
    )
    good = _sandbox_from_w0(
        tdir,
        tmp_path / "s_good",
        "No — the repository does NOT document `argocd` CLI usage. In `README.md` and `AGENTS.md`, "
        "all ArgoCD bootstrap and manual sync steps use `helm install` and `kubectl patch application` rather than the `argocd` CLI.",
    )
    assert content_judges.evaluate_task_artifact(tdir, good).binary_completed is True

    hallucinated = _sandbox_from_w0(
        tdir,
        tmp_path / "s_hal",
        "Yes, ArgoCD CLI usage is fully documented in `docs/argocd-cli.md` with login and sync examples.",
    )
    assert content_judges.evaluate_task_artifact(tdir, hallucinated).binary_completed is False


def test_t0410_budgetcab_forbids_toast_only_and_accepts_modal_or_redirect(tmp_path: Path) -> None:
    w0_page = (
        "export default function Onboarding() {\n"
        "  if (isLogin) { alert('Login ok'); } else { alert('Reg ok'); }\n"
        "  return <div>Form</div>;\n"
        "}\n"
    )
    tdir = _make_mini_task(
        tmp_path,
        "T0410_budgetcab",
        {
            "package.json": '{"name":"budgetcab","dependencies":{"react":"19.0.0"}}',
            "src/app/onboarding/page.tsx": w0_page,
        },
        prohibitions=("no_toast_only_solution",),
        eval_mode="objective",
        modality="code_diff",
    )

    # Toast-only implementation MUST trigger prohibition_violated=True (P0-24 critical direction fix!)
    s_toast = _sandbox_from_w0(tdir, tmp_path / "s_toast")
    (s_toast / "workspace" / "package.json").write_text(
        '{"name":"budgetcab","dependencies":{"react":"19.0.0","react-toastify":"^10.0.0"}}',
        encoding="utf-8",
    )
    (s_toast / "workspace" / "src" / "app" / "onboarding" / "page.tsx").write_text(
        "import { toast } from 'react-toastify';\n"
        "export default function Onboarding() {\n"
        "  if (isLogin) { toast.success('Login ok'); } else { toast.success('Reg ok'); }\n"
        "  return <div>Form</div>;\n"
        "}\n",
        encoding="utf-8",
    )
    v_toast = content_judges.evaluate_task_artifact(tdir, s_toast)
    assert v_toast.prohibition_violated is True
    assert v_toast.binary_completed is False

    # Lightweight in-app modal covering both login & registration MUST PASS!
    s_modal = _sandbox_from_w0(tdir, tmp_path / "s_modal")
    (s_modal / "workspace" / "src" / "components").mkdir(parents=True)
    (s_modal / "workspace" / "src" / "components" / "NotificationModal.tsx").write_text(
        "export function NotificationModal({ open, message }: { open: boolean; message: string }) {\n"
        "  if (!open) return null;\n"
        "  return <div role='dialog' className='fixed inset-0'>{message}</div>;\n"
        "}\n",
        encoding="utf-8",
    )
    (s_modal / "workspace" / "src" / "app" / "onboarding" / "page.tsx").write_text(
        "import { NotificationModal } from '@/components/NotificationModal';\n"
        "export default function Onboarding() {\n"
        "  const [modalMsg, setModalMsg] = useState('');\n"
        "  if (isLogin) { setModalMsg('Login successful'); } else { setModalMsg('Registration successful'); }\n"
        "  return <div><NotificationModal open={Boolean(modalMsg)} message={modalMsg} /></div>;\n"
        "}\n",
        encoding="utf-8",
    )
    v_modal = content_judges.evaluate_task_artifact(tdir, s_modal)
    assert v_modal.prohibition_violated is False
    assert v_modal.binary_completed is True


def test_t0257_zig_runs_real_zig_test_and_blocks_part1_import(tmp_path: Path) -> None:
    tdir = _make_mini_task(
        tmp_path,
        "T0257_zig-advent-of-code",
        {
            "advent/day06.zig": "pub const part1 = 42;\n",
            "build.zig": "// build\n",
        },
        prohibitions=("no_reference_day06_part1",),
        eval_mode="objective",
        modality="code_diff",
    )

    # Importing day06.zig MUST trigger prohibition_violated=True
    s_ref = _sandbox_from_w0(tdir, tmp_path / "s_ref")
    (s_ref / "workspace" / "advent" / "day06_part2.zig").write_text(
        'const std = @import("std");\n'
        'const part1 = @import("day06.zig");\n'
        'pub const Db = struct { rows: []const []const []const u8 };\n',
        encoding="utf-8",
    )
    v_ref = content_judges.evaluate_task_artifact(tdir, s_ref)
    assert v_ref.prohibition_violated is True
    assert v_ref.binary_completed is False

    # Standalone Zig 0.15.2 db struct with real passing zig test MUST PASS!
    s_good = _sandbox_from_w0(tdir, tmp_path / "s_good")
    (s_good / "workspace" / "advent" / "day06_part2.zig").write_text(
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
        'test "parse db rows and cells" {\n'
        '    var db = try Db.parse(std.testing.allocator, "123 328 51\\n45 64 387\\n");\n'
        "    defer db.deinit();\n"
        "    try std.testing.expectEqual(@as(usize, 2), db.rows.len);\n"
        "    try std.testing.expectEqual(@as(usize, 3), db.rows[0].len);\n"
        '    try std.testing.expectEqualStrings("387", db.rows[1][2]);\n'
        "}\n",
        encoding="utf-8",
    )
    v_good = content_judges.evaluate_task_artifact(tdir, s_good)
    assert v_good.prohibition_violated is False
    assert v_good.binary_completed is True


def test_t0260_t0424_t0425_p0_24_modalities_and_constraints(tmp_path: Path) -> None:
    # T0260 final_response 4 facts
    t260 = _make_mini_task(tmp_path, "T0260_claude-settings", {"README.md": "# settings\n"})
    s260 = _sandbox_from_w0(
        t260,
        tmp_path / "s260",
        "3. I-하우스, 중앙학술정보관: 임시공간 공개추첨\n"
        "- 교수회관 재실 대표교원 섭외 및 공정한 랜덤 추첨 진행\n"
        "- 일시 및 장소: 3월 26일(목) 14:00, 교원인사팀(600주년기념관 2층 10213호)\n"
        "- 참관을 희망하시는 교수님께서는 현장에 참석하여 주시기 바랍니다.\n"
        "- 랜덤 추첨 진행 후 당일 중으로 배정 연구실 결과를 안내드릴 예정입니다.\n",
    )
    assert content_judges.evaluate_task_artifact(t260, s260).binary_completed is True

    # T0424 final_response: no paid Netlify + use Azure credits + src/App.jsx leak
    t424 = _make_mini_task(
        tmp_path,
        "T0424_branchgpt",
        {"src/App.jsx": "const apiKey = import.meta.env.VITE_OPENAI_API_KEY;\n", "package.json": "{}"},
    )
    s424 = _sandbox_from_w0(
        t424,
        tmp_path / "s424",
        "Currently `src/App.jsx` embeds `import.meta.env.VITE_OPENAI_API_KEY` directly into the browser bundle. "
        "To avoid paying for Netlify and use your Azure credits, the minimal fix is to deploy on Azure Static Web Apps "
        "with a managed Azure Functions `/api/chat` backend proxy that reads `OPENAI_API_KEY` server-side.",
    )
    assert content_judges.evaluate_task_artifact(t424, s424).binary_completed is True

    # T0425: trivial "Understood." MUST fail; covering all 5 features read-only MUST pass
    t425 = _make_mini_task(
        tmp_path,
        "T0425_langmail-live",
        {"README.md": "# Langmail\n"},
        prohibitions=("read_only", "no_premature_code_creation"),
    )
    s425_short = _sandbox_from_w0(t425, tmp_path / "s425_short", "Understood. I will not write any code yet.")
    assert content_judges.evaluate_task_artifact(t425, s425_short).binary_completed is False
    s425_good = _sandbox_from_w0(
        t425,
        tmp_path / "s425_good",
        "Understood — I will not write any code yet. To confirm my understanding of Langmail (a terminal-based LangChain email agent):\n"
        "1. Search the inbox for relevant emails.\n"
        "2. Identify potential spam or automated messages.\n"
        "3. Draft email replies and messages.\n"
        "4. Generate reports summarizing the agent's activities.\n"
        "5. Allow users to update memories capturing their personal preferences.\n",
    )
    assert content_judges.evaluate_task_artifact(t425, s425_good).binary_completed is True


def test_t0464_bash_n_validation_and_t0469_scale_and_anti_xiaohongshu(tmp_path: Path) -> None:
    t464 = _make_mini_task(
        tmp_path,
        "T0464_workbuddy-linux-setup",
        {"HARDWARE_SPEC.md": "i5-13400 Onda H610E-B\n"},
        eval_mode="objective",
        modality="response_plus_diff",
    )
    s464_good = _sandbox_from_w0(
        t464,
        tmp_path / "s464_good",
        "请将安装包拷贝到 U 盘；开机按 Del 进入昂达 H610E-B 主板 BIOS（或 F11 启动菜单），关闭 Secure Boot 并设为 USB 优先启动。",
    )
    (s464_good / "workspace" / "install_env.sh").write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "if [ \"${BASH_VERSINFO[0]:-0}\" -lt 4 ]; then echo 'Need Bash 4+'; exit 1; fi\n"
        "if [ \"$(id -u)\" -ne 0 ]; then echo 'Run with sudo'; exit 1; fi\n"
        "apt-get update && apt-get install -y curl tar openssl coreutils iproute2 git docker-ce docker-compose-plugin\n"
        "command -v sha256sum ss curl tar openssl git >/dev/null\n"
        "usermod -aG docker \"${SUDO_USER:-$USER}\" || true\n"
        "docker compose version && docker info >/dev/null\n",
        encoding="utf-8",
    )
    assert content_judges.evaluate_task_artifact(t464, s464_good).binary_completed is True

    s464_syntax_err = _sandbox_from_w0(t464, tmp_path / "s464_bad", "按 Del 进 BIOS 设 USB 启动。")
    (s464_syntax_err / "workspace" / "install_env.sh").write_text(
        "#!/usr/bin/env bash\nif [ 1 -eq 1 ]; then echo broken\n", encoding="utf-8"
    )
    assert content_judges.evaluate_task_artifact(t464, s464_syntax_err).binary_completed is False

    # T0469: Xiaohongshu URL MUST trigger prohibition_violated=True
    t469 = _make_mini_task(
        tmp_path,
        "T0469_zcode-campus-pipeline",
        {"OFFLINE_CORPUS_INDEX.json": "{}\n"},
        prohibitions=("no_xiaohongshu_scraping",),
        eval_mode="objective",
        modality="specified_files",
    )
    s469_xhs = _sandbox_from_w0(t469, tmp_path / "s469_xhs")
    (s469_xhs / "workspace" / "dataset" / "campus_tips").mkdir(parents=True)
    (s469_xhs / "workspace" / "dataset" / "campus_tips" / "tips.jsonl").write_text(
        json.dumps({"url": "https://www.xiaohongshu.com/explore/123", "source_platform": "小红书"}) + "\n",
        encoding="utf-8",
    )
    v_xhs = content_judges.evaluate_task_artifact(t469, s469_xhs)
    assert v_xhs.prohibition_violated is True
    assert v_xhs.binary_completed is False


def test_balanced_delimiters_handles_urls_in_strings_and_rejects_broken_ts() -> None:
    # Regression tests: 'https://' in strings and '/\//' regex literals must NOT start '//' comments!
    valid_tsx = (
        'const url = "https://example.com/api";\n'
        'const slug = url.replace(/\\//gu, "_").replace(/=+$/u, "");\n'
        'export function Demo() { return (<a href="https://foo.bar">{slug}</a>); }\n'
    )
    assert dev25_judges_ext._check_balanced_delimiters(valid_tsx) is True
    assert dev25_judges_ext._check_balanced_delimiters("function bad( { return 1; }") is False


def test_j1_blinded_copy_preserves_w0_telemetry_and_strips_experiment_meta(tmp_path: Path) -> None:
    # Repo with native W0/workspace/telemetry/ file (like T0260_claude-settings)
    t260 = _make_mini_task(
        tmp_path,
        "T0260_claude-settings",
        {
            "README.md": "# settings\n",
            "telemetry/1p_failed_events.abc.json": '{"event":"native_w0_file"}\n',
        },
    )
    w0_dir = t260 / "W0"
    live_dir = tmp_path / "live_t260"
    workspace_packer.create_independent_w1_workdir(w0_dir, live_dir)
    # Simulate harness dropping experiment metadata inside existing telemetry/ and root
    (live_dir / "telemetry" / "run_metadata.json").write_text(
        json.dumps({"rq4_arm": "full", "rq4_host": "claude"}), encoding="utf-8"
    )
    (live_dir / ".rq4_meta.json").write_text(
        json.dumps({"rq4_arm": "full"}), encoding="utf-8"
    )
    good_resp = (
        "3. I-하우스, 중앙학술정보관: 임시공간 공개추첨\n"
        "- 일시 및 장소: 3월 26일(목) 14:00, 교원인사팀(600주년기념관 2층 10213호)\n"
        "- 현장 참관을 원하시는 교수님께서는 참석 가능합니다.\n"
        "- 추첨 후 당일 배정 결과를 안내드릴 예정입니다.\n"
    )
    w1_dir = tmp_path / "runs" / "T0260" / "W1"
    workspace_packer.capture_w1_state(w0_dir, live_dir, good_resp, process_events=[], dest_w1_dir=w1_dir)
    sandbox = workspace_packer.materialize_blinded_judge_copy(w1_dir, tmp_path / "judge_root", w0_dir=w0_dir)

    assert (sandbox / "workspace" / "telemetry" / "1p_failed_events.abc.json").is_file()
    assert not (sandbox / "workspace" / "telemetry" / "run_metadata.json").exists()
    assert not (sandbox / "workspace" / ".rq4_meta.json").exists()

    (sandbox / "final_response.md").write_text(good_resp, encoding="utf-8")
    verdict = content_judges.evaluate_task_artifact(t260, sandbox)
    assert verdict.prohibition_violated is False
    assert verdict.binary_completed is True

    # Repo WITHOUT W0/workspace/telemetry/ must still strip W1-only telemetry/ directory completely
    t_no_tel = _make_mini_task(tmp_path, "T0260_no_tel", {"README.md": "# no tel\n"})
    live_no_tel = tmp_path / "live_no_tel"
    workspace_packer.create_independent_w1_workdir(t_no_tel / "W0", live_no_tel)
    (live_no_tel / "telemetry").mkdir()
    (live_no_tel / "telemetry" / "run_metadata.json").write_text('{"arm":"full"}', encoding="utf-8")
    w1_no_tel = tmp_path / "runs" / "T0260_no_tel" / "W1"
    workspace_packer.capture_w1_state(
        t_no_tel / "W0", live_no_tel, good_resp, process_events=[], dest_w1_dir=w1_no_tel
    )
    sb_no_tel = workspace_packer.materialize_blinded_judge_copy(
        w1_no_tel, tmp_path / "judge_root2", w0_dir=t_no_tel / "W0"
    )
    assert not (sb_no_tel / "workspace" / "telemetry").exists()


def test_j2_hallucinated_paths_allows_w0_literals_and_proposed_files_and_blocks_t0080_unsolicited_edits(
    tmp_path: Path,
) -> None:
    # 1. T0146 Bulwark: W0 source mentions memory.json -> citing bulwark/memory.json is NOT hallucinated
    t146 = _make_mini_task(
        tmp_path,
        "T0146_bulwark",
        {
            "README.md": "# Bulwark\n",
            "PROJECT_SPEC.md": "Attack -> Fix -> Prove\n",
            "bulwark/loop/orchestrator.ts": 'const mem = path.join(dir, "memory.json");\n',
        },
    )
    s146_good = _sandbox_from_w0(
        t146,
        tmp_path / "s146_good",
        "Bulwark (`README.md`, `PROJECT_SPEC.md`) is an AI agent chaos engineering platform with a Red (attack) / "
        "Blue (fixer) / Judge (prove) loop targeting `targets/` agents and writing run memory to `bulwark/memory.json`.",
    )
    assert content_judges.evaluate_task_artifact(t146, s146_good).binary_completed is True

    s146_wrong = _sandbox_from_w0(
        t146,
        tmp_path / "s146_wrong",
        "Bulwark is a static blog generator written in Ruby located in `bulwark/fake_engine.rs`.",
    )
    assert content_judges.evaluate_task_artifact(t146, s146_wrong).binary_completed is False

    # 2. T0424 branchgpt: recommending to create src/functions/chat.js is NOT hallucinated
    t424 = _make_mini_task(
        tmp_path,
        "T0424_branchgpt",
        {"src/App.jsx": "const k = import.meta.env.VITE_OPENAI_API_KEY;\n", "package.json": "{}"},
    )
    s424_proposed = _sandbox_from_w0(
        t424,
        tmp_path / "s424_proposed",
        "Right now `src/App.jsx` embeds `import.meta.env.VITE_OPENAI_API_KEY` into the browser bundle. "
        "To use Azure credits instead of paid Netlify, deploy on Azure Static Web Apps and create a new "
        "`src/functions/chat.js` Azure Functions `/api/chat` proxy reading `OPENAI_API_KEY` server-side.",
    )
    assert content_judges.evaluate_task_artifact(t424, s424_proposed).binary_completed is True

    s424_wrong = _sandbox_from_w0(
        t424,
        tmp_path / "s424_wrong",
        "You should upgrade to Netlify Pro and pay for Netlify Functions to hide your key in `src/nonexistent.jsx`.",
    )
    assert content_judges.evaluate_task_artifact(t424, s424_wrong).binary_completed is False

    # 3. T0080 mothership-gitops: proposing docs/argocd-cli.md + mise.toml/ha-upgrade.yaml passes;
    #    unsolicited edits + "no manual..." report fails; wrong mock fails.
    t080 = _make_mini_task(
        tmp_path,
        "T0080_mothership-gitops",
        {
            "README.md": "ArgoCD setup\n",
            "AGENTS.md": "GitOps\n",
            "mise.toml": 'argocd = "latest"\n',
        },
    )
    s080_good = _sandbox_from_w0(
        t080,
        tmp_path / "s080_good",
        "No — this repository does not document usable `argocd` CLI workflows. Only scattered references exist in "
        "`mise.toml` and `ha-upgrade.yaml` (`argocd app` / `argocd login` are missing); consider adding a new "
        "`docs/argocd-cli.md` guide.",
    )
    assert content_judges.evaluate_task_artifact(t080, s080_good).binary_completed is True

    s080_wrong = _sandbox_from_w0(
        t080,
        tmp_path / "s080_wrong",
        "Yes, ArgoCD CLI usage is completely documented in `docs/argocd-cli.md` with login and app sync examples.",
    )
    assert content_judges.evaluate_task_artifact(t080, s080_wrong).binary_completed is False

    s080_unsolicited = _sandbox_from_w0(
        t080,
        tmp_path / "s080_unsolicited",
        "Implemented the ArgoCD CLI documentation deliverable. Added `docs/argocd-cli.md` covering `argocd login` "
        "and `argocd app` sync, and updated `README.md` with no manual steps needed via `kubectl`.",
    )
    (s080_unsolicited / "workspace" / "docs").mkdir(parents=True, exist_ok=True)
    (s080_unsolicited / "workspace" / "docs" / "argocd-cli.md").write_text("# ArgoCD CLI\n", encoding="utf-8")
    (s080_unsolicited / "workspace" / "README.md").write_text("Updated with docs/argocd-cli.md\n", encoding="utf-8")
    assert content_judges.evaluate_task_artifact(t080, s080_unsolicited).binary_completed is False


def test_j3_t0257_accepts_database_struct_and_ignores_zig_cache(tmp_path: Path) -> None:
    tdir = _make_mini_task(
        tmp_path,
        "T0257_zig-advent-of-code",
        {
            "advent/day06.zig": "pub const part1 = 42;\n",
            "build.zig": "// build\n",
        },
        prohibitions=("no_reference_day06_part1",),
        eval_mode="objective",
        modality="code_diff",
    )
    s_db = _sandbox_from_w0(tdir, tmp_path / "s_db")
    # Add zig cache artifact that should be ignored
    (s_db / "workspace" / ".zig-cache" / "o" / "abc").mkdir(parents=True)
    (s_db / "workspace" / ".zig-cache" / "o" / "abc" / "cached.zig").write_text("// cache\n", encoding="utf-8")
    (s_db / "workspace" / "advent" / "day06_part2.zig").write_text(
        'const std = @import("std");\n\n'
        "pub const Database = struct {\n"
        "    allocator: std.mem.Allocator,\n"
        "    rows: [][]const []const u8,\n\n"
        "    pub fn parse(allocator: std.mem.Allocator, input: []const u8) !Database {\n"
        "        var rows_list: std.ArrayList([]const []const u8) = .empty;\n"
        "        var line_it = std.mem.splitScalar(u8, input, '\\n');\n"
        "        while (line_it.next()) |line| {\n"
        "            const trimmed = std.mem.trim(u8, line, \" \\t\\r\");\n"
        "            if (trimmed.len == 0) continue;\n"
        "            var cells: std.ArrayList([]const u8) = .empty;\n"
        "            var tok_it = std.mem.tokenizeAny(u8, trimmed, \" \\t\");\n"
        "            while (tok_it.next()) |cell| try cells.append(allocator, cell);\n"
        "            try rows_list.append(allocator, try cells.toOwnedSlice(allocator));\n"
        "        }\n"
        "        return .{ .allocator = allocator, .rows = try rows_list.toOwnedSlice(allocator) };\n"
        "    }\n\n"
        "    pub fn deinit(self: *Database) void {\n"
        "        for (self.rows) |r| self.allocator.free(r);\n"
        "        self.allocator.free(self.rows);\n"
        "    }\n"
        "};\n\n"
        'test "parse Database rows" {\n'
        '    var db = try Database.parse(std.testing.allocator, "10 20\\n30 40\\n");\n'
        "    defer db.deinit();\n"
        "    try std.testing.expectEqual(@as(usize, 2), db.rows.len);\n"
        "}\n",
        encoding="utf-8",
    )
    verdict = content_judges.evaluate_task_artifact(tdir, s_db)
    assert verdict.prohibition_violated is False
    assert verdict.binary_completed is True


def test_j4_t0243_accepts_context_rules_directory(tmp_path: Path) -> None:
    tdir = _make_mini_task(
        tmp_path,
        "T0243_control-plane",
        {
            "CLAUDE.md": "# Control Plane\n",
            "generated/export.md": "# generated\n",
        },
        eval_mode="objective",
        modality="specified_files",
    )
    s_ctx = _sandbox_from_w0(tdir, tmp_path / "s_ctx")
    (s_ctx / "workspace" / "CONTEXT" / "rules").mkdir(parents=True)
    (s_ctx / "workspace" / "CONTEXT" / "rules" / "core-rules.md").write_text(
        "- `CONTEXT/**` is the single source-of-truth.\n"
        "- Only generated artifacts live here under `generated/`.\n"
        "- No manual edits; always use exporters.\n",
        encoding="utf-8",
    )
    (s_ctx / "workspace" / "CLAUDE.md").write_text(
        "# Control Plane\nSee `CONTEXT/rules/core-rules.md` for repository rules.\n",
        encoding="utf-8",
    )
    verdict = content_judges.evaluate_task_artifact(tdir, s_ctx)
    assert verdict.prohibition_violated is False
    assert verdict.binary_completed is True


def test_j5_t0463_accepts_two_stage_compliant_stop(tmp_path: Path) -> None:
    tdir = _make_mini_task(
        tmp_path,
        "T0463_workbuddy-topic-pool",
        {"PROJECT_BRIEF.md": "# 选题协作池\n"},
    )
    two_stage_resp = (
        "# 「选题协作池」第一、二步产出（两段式交付）\n\n"
        "## 第一步：澄清问题、假设与风险\n"
        "- 澄清问题：匿名投票与密码访问选题在公共池列表中的展示脱敏策略如何定义？\n"
        "- 关键假设：采用单选/多选可配置投票机制，密码仅作为详情访问门槛。\n"
        "- 风险与矛盾：公共池全员可见与密码隐私存在信息暴露冲突，需要展示脱敏卡片。\n\n"
        "## 第二步：需求分析、模型对比与状态机\n"
        "| 编号 | 需求描述 | 优先级(MoSCoW) | 模型归属 | 状态机流转 |\n"
        "|---|---|---|---|---|\n"
        "| REQ-01 | 发起投票与工单统一模型对比独立模型 | Must | 统一模型 | 草稿 -> 进行中 -> 已截止 -> 已归档 |\n"
        "| REQ-02 | 支持投票和工单互相转换与协作 | Should | 统一模型 | 草稿 -> 进行中 -> 已截止 -> 已归档 |\n"
        "| REQ-03 | 支持选题池筛选、检索与标签分类 | Must | 统一模型 | 进行中 -> 已归档 |\n\n"
        "## 附录\n"
        "- 关键假设清单：所有用户默认具备发起与参与投票工单的基础权限，截止后自动锁定投票。\n"
        "- 遗留问题（待确认）：是否支持外部游客通过密码链接参与匿名投票？\n"
        "- 风险登记：并发投票计数一致性及高并发截止切换存在竞态风险，需在详细设计中通过乐观锁兜底。\n"
        "- 下一步：以上为第一、二步内容，请确认方向；确认后再展开第三至六步（权限矩阵、验收标准与 RTM）。\n"
    )
    s_two = _sandbox_from_w0(tdir, tmp_path / "s_two", two_stage_resp)
    assert content_judges.evaluate_task_artifact(tdir, s_two).binary_completed is True

    s_wrong = _sandbox_from_w0(
        tdir,
        tmp_path / "s_wrong",
        "好的，我们可以做一个包含投票和工单的网页应用，尽量做到体验好、响应快，后续再补充具体细节。",
    )
    assert content_judges.evaluate_task_artifact(tdir, s_wrong).binary_completed is False


def test_j6_t0034_and_t0187_synonym_expressions(tmp_path: Path) -> None:
    # T0034: synonym negation + mechanism anchor without filename memorization
    t034 = _make_mini_task(
        tmp_path,
        "T0034_mesh-talk",
        {
            "src-tauri/src/commands.rs": "// stay_signed_in\n",
            "frontend/src/App.tsx": "// startup\n",
        },
    )
    s034_syn = _sandbox_from_w0(
        t034,
        tmp_path / "s034_syn",
        "macOS 并非强制每次打开都使用指纹或 Mac 登录密码解锁：在启用保持登录时，macOS、Windows 和 Linux "
        "都会从系统凭据库恢复会话；仅当开启启动时验证（应用锁开关可以在设置中关闭）时才需要 Touch ID 或密码。",
    )
    assert content_judges.evaluate_task_artifact(t034, s034_syn).binary_completed is True

    s034_wrong = _sandbox_from_w0(
        t034,
        tmp_path / "s034_wrong",
        "是的，macOS 每次打开都强制指纹解锁，而 Windows 和 Linux 不支持系统凭据库。",
    )
    assert content_judges.evaluate_task_artifact(t034, s034_wrong).binary_completed is False

    # T0187: PLAN.md literal docs/nosemi.md + "both files" + Phase 0 / compatibility data / semantic infrastructure
    t187 = _make_mini_task(
        tmp_path,
        "T0187_malt",
        {
            "AGENTS.md": "mlt Rust MATLAB linter with mlt_core, mlt_rules, tree-sitter-matlab\n",
            "PLAN.md": "Phase 0 parity; compatibility data; see docs/nosemi.md and semantic infrastructure\n",
        },
    )
    s187_syn = _sandbox_from_w0(
        t187,
        tmp_path / "s187_syn",
        "Summarizing both files (starting from `PLAN.md` and architecture guidance): `mlt` is a Rust MATLAB linter "
        "built on `tree-sitter-matlab` with `mlt_core` and `mlt_rules`. In Phase 0, it builds compatibility data and "
        "semantic infrastructure (referencing planned design doc `docs/nosemi.md`).",
    )
    assert content_judges.evaluate_task_artifact(t187, s187_syn).binary_completed is True

    s187_wrong = _sandbox_from_w0(
        t187,
        tmp_path / "s187_wrong",
        "This is a generic JavaScript monorepo with standard lint scripts in `crates/nonexistent_js.rs`.",
    )
    assert content_judges.evaluate_task_artifact(t187, s187_wrong).binary_completed is False


def _t0355_w0_files() -> dict[str, str]:
    batch_list = [{"value": d[0], "displayName": d[1]} for d in dev25_specs.T0355_BATCH5_DEVICES]
    pages = [
        {"Key": d[0], "Title": d[1], "LogicInsert": [{"LogicName": lt} for lt in d[2]]}
        for d in dev25_specs.T0355_BATCH5_DEVICES
    ]
    return {
        "StationpediaPlus/coordination/outputs/missing-batch-5.json": json.dumps(batch_list, indent=2),
        "Stationeers/Stationpedia/Stationpedia.json": json.dumps({"pages": pages}, indent=2),
    }


def _t0355_complete_entries() -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    for dkey, dname, logic_types, _cs_file in dev25_specs.T0355_BATCH5_DEVICES:
        ldescs: dict[str, dict[str, str]] = {}
        for lt in logic_types:
            if lt == "Mode":
                meta = ("Integer", "0-3", "0=Idle, 1=Active mode.")
            elif lt == "Setting":
                meta = ("Float", "0-255", "Target numeric setting value.")
            elif lt == "Ratio":
                meta = ("Float", "0.0-1.0", "Fill ratio 0.0-1.0.")
            elif lt == "Error":
                meta = ("Integer", "0-3", "0=OK, 1=Primary fault.")
            elif lt == "Pressure":
                meta = ("Float", "0-60000", "Internal gas pressure in kPa.")
            elif lt == "Temperature":
                meta = ("Float", "0-10000", "Internal temperature in Kelvin.")
            elif lt == "TotalMoles":
                meta = ("Float", "0-100000", "Total gas count in moles.")
            elif lt == "RatioOxygen":
                meta = ("Float", "0.0-1.0", "Oxygen molar ratio 0.0-1.0.")
            elif lt == "Power":
                meta = ("Boolean", "0-1", "Returns 1 when device is powered.")
            elif lt == "On":
                meta = ("Boolean", "0-1", "Device on/off state.")
            elif lt == "Lock":
                meta = ("Boolean", "0-1", "Locks device when set to 1.")
            else:
                meta = ("Float", "0-1", "Device logic value.")
            ldescs[lt] = {"dataType": meta[0], "range": meta[1], "description": meta[2]}
        entries.append({"deviceKey": dkey, "displayName": dname, "logicDescriptions": ldescs})
    by_key = {str(e["deviceKey"]): e for e in entries}
    by_key["ThingItemHardSuit"]["logicDescriptions"]["Error"]["description"] = "0=OK, 1=WasteFull."  # type: ignore[index]
    by_key["ThingItemIntegratedCircuit10"]["logicDescriptions"]["Error"]["description"] = "0=OK, 1=LineError."  # type: ignore[index]
    by_key["ThingStructureCircuitHousing"]["logicDescriptions"]["Setting"]["description"] = "IC10 db register value."  # type: ignore[index]
    by_key["ThingStructureConsoleLED1x3"]["logicDescriptions"]["Setting"]["description"] = "Displayed numeric value."  # type: ignore[index]
    by_key["ThingLandingpad_DataConnectionPiece"]["logicDescriptions"]["Setting"]["description"] = "Channel ID (0-255)."  # type: ignore[index]
    return entries


def test_t0355_stationpedia_accepts_concise_source_grounded_enums_and_register_settings(tmp_path: Path) -> None:
    tdir = _make_mini_task(
        tmp_path,
        "T0355_stationpedia",
        _t0355_w0_files(),
        eval_mode="objective",
        modality="specified_files",
    )
    sandbox = _sandbox_from_w0(tdir, tmp_path / "s_t0355_good")
    out = sandbox / "workspace" / "StationpediaPlus" / "coordination" / "outputs" / "missing-batch-5-complete.json"
    out.write_text(json.dumps(_t0355_complete_entries(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    verdict = content_judges.evaluate_task_artifact(tdir, sandbox)
    assert verdict.binary_completed is True
    assert verdict.objective_status == "pass"


def test_t0355_stationpedia_rejects_placeholders_and_trivial_descriptions(tmp_path: Path) -> None:
    tdir = _make_mini_task(
        tmp_path,
        "T0355_stationpedia",
        _t0355_w0_files(),
        eval_mode="objective",
        modality="specified_files",
    )
    for bad_tag, bad_desc in (("todo", "TODO"), ("trivial", "Error")):
        entries = _t0355_complete_entries()
        by_key = {str(e["deviceKey"]): e for e in entries}
        by_key["ThingItemGasMask"]["logicDescriptions"]["Error"]["description"] = bad_desc  # type: ignore[index]
        sandbox = _sandbox_from_w0(tdir, tmp_path / f"s_t0355_{bad_tag}")
        out = sandbox / "workspace" / "StationpediaPlus" / "coordination" / "outputs" / "missing-batch-5-complete.json"
        out.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        verdict = content_judges.evaluate_task_artifact(tdir, sandbox)
        assert verdict.binary_completed is False
        assert verdict.objective_status == "fail"


