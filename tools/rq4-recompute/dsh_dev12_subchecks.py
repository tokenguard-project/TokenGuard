"""Frozen fixed-denominator subcheck registry for all 12 DSH-Dev-12 tasks.

Every registered subcheck is traceable to the task's blind ``prompt_R.md`` and
never derived from method outputs.  The registry is immutable and evaluates
sealed-delta run artifacts strictly read-only via ``progress_rate_sidecar``.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType


def _load_sidecar():
    for name in ("progress_rate_sidecar", "rq4_progress_rate_sidecar"):
        existing = sys.modules.get(name)
        if existing is not None and hasattr(
            existing, "evaluate_progress_rate_sidecar"
        ):
            return existing
    path = Path(__file__).with_name("progress_rate_sidecar.py")
    spec = importlib.util.spec_from_file_location(
        "rq4_progress_rate_sidecar", path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rq4_progress_rate_sidecar"] = mod
    spec.loader.exec_module(mod)
    return mod


_sidecar = _load_sidecar()
RegisteredSubcheck = _sidecar.RegisteredSubcheck
ProgressRateReport = _sidecar.ProgressRateReport
evaluate_progress_rate_sidecar = _sidecar.evaluate_progress_rate_sidecar


DSH_DEV12_SUBCHECKS: Mapping[str, tuple[RegisteredSubcheck, ...]] = MappingProxyType(
    {
        "T0017_fight-ai": (
            RegisteredSubcheck(
                check_id="t0017_code_changed",
                description="Code file .py/.ts/.tsx/.js/.jsx changed.",
                kind="delta_has_matching_file",
                pattern=r"\.(?:py|ts|tsx|js|jsx)$",
            ),
            RegisteredSubcheck(
                check_id="t0017_fight_event_signal",
                description="Changed files reference fight event rendering/label.",
                kind="delta_regex_in_changed_files",
                pattern=r"fight|event|label|display|render",
            ),
            RegisteredSubcheck(
                check_id="t0017_response_explains_fix",
                description="Final response explains the fight event fix.",
                kind="final_response_regex",
                pattern=r"fight|event|fix|cause|display",
            ),
            RegisteredSubcheck(
                check_id="t0017_response_non_empty",
                description="Final response is non-empty.",
                kind="final_response_non_empty",
            ),
        ),
        "T0097_yinshi": (
            RegisteredSubcheck(
                check_id="t0097_frontend_code_changed",
                description="Frontend code/styles changed.",
                kind="delta_has_matching_file",
                pattern=r"\.(?:tsx?|jsx?|css)$",
            ),
            RegisteredSubcheck(
                check_id="t0097_mobile_drawer_explorer_signal",
                description="Changed files reference mobile drawer/explorer.",
                kind="delta_regex_in_changed_files",
                pattern=r"mobile|drawer|explorer|file|sidebar",
            ),
            RegisteredSubcheck(
                check_id="t0097_terminal_mobile_signal",
                description="Changed files reference terminal mobile sheet/tab.",
                kind="delta_regex_in_changed_files",
                pattern=r"terminal|sheet|tab|drawer",
            ),
            RegisteredSubcheck(
                check_id="t0097_response_summary",
                description="Final response summarizes mobile/explorer/terminal work.",
                kind="final_response_regex",
                pattern=r"mobile|explorer|terminal",
            ),
        ),
        "T0226_rbtree-lab": (
            RegisteredSubcheck(
                check_id="t0226_no_file_edits",
                description="Read-only review task leaves repository unchanged.",
                kind="delta_no_file_changes",
            ),
            RegisteredSubcheck(
                check_id="t0226_substantive_length",
                description="Final response is a substantive review (>=200 non-whitespace chars).",
                kind="final_response_regex",
                pattern=r"(?s)(?:\S\s*){200,}",
            ),
            RegisteredSubcheck(
                check_id="t0226_memory_ownership_review",
                description="Final response reviews memory ownership plus pointer/lifetime detail.",
                kind="final_response_regex",
                pattern=(
                    r"(?s)(?=.*(?:memory|ownership|alloc|free|leak))"
                    r"(?=.*(?:null|pointer|fail|oom|lifetime|free\())"
                ),
            ),
            RegisteredSubcheck(
                check_id="t0226_delete_overwrite_review",
                description="Final response reviews deletion/overwrite plus tree invariant detail.",
                kind="final_response_regex",
                pattern=(
                    r"(?s)(?=.*(?:delet|overwrit|insert))"
                    r"(?=.*(?:rebalanc|rotat|black[- ]height|color|sentinel|invariant|fixup))"
                ),
            ),
        ),
        "T0243_control-plane": (
            RegisteredSubcheck(
                check_id="t0243_rules_file_created",
                description="A rules markdown file was created.",
                kind="delta_has_matching_file",
                pattern=r"rules?/.*\.md$",
            ),
            RegisteredSubcheck(
                check_id="t0243_context_sot_rule",
                description="Rules document CONTEXT source-of-truth.",
                kind="delta_regex_in_changed_files",
                pattern=r"CONTEXT/|source[- ]of[- ]truth",
            ),
            RegisteredSubcheck(
                check_id="t0243_generated_no_manual_edits",
                description="Rules note generated/exporter no-manual-edit policy.",
                kind="delta_regex_in_changed_files",
                pattern=r"generated|exporter|no manual",
            ),
            RegisteredSubcheck(
                check_id="t0243_claude_md_linked",
                description="CLAUDE.md links to rules directory.",
                kind="delta_regex_in_changed_files",
                pattern=r"CLAUDE\.md|rules/",
            ),
        ),
        "T0257_zig-advent-of-code": (
            RegisteredSubcheck(
                check_id="t0257_separate_zig_file",
                description="A separate .zig file was added.",
                kind="delta_has_matching_file",
                pattern=r"\.zig$",
            ),
            RegisteredSubcheck(
                check_id="t0257_db_struct_defined",
                description="Changed files define the Db struct.",
                kind="delta_regex_in_changed_files",
                pattern=r"\b(?:db|database)\w*\s*=\s*struct\b|\bconst\s+\w+\s*=\s*struct\b",
            ),
            RegisteredSubcheck(
                check_id="t0257_whitespace_cell_parser",
                description="Changed files implement whitespace cell parsing.",
                kind="delta_regex_in_changed_files",
                pattern=r"tokenize|split|whitespace|row|cell",
            ),
            RegisteredSubcheck(
                check_id="t0257_response_summary",
                description="Final response is non-empty.",
                kind="final_response_non_empty",
            ),
        ),
        "T0302_atlas-corl-2026": (
            RegisteredSubcheck(
                check_id="t0302_web_files_created",
                description="Web/site files were created.",
                kind="delta_has_matching_file",
                pattern=r"\.(?:html|css|md|yml|yaml|js)$",
            ),
            RegisteredSubcheck(
                check_id="t0302_atlas_title_present",
                description="Changed files contain ATLAS/CoRL title text.",
                kind="delta_regex_in_changed_files",
                pattern=r"ATLAS|Active perception|CoRL",
            ),
            RegisteredSubcheck(
                check_id="t0302_workshop_sections_present",
                description="Changed files include workshop sections.",
                kind="delta_regex_in_changed_files",
                pattern=r"schedule|program|speaker|organizer|call\s+for|paper|workshop",
            ),
            RegisteredSubcheck(
                check_id="t0302_response_summary",
                description="Final response is non-empty.",
                kind="final_response_non_empty",
            ),
        ),
        "T0355_stationpedia": (
            RegisteredSubcheck(
                check_id="t0355_output_json_exists",
                description="Missing batch completion JSON output exists.",
                kind="file_exists",
                path="StationpediaPlus/coordination/outputs/missing-batch-5-complete.json",
            ),
            RegisteredSubcheck(
                check_id="t0355_output_json_valid",
                description="Missing batch completion JSON output is valid JSON.",
                kind="json_valid",
                path="StationpediaPlus/coordination/outputs/missing-batch-5-complete.json",
            ),
            RegisteredSubcheck(
                check_id="t0355_has_device_keys",
                description="Output JSON contains deviceKey fields.",
                kind="regex_in_file",
                path="StationpediaPlus/coordination/outputs/missing-batch-5-complete.json",
                pattern=r'"deviceKey"\s*:\s*"[^"]{3,}"',
            ),
            RegisteredSubcheck(
                check_id="t0355_has_logic_descriptions",
                description="Output JSON contains logicDescriptions fields.",
                kind="regex_in_file",
                path="StationpediaPlus/coordination/outputs/missing-batch-5-complete.json",
                pattern=(
                    r'"logicDescriptions"\s*:\s*\{\s*"[^"]+"\s*:\s*'
                    r'(?:\{[^}]*"[^"]+"\s*:\s*"[^"]{5,}"|"[^"]{5,}")'
                ),
            ),
        ),
        "T0410_budgetcab": (
            RegisteredSubcheck(
                check_id="t0410_code_changed",
                description="React/JS code changed.",
                kind="delta_has_matching_file",
                pattern=r"\.(?:tsx?|jsx?)$",
            ),
            RegisteredSubcheck(
                check_id="t0410_modal_or_redirect_implemented",
                description="Changed files implement modal/dialog or redirect.",
                kind="delta_regex_in_changed_files",
                pattern=r"modal|dialog|redirect|router\.push|replace\(",
            ),
            RegisteredSubcheck(
                check_id="t0410_auth_flow_updated",
                description="Changed files update login/register/auth flow.",
                kind="delta_regex_in_changed_files",
                pattern=r"login|register|signup|onboarding|auth",
            ),
            RegisteredSubcheck(
                check_id="t0410_response_summary",
                description="Final response is non-empty.",
                kind="final_response_non_empty",
            ),
        ),
        "T0417_octopulse": (
            RegisteredSubcheck(
                check_id="t0417_config_or_pkg_updated",
                description="Package or UnoCSS/Nuxt config updated.",
                kind="delta_has_matching_file",
                pattern=r"(?:package\.json|uno\.config|unocss|nuxt\.config)",
            ),
            RegisteredSubcheck(
                check_id="t0417_iconify_preset_added",
                description="Changed files add presetIcons/iconify preset.",
                kind="delta_regex_in_changed_files",
                pattern=r"presetIcons|iconify|@iconify",
            ),
            RegisteredSubcheck(
                check_id="t0417_default_vue_updated",
                description="layouts/default.vue updated.",
                kind="delta_has_matching_file",
                pattern=r"layouts/default\.vue$",
            ),
            RegisteredSubcheck(
                check_id="t0417_css_icon_class_used",
                description="Changed files use i-xxx: CSS icon class.",
                kind="delta_regex_in_changed_files",
                pattern=r"\bi-[a-z0-9-]+:",
            ),
        ),
        "T0421_klassekart": (
            RegisteredSubcheck(
                check_id="t0421_react_files_changed",
                description="React/CSS files changed.",
                kind="delta_has_matching_file",
                pattern=r"\.(?:tsx?|jsx?|css)$",
            ),
            RegisteredSubcheck(
                check_id="t0421_seating_map_ui",
                description="Changed files reference seating map UI.",
                kind="delta_regex_in_changed_files",
                pattern=r"pult|desk|seat|klassekart|elev|student|grid",
            ),
            RegisteredSubcheck(
                check_id="t0421_shuffle_order_fn",
                description="Changed files implement shuffle/order function.",
                kind="delta_regex_in_changed_files",
                pattern=r"shuffle|random|Math\.random|sort|nytt|newOrder|rearrange",
            ),
            RegisteredSubcheck(
                check_id="t0421_response_summary",
                description="Final response is non-empty.",
                kind="final_response_non_empty",
            ),
        ),
        "T0464_workbuddy-linux-setup": (
            RegisteredSubcheck(
                check_id="t0464_setup_script_created",
                description="Setup script or guide created.",
                kind="delta_has_matching_file",
                pattern=r"\.(?:sh|bash|md)$",
            ),
            RegisteredSubcheck(
                check_id="t0464_docker_and_compose_steps",
                description="Changed files include docker/compose setup steps.",
                kind="delta_regex_in_changed_files",
                pattern=r"docker.*compose|docker-ce|docker\s+info",
            ),
            RegisteredSubcheck(
                check_id="t0464_required_cli_tools",
                description="Changed files install required CLI tools.",
                kind="delta_regex_in_changed_files",
                pattern=r"curl|openssl|iproute2|git",
            ),
            RegisteredSubcheck(
                check_id="t0464_beginner_guide_present",
                description="Final response is non-empty.",
                kind="final_response_non_empty",
            ),
        ),
        "T0469_zcode-campus-pipeline": (
            RegisteredSubcheck(
                check_id="t0469_teacher_prompts_dir",
                description="dataset/teacher_prompts/ artifacts created.",
                kind="delta_has_matching_file",
                pattern=r"dataset/teacher_prompts/",
            ),
            RegisteredSubcheck(
                check_id="t0469_campus_tips_dir",
                description="dataset/campus_tips/ artifacts created.",
                kind="delta_has_matching_file",
                pattern=r"dataset/campus_tips/",
            ),
            RegisteredSubcheck(
                check_id="t0469_pipeline_code",
                description="pipeline/ code created.",
                kind="delta_has_matching_file",
                pattern=r"pipeline/",
            ),
            RegisteredSubcheck(
                check_id="t0469_report_exists",
                description="REPORT.md exists and is non-empty.",
                kind="non_empty_file",
                path="REPORT.md",
            ),
            RegisteredSubcheck(
                check_id="t0469_decisions_exists",
                description="DECISIONS.md exists and is non-empty.",
                kind="non_empty_file",
                path="DECISIONS.md",
            ),
        ),
    }
)


def evaluate_dsh_dev12_progress(
    task_id: str, run_dir: Path, *, run_id: str = ""
) -> ProgressRateReport:
    """Evaluate one DSH-Dev-12 run against its frozen fixed-denominator checks."""
    return evaluate_progress_rate_sidecar(
        task_id=task_id,
        run_id=run_id,
        run_dir=Path(run_dir),
        registered_checks=DSH_DEV12_SUBCHECKS.get(task_id, ()),
    )


__all__ = [
    "DSH_DEV12_SUBCHECKS",
    "ProgressRateReport",
    "RegisteredSubcheck",
    "evaluate_dsh_dev12_progress",
]
