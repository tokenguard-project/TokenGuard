"""Native default open-source harness probe for the 4 RQ4 external baselines (Stage 1).

Replaces the deprecated Table A / Table B forced-porting route (see 12.15 ArkEvolution
Table VI unified 24x14 consensus). Each external baseline runs on its paper's native
default open-source harness under ``E:\\rq4-experiments\\external-baselines\\``:
1. ``more_with_less`` -> ``TRAE Agent`` (``bytedance/trae-agent``)
2. ``graphectory`` -> ``SWE-agent + plan_monitor`` (``Graphectory-application``)
3. ``coact`` -> ``mini-swe-agent + Kndy666/CoACT 4B`` (``SWE-agent/mini-swe-agent`` + ``THU-Agent/CoACT``)
4. ``supervisor_agent`` -> ``Smolagents + SupervisorAgent`` (``huggingface/smolagents`` + ``LINs-lab/SupervisorAgent``)

Primary smoke task is locked to ``T0294_invertix-take-home`` (pure Python CRAP defect
repair; read-only ``#226`` is strictly excluded from code-modification baseline smoke).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

import coact_4b_server_check
import telemetry_proxy

DEFAULT_EXPERIMENT_ROOT: Final[Path] = Path(r"E:\rq4-experiments")
DEFAULT_PROBE_OUT_DIR: Final[Path] = DEFAULT_EXPERIMENT_ROOT / "probe" / "external_baselines"
PRIMARY_SMOKE_TASK_ID: Final[str] = "T0294_invertix-take-home"
PRIMARY_SMOKE_MODEL_ID: Final[str] = "deepseek-chat"


@dataclass(frozen=True)
class ExternalHarnessSpec:
    """Configuration and domain scope for one external baseline on its native harness."""

    baseline_id: str
    paper_label: str
    native_harness: str
    applicable_domain: str
    subdir: str
    required_paths: tuple[str, ...]
    venv_rel: str
    default_model: str
    aux_model: str | None
    intervention_summary: str


EXTERNAL_HARNESS_SPECS: Final[tuple[ExternalHarnessSpec, ...]] = (
    ExternalHarnessSpec(
        baseline_id="more_with_less",
        paper_label="More with Less [ICSE'26]",
        native_harness="TRAE Agent",
        applicable_domain="code_modification_tasks",
        subdir="trae-agent-mwl",
        required_paths=("repo/pyproject.toml",),
        venv_rel=".venv",
        default_model=PRIMARY_SMOKE_MODEL_ID,
        aux_model=None,
        intervention_summary="Per-turn remaining-turns reminder + at most 1 dynamic budget extension (never fixed hard-stop)",
    ),
    ExternalHarnessSpec(
        baseline_id="graphectory",
        paper_label="Graphectory [OOPSLA'26]",
        native_harness="SWE-agent",
        applicable_domain="code_repair_tasks",
        subdir="swe-agent-graphectory",
        required_paths=(
            "repo/application/plan_monitor",
            "repo/application/SWE-agent",
            "repo/application/pyproject.toml",
        ),
        venv_rel=".venv",
        default_model=PRIMARY_SMOKE_MODEL_ID,
        aux_model=PRIMARY_SMOKE_MODEL_ID,
        intervention_summary="Native Graphectory-application plan_monitor (stagnation, oscillation, plan deviation) on SWE-agent",
    ),
    ExternalHarnessSpec(
        baseline_id="coact",
        paper_label="CoACT [ICSE'27]",
        native_harness="mini-swe-agent",
        applicable_domain="code_tasks",
        subdir="miniswe-coact",
        required_paths=(
            "mini-swe-agent/pyproject.toml",
            "CoACT/README.md",
        ),
        venv_rel=".venv",
        default_model=PRIMARY_SMOKE_MODEL_ID,
        aux_model="Kndy666/CoACT",
        intervention_summary="mini-swe-agent + Kndy666/CoACT 4B 4-bit compressor with pre-compression raw output capture",
    ),
    ExternalHarnessSpec(
        baseline_id="supervisor_agent",
        paper_label="SupervisorAgent [ICLR'26]",
        native_harness="Smolagents",
        applicable_domain="all_tasks",
        subdir="smolagents-supervisor",
        required_paths=(
            "smolagents/pyproject.toml",
            "SupervisorAgent/README.md",
        ),
        venv_rel=".venv",
        default_model=PRIMARY_SMOKE_MODEL_ID,
        aux_model=PRIMARY_SMOKE_MODEL_ID,
        intervention_summary="Smolagents step-callback SupervisorAgent monitor billed via transparent proxy into aux bucket X",
    ),
)


def build_e_drive_cache_env(
    experiment_root: Path = DEFAULT_EXPERIMENT_ROOT,
) -> dict[str, str]:
    """Return environment variables pinning all package/model caches to ``E:\\rq4-experiments\\caches``."""
    cache_root = experiment_root / "caches"
    env = {
        "HF_HOME": str(cache_root / "huggingface"),
        "HUGGINGFACE_HUB_CACHE": str(cache_root / "huggingface" / "hub"),
        "PIP_CACHE_DIR": str(cache_root / "pip"),
        "UV_CACHE_DIR": str(cache_root / "uv"),
        "npm_config_cache": str(cache_root / "npm"),
    }
    return env


def _venv_python(base_dir: Path, venv_rel: str) -> Path:
    win_py = base_dir / venv_rel / "Scripts" / "python.exe"
    if win_py.is_file():
        return win_py
    return base_dir / venv_rel / "bin" / "python"


def inspect_single_external_harness(
    spec: ExternalHarnessSpec,
    *,
    experiment_root: Path = DEFAULT_EXPERIMENT_ROOT,
) -> dict[str, Any]:
    """Inspect repo, isolated venv, and zero-Claude model pairing for one external baseline."""
    telemetry_proxy.assert_non_claude_target(spec.default_model)
    if spec.aux_model:
        telemetry_proxy.assert_non_claude_target(spec.aux_model)

    base = experiment_root / "external-baselines" / spec.subdir
    missing_paths = [
        rel for rel in spec.required_paths if not (base / rel).exists()
    ]
    vpy = _venv_python(base, spec.venv_rel)
    venv_ready = vpy.is_file()
    return {
        **asdict(spec),
        "base_dir": str(base),
        "repo_ready": len(missing_paths) == 0,
        "missing_paths": missing_paths,
        "venv_python": str(vpy),
        "venv_ready": venv_ready,
        "zero_claude_verified": True,
    }


def run_offline_check(
    *,
    experiment_root: Path = DEFAULT_EXPERIMENT_ROOT,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify all 4 external native harnesses, E-drive caches, pricing_v1.json, and #294 smoke task."""
    resolved_out = out_dir or (experiment_root / "probe" / "external_baselines")
    cache_env = build_e_drive_cache_env(experiment_root)
    caches_on_e = all(
        str(Path(v).resolve()).upper().startswith("E:\\") for v in cache_env.values()
    )

    pricing_path = experiment_root / "registry" / "pricing" / "pricing_v1.json"
    pricing_ok = False
    pricing_error = None
    try:
        telemetry_proxy.load_pricing_table(pricing_path)
        pricing_ok = True
    except (OSError, ValueError, KeyError) as exc:
        pricing_error = str(exc)

    smoke_task_dir = experiment_root / "tasks" / PRIMARY_SMOKE_TASK_ID
    smoke_task_ready = (
        (smoke_task_dir / "W0" / "w0_manifest.json").is_file()
        and (smoke_task_dir / "judge_pkg" / "four_mock_receipt.json").is_file()
        and (smoke_task_dir / "W0" / "workspace" / ".pre-commit-config.yaml").is_file()
    )

    harnesses = [
        inspect_single_external_harness(spec, experiment_root=experiment_root)
        for spec in EXTERNAL_HARNESS_SPECS
    ]
    coact_check = coact_4b_server_check.run_coact_readiness_check(
        hf_cache_dir=Path(cache_env["HF_HOME"]),
        pricing_path=pricing_path,
    )

    all_repos_ready = all(h["repo_ready"] for h in harnesses)
    all_venvs_ready = all(h["venv_ready"] for h in harnesses)
    passed = bool(
        all_repos_ready
        and caches_on_e
        and pricing_ok
        and smoke_task_ready
        and coact_check["offline_scaffold_ready"]
    )

    report = {
        "schema_version": "rq4-external-native-probe-v1",
        "mode": "offline-check",
        "passed": passed,
        "all_repos_ready": all_repos_ready,
        "all_venvs_ready": all_venvs_ready,
        "caches_strictly_on_e_drive": caches_on_e,
        "cache_env": cache_env,
        "pricing_path": str(pricing_path),
        "pricing_valid": pricing_ok,
        "pricing_error": pricing_error,
        "primary_smoke_task_id": PRIMARY_SMOKE_TASK_ID,
        "primary_smoke_task_ready": smoke_task_ready,
        "primary_smoke_model_id": PRIMARY_SMOKE_MODEL_ID,
        "zero_claude_enforced": True,
        "harnesses": harnesses,
        "coact_4b_check": coact_check,
    }
    resolved_out.mkdir(parents=True, exist_ok=True)
    (resolved_out / "offline_check_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 1 native open-source harness probe for the 4 RQ4 external baselines."
    )
    parser.add_argument(
        "--mode",
        choices=("offline-check", "live-probe"),
        default="offline-check",
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_EXPERIMENT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.mode == "live-probe":
        raise SystemExit(
            "live-probe requires explicit Stage 1 paid-run authorization and active non-Claude API key."
        )

    report = run_offline_check(experiment_root=args.root, out_dir=args.out_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "DEFAULT_EXPERIMENT_ROOT",
    "DEFAULT_PROBE_OUT_DIR",
    "EXTERNAL_HARNESS_SPECS",
    "ExternalHarnessSpec",
    "PRIMARY_SMOKE_MODEL_ID",
    "PRIMARY_SMOKE_TASK_ID",
    "build_e_drive_cache_env",
    "inspect_single_external_harness",
    "main",
    "run_offline_check",
]
