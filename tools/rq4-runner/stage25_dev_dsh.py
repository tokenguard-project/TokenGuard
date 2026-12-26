"""Single-run Stage 2.5 Dev-25 DSH launcher (plan by default, --execute one run).

The launcher only wires the frozen ``dev25_specs.DEV25_SPECS`` whitelist to the
existing ``run_single_live_trial`` orchestrator.  ``DEEPSEEK_API_KEY`` is
inherited from the process environment by the existing launcher path; this
module never reads, logs, or forwards credential values itself.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Callable, Iterable, Mapping

_RUNNER_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _RUNNER_DIR.parents[1]
_FACTORY_DIR = _REPO_ROOT / "tools" / "rq4-factory"

DEFAULT_EXP_ROOT = Path(r"E:\rq4-experiments")
DEFAULT_BATCH_ID = "stage25_dev_dsh"
DSH_HOST = "dsh"
DSH_MODEL = "deepseek-official/deepseek-flash"
NODE_EXE = Path(r"D:\node.exe")
PINNED_DSH_ENTRY_JS = (
    DEFAULT_EXP_ROOT
    / "pinned-harnesses"
    / "dsh-0.2.3-alpha.3"
    / "node_modules"
    / "@deepseek-ai"
    / "dsh"
    / "lib"
    / "bin.js"
)
VARIANTS = ("V0", "V0-D", "V1", "V2a", "V2b")
WAVES = (2, 3)
WAVE2_TASK_INDICES = (469, 294, 1, 410)
WAVE2_VARIANT = "V2b"
W1_WAVE = 4
W1_BATCH_ID = "stage25_w1_core18_dsh"
W1_VARIANTS = ("V0", "W1-OPT", "W1-UESC", "W1-UREM", "W1-UBLK")
CORE18_DEV25_INDICES = (
    1,
    17,
    97,
    146,
    153,
    154,
    226,
    228,
    243,
    257,
    260,
    294,
    355,
    410,
    421,
    424,
    464,
    469,
)
V3_WAVE = 5
V3_BATCH_ID = "stage25_v3_dsh_dev"
V3_VARIANTS = (
    "V0-V3",
    "W1-V3",
    "W1-V3-F4SILENT",
    "W1-V3-B2",
    "W1-V3-B2-NOFOLD",
    "W1-V3-FULL",
    "W1-V3-FULL-NOSTAG",
    "TERSE-PROMPT",
    "W1-MATURE-EXP",
    "W1-MATURE-V2",
    "W1-MATURE-V2B",
    "W1-MATURE-V22",
    "W1-MATURE-V22-KEEP",
    "W1-MATURE-V22-NOSEM",
    "W1-MATURE-V22-W1ONLY",
    "W1-MATURE-V22-W12",
    "W1-MATURE-V22-PLACEBO",
    "W1-MATURE-V24",
    "W1-MATURE-V25",
    "W1-MATURE-V26",
    "W1-MATURE-V27",
    "W1-MATURE-V28",
    "W1-MATURE-V29",
)
#: 12 verified objective Dev-25 tasks (excludes dead-WSL T0153 and
#: broken-judge T0294).
DSH_DEV12_INDICES = (17, 97, 226, 243, 257, 302, 355, 410, 417, 421, 464, 469)
#: Task package roots, same W0 layout: the dev set, then the formal packages.
TASK_ROOT_NAMES = ("tasks", "tasks_eval")


def task_w0_dir(exp_root: Path, task_id: str) -> Path:
    """Return ``<root>/<task_id>/W0`` from whichever task root holds the task.

    A task in neither root keeps the old dev-set path (the run then fails on
    the missing W0 as before); a task in both roots is refused.
    """
    found = [
        Path(exp_root) / name / task_id / "W0"
        for name in TASK_ROOT_NAMES
        if (Path(exp_root) / name / task_id / "W0" / "w0_manifest.json").is_file()
    ]
    if len(found) > 1:
        raise ValueError(f"task_w0_ambiguous: {task_id!r} {found}")
    return found[0] if found else Path(exp_root) / TASK_ROOT_NAMES[0] / task_id / "W0"


def resolve_task_id(exp_root: Path, token: str) -> str:
    """Resolve ``T0001_autoapprover``, ``T0001`` or ``1`` across both task roots."""
    text = str(token).strip()
    if not text:
        raise ValueError("empty_task_token")
    if "_" in text:
        if not (task_w0_dir(exp_root, text) / "w0_manifest.json").is_file():
            raise ValueError(f"task_token_missing: {token!r}")
        return text
    digits = text[1:] if text[:1] in "Tt" else text
    if not digits.isdigit():
        raise ValueError(f"bad_task_token: {token!r}")
    prefix = f"T{int(digits):04d}_"
    hits = sorted(
        {
            d.name
            for name in TASK_ROOT_NAMES
            if (Path(exp_root) / name).is_dir()
            for d in (Path(exp_root) / name).iterdir()
            if d.name.startswith(prefix) and (d / "W0" / "w0_manifest.json").is_file()
        }
    )
    if len(hits) != 1:
        raise ValueError(
            f"task_token_{'missing' if not hits else 'ambiguous'}: {token!r} {hits}"
        )
    task_w0_dir(exp_root, hits[0])
    return hits[0]


@dataclass(frozen=True)
class Stage25RunPlan:
    wave: int
    task_id: str
    variant: str
    arm: str
    run_id: str
    repeat_idx: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "wave": self.wave,
            "task_id": self.task_id,
            "variant": self.variant,
            "arm": self.arm,
            "run_id": self.run_id,
            "repeat_idx": self.repeat_idx,
        }


def _load_tool_module(mod_name: str, path: Path):
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_dev25_specs():
    return tuple(
        _load_tool_module("dev25_specs", _FACTORY_DIR / "dev25_specs.py").DEV25_SPECS
    )


def _resolve_spec(task: str, specs: Iterable[Any] | None = None):
    specs = tuple(load_dev25_specs() if specs is None else specs)
    text = str(task).strip()
    for spec in specs:
        if spec.task_id == text:
            return spec
    if text.isdigit():
        for spec in specs:
            if spec.index == int(text):
                return spec
    matches = [
        spec
        for spec in specs
        if spec.task_id.startswith(text + "_") or f"T{spec.index:04d}" == text
    ]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"task_not_in_dev25_specs: {task!r}")


def _validate_selection(
    wave: int, task: str, variant: str, specs: Iterable[Any] | None = None
):
    if wave not in WAVES:
        raise ValueError(f"invalid_wave: {wave!r}")
    if variant not in VARIANTS:
        raise ValueError(f"invalid_variant: {variant!r}")
    spec = _resolve_spec(task, specs)
    if wave == 2:
        if spec.index not in WAVE2_TASK_INDICES or variant != WAVE2_VARIANT:
            raise ValueError("wave2_only_allows_T0469_T0294_T0001_T0410_V2b")
    return spec


def arm_for_variant(variant: str) -> str:
    if (
        variant not in VARIANTS
        and variant not in W1_VARIANTS
        and variant not in V3_VARIANTS
    ):
        raise ValueError(f"invalid_variant: {variant!r}")
    return "vanilla" if variant == "V0" else "full"


def run_id_for(wave: int, task_id: str, variant: str, repeat_idx: int = 0) -> str:
    return f"stage25_dev_w{wave}_{task_id}_{variant}_r{repeat_idx}"


def plan_for(
    wave: int,
    task: str,
    variant: str,
    repeat_idx: int = 0,
    *,
    specs: Iterable[Any] | None = None,
) -> Stage25RunPlan:
    spec = _validate_selection(wave, task, variant, specs)
    return Stage25RunPlan(
        wave=wave,
        task_id=spec.task_id,
        variant=variant,
        arm=arm_for_variant(variant),
        run_id=run_id_for(wave, spec.task_id, variant, repeat_idx),
        repeat_idx=repeat_idx,
    )


def build_plan(wave: int, *, specs: Iterable[Any] | None = None) -> tuple[Stage25RunPlan, ...]:
    if wave not in WAVES:
        raise ValueError(f"invalid_wave: {wave!r}")
    specs = tuple(load_dev25_specs() if specs is None else specs)
    if wave == 2:
        by_index = {spec.index: spec for spec in specs}
        entries = []
        for index in WAVE2_TASK_INDICES:
            spec = by_index.get(index)
            if spec is None:
                raise ValueError(f"task_not_in_dev25_specs: {index}")
            entries.append(
                plan_for(wave, spec.task_id, WAVE2_VARIANT, specs=specs)
            )
        return tuple(entries)
    return tuple(
        plan_for(wave, spec.task_id, variant, specs=specs)
        for spec in specs
        for variant in VARIANTS
    )


def plan_w1_core18(
    variant: str,
    *,
    task: str | None = None,
    repeat_idx: int = 0,
    specs: Iterable[Any] | None = None,
) -> tuple[Stage25RunPlan, ...]:
    """Plan the W1 Core-18 hemostasis gate for one variant.

    All 18 tasks are already-packed Dev-25 tasks; an optional ``task`` narrows
    the plan to one of them.
    """

    if variant not in W1_VARIANTS:
        raise ValueError(f"invalid_w1_variant: {variant!r}")
    if isinstance(repeat_idx, bool) or not isinstance(repeat_idx, int) or repeat_idx < 0:
        raise ValueError(f"invalid_repeat_idx: {repeat_idx!r}")
    specs = tuple(load_dev25_specs() if specs is None else specs)
    by_index = {spec.index: spec for spec in specs}
    selected = []
    for index in CORE18_DEV25_INDICES:
        spec = by_index.get(index)
        if spec is None:
            raise ValueError(f"task_not_in_dev25_specs: {index}")
        selected.append(spec)
    if task is not None:
        resolved = _resolve_spec(task, specs)
        if resolved.index not in CORE18_DEV25_INDICES:
            raise ValueError(f"task_not_in_w1_core18: {task!r}")
        selected = [resolved]
    return tuple(
        Stage25RunPlan(
            wave=W1_WAVE,
            task_id=spec.task_id,
            variant=variant,
            arm=arm_for_variant(variant),
            run_id=run_id_for(W1_WAVE, spec.task_id, variant, repeat_idx),
            repeat_idx=repeat_idx,
        )
        for spec in selected
    )


def plan_v3_dsh_dev(
    variant: str,
    *,
    task: str | None = None,
    tasks: Iterable[Any] | None = None,
    repeat_idx: int = 0,
    specs: Iterable[Any] | None = None,
) -> tuple[Stage25RunPlan, ...]:
    """Plan the TokenGuard-v3 DSH dev batch for one variant.

    The default selection is the 12 verified objective Dev-25 tasks in
    ``DSH_DEV12_INDICES``; ``task`` narrows to one of them, while ``tasks``
    selects any explicit Dev-25 task selectors (ids, indices or specs).
    """

    if variant not in V3_VARIANTS:
        raise ValueError(f"invalid_v3_variant: {variant!r}")
    if isinstance(repeat_idx, bool) or not isinstance(repeat_idx, int) or repeat_idx < 0:
        raise ValueError(f"invalid_repeat_idx: {repeat_idx!r}")
    specs = tuple(load_dev25_specs() if specs is None else specs)
    by_index = {spec.index: spec for spec in specs}
    selected = []
    if tasks is not None:
        if isinstance(tasks, (str, bytes)):
            raise ValueError(f"invalid_v3_tasks: {tasks!r}")
        for item in tasks:
            if hasattr(item, "task_id") and hasattr(item, "index"):
                spec = item
            else:
                spec = _resolve_spec(str(item), specs)
            selected.append(spec)
        if not selected:
            raise ValueError("invalid_v3_tasks: empty")
        if task is not None:
            resolved = _resolve_spec(task, specs)
            if resolved.task_id not in {spec.task_id for spec in selected}:
                raise ValueError(f"task_not_in_v3_dsh_dev: {task!r}")
            selected = [resolved]
    else:
        for index in DSH_DEV12_INDICES:
            spec = by_index.get(index)
            if spec is None:
                raise ValueError(f"task_not_in_dev25_specs: {index}")
            selected.append(spec)
        if task is not None:
            resolved = _resolve_spec(task, specs)
            if resolved.index not in DSH_DEV12_INDICES:
                raise ValueError(f"task_not_in_v3_dsh_dev: {task!r}")
            selected = [resolved]
    return tuple(
        Stage25RunPlan(
            wave=V3_WAVE,
            task_id=spec.task_id,
            variant=variant,
            arm=arm_for_variant(variant),
            run_id=run_id_for(V3_WAVE, spec.task_id, variant, repeat_idx),
            repeat_idx=repeat_idx,
        )
        for spec in selected
    )


def _default_runner() -> Callable[..., Any]:
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    mod = _load_tool_module(
        "rq4_live_orchestrator", _RUNNER_DIR / "live_orchestrator.py"
    )
    return mod.run_single_live_trial


def _default_policy_builder() -> Callable[..., Any]:
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    from src.engine.detection.redundancy.online_runtime import build_stage25_policy

    return build_stage25_policy


def _run_artifact_paths(entry: Stage25RunPlan, exp_root: Path, batch_id: str):
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    from src.harness.experiment_storage import run_artifact_paths

    return run_artifact_paths(
        Path(exp_root),
        batch_id,
        entry.task_id,
        DSH_HOST,
        entry.arm,
        entry.repeat_idx,
        entry.run_id,
    )


def run_dir_for(entry: Stage25RunPlan, exp_root: Path, batch_id: str) -> Path:
    return _run_artifact_paths(entry, exp_root, batch_id).run_dir


def execute_plan(
    entry: Stage25RunPlan,
    *,
    exp_root: Path = DEFAULT_EXP_ROOT,
    batch_id: str = DEFAULT_BATCH_ID,
    runner: Callable[..., Any] | None = None,
    policy_builder: Callable[..., Any] | None = None,
) -> Any:
    """Execute exactly one planned run through the existing live orchestrator.

    Any existing run directory (including failed runs) is never overwritten or
    removed; a failure from the orchestrator is re-raised with partial run
    artifacts left in place.
    """

    _validate_selection(entry.wave, entry.task_id, entry.variant)
    expected = plan_for(
        entry.wave, entry.task_id, entry.variant, entry.repeat_idx
    )
    if entry != expected:
        raise ValueError("plan_entry_mismatch")
    if entry.variant not in entry.run_id:
        raise ValueError("run_id_missing_variant")
    exp_root = Path(exp_root)
    run_dir = run_dir_for(entry, exp_root, batch_id)
    if run_dir != _run_artifact_paths(entry, exp_root, batch_id).run_dir:
        raise ValueError("run_dir_mismatch")
    if run_dir.exists():
        raise FileExistsError(f"run_exists_no_overwrite: {run_dir}")

    policy_config = None
    if entry.variant != "V0":
        builder = policy_builder or _default_policy_builder()
        policy_config = builder(entry.variant, enable_f6_online_llm=False)

    runner_fn = runner or _default_runner()
    kwargs = {
        "exp_root": exp_root,
        "batch_id": batch_id,
        "task_id": entry.task_id,
        "host": DSH_HOST,
        "arm": entry.arm,
        "repeat_idx": entry.repeat_idx,
        "run_id": entry.run_id,
        "w0_dir": task_w0_dir(exp_root, entry.task_id),
        "pricing_path": exp_root / "registry" / "pricing" / "pricing_v1.json",
        "model": DSH_MODEL,
        "executable_path": NODE_EXE,
        "dsh_entry_js": PINNED_DSH_ENTRY_JS,
        "verify_binary": True,
        "timeout_s": None,
        "use_live_semantic": True,
        "enable_f6_online_llm": False,
        "policy_config": policy_config,
    }
    try:
        return runner_fn(**kwargs)
    except Exception:
        # Failed runs are preserved in place for audit; never delete or retry here.
        raise


def execute_w1_plan(
    entry: Stage25RunPlan,
    *,
    exp_root: Path = DEFAULT_EXP_ROOT,
    batch_id: str = W1_BATCH_ID,
    runner: Callable[..., Any] | None = None,
    policy_builder: Callable[..., Any] | None = None,
    pricing_path: Path | str | None = None,
) -> Any:
    """Execute exactly one planned W1 Core-18 run through the live orchestrator.

    Shares the Stage 2.5 non-overwriting contract: an existing run directory
    (including a failed one) is never overwritten or removed, and a runner
    failure is re-raised with partial artifacts preserved in place.
    """

    if entry.wave != W1_WAVE:
        raise ValueError(f"invalid_w1_wave: {entry.wave!r}")
    if entry.variant not in W1_VARIANTS:
        raise ValueError(f"invalid_w1_variant: {entry.variant!r}")
    expected = plan_w1_core18(
        entry.variant, task=entry.task_id, repeat_idx=entry.repeat_idx
    )[0]
    if entry != expected:
        raise ValueError("plan_entry_mismatch")
    if entry.variant not in entry.run_id:
        raise ValueError("run_id_missing_variant")
    exp_root = Path(exp_root)
    run_dir = run_dir_for(entry, exp_root, batch_id)
    if run_dir != _run_artifact_paths(entry, exp_root, batch_id).run_dir:
        raise ValueError("run_dir_mismatch")
    if run_dir.exists():
        raise FileExistsError(f"run_exists_no_overwrite: {run_dir}")

    policy_config = None
    if entry.variant != "V0":
        builder = policy_builder or _default_policy_builder()
        policy_config = builder(entry.variant, enable_f6_online_llm=False)

    resolved_pricing = (
        Path(pricing_path)
        if pricing_path is not None
        else exp_root / "registry" / "pricing" / "pricing_v1.json"
    )
    runner_fn = runner or _default_runner()
    kwargs = {
        "exp_root": exp_root,
        "batch_id": batch_id,
        "task_id": entry.task_id,
        "host": DSH_HOST,
        "arm": entry.arm,
        "repeat_idx": entry.repeat_idx,
        "run_id": entry.run_id,
        "w0_dir": task_w0_dir(exp_root, entry.task_id),
        "pricing_path": resolved_pricing,
        "model": DSH_MODEL,
        "executable_path": NODE_EXE,
        "dsh_entry_js": PINNED_DSH_ENTRY_JS,
        "verify_binary": True,
        "timeout_s": None,
        "use_live_semantic": True,
        "enable_f6_online_llm": False,
        "policy_config": policy_config,
    }
    try:
        return runner_fn(**kwargs)
    except Exception:
        # Failed runs are preserved in place for audit; never delete or retry here.
        raise


def execute_v3_plan(
    entry: Stage25RunPlan,
    *,
    exp_root: Path = DEFAULT_EXP_ROOT,
    batch_id: str = V3_BATCH_ID,
    runner: Callable[..., Any] | None = None,
    policy_builder: Callable[..., Any] | None = None,
    pricing_path: Path | str | None = None,
) -> Any:
    """Execute one planned TokenGuard-v3 DSH dev run via the orchestrator.

    Shares the Stage 2.5 non-overwriting contract: an existing run directory
    (including a failed one) is never overwritten or removed, and a runner
    failure is re-raised with partial artifacts preserved in place.
    """

    if entry.wave != V3_WAVE:
        raise ValueError(f"invalid_v3_wave: {entry.wave!r}")
    if entry.variant not in V3_VARIANTS:
        raise ValueError(f"invalid_v3_variant: {entry.variant!r}")
    expected_entries = {
        planned.task_id: planned
        for planned in plan_v3_dsh_dev(
            entry.variant, repeat_idx=entry.repeat_idx
        )
    }
    expected = expected_entries.get(entry.task_id)
    if expected is None:
        expected = plan_v3_dsh_dev(
            entry.variant,
            tasks=(entry.task_id,),
            repeat_idx=entry.repeat_idx,
        )[0]
    if entry != expected:
        raise ValueError("plan_entry_mismatch")
    if entry.variant not in entry.run_id:
        raise ValueError("run_id_missing_variant")
    exp_root = Path(exp_root)
    run_dir = run_dir_for(entry, exp_root, batch_id)
    if run_dir != _run_artifact_paths(entry, exp_root, batch_id).run_dir:
        raise ValueError("run_dir_mismatch")
    if run_dir.exists():
        raise FileExistsError(f"run_exists_no_overwrite: {run_dir}")

    builder = policy_builder or _default_policy_builder()
    policy_config = builder(entry.variant, enable_f6_online_llm=False)

    resolved_pricing = (
        Path(pricing_path)
        if pricing_path is not None
        else exp_root / "registry" / "pricing" / "pricing_v1.json"
    )
    runner_fn = runner or _default_runner()
    kwargs = {
        "exp_root": exp_root,
        "batch_id": batch_id,
        "task_id": entry.task_id,
        "host": DSH_HOST,
        "arm": entry.arm,
        "repeat_idx": entry.repeat_idx,
        "run_id": entry.run_id,
        "w0_dir": task_w0_dir(exp_root, entry.task_id),
        "pricing_path": resolved_pricing,
        "model": DSH_MODEL,
        "executable_path": NODE_EXE,
        "dsh_entry_js": PINNED_DSH_ENTRY_JS,
        "verify_binary": True,
        "timeout_s": None,
        "use_live_semantic": True,
        "enable_f6_online_llm": False,
        "policy_config": policy_config,
    }
    try:
        return runner_fn(**kwargs)
    except Exception:
        # Failed runs are preserved in place for audit; never delete or retry here.
        raise


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 2.5 Dev-25 DSH single-run planner/executor"
    )
    parser.add_argument("--wave", type=int, default=3)
    parser.add_argument(
        "--w1-core18",
        action="store_true",
        help="select the W1 Core-18 hemostasis gate (equivalent to --wave 4)",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--task")
    parser.add_argument("--variant")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.w1_core18:
        args.wave = W1_WAVE
    try:
        if not args.execute:
            if args.wave == W1_WAVE:
                variants = (args.variant,) if args.variant else W1_VARIANTS
                entries = [
                    entry
                    for variant in variants
                    for entry in plan_w1_core18(variant)
                ]
            elif args.wave == V3_WAVE:
                variants = (args.variant,) if args.variant else V3_VARIANTS
                entries = [
                    entry
                    for variant in variants
                    for entry in plan_v3_dsh_dev(variant)
                ]
            else:
                entries = list(build_plan(args.wave))
            for entry in entries:
                print(json.dumps(entry.to_dict(), ensure_ascii=False, sort_keys=True))
            return 0
        if not args.task or not args.variant:
            parser.error("--execute requires --task and --variant")
        if args.wave == W1_WAVE:
            entry = plan_w1_core18(args.variant, task=args.task)[0]
            result = execute_w1_plan(entry)
        elif args.wave == V3_WAVE:
            entry = plan_v3_dsh_dev(args.variant, task=args.task)[0]
            result = execute_v3_plan(entry)
        else:
            entry = plan_for(args.wave, args.task, args.variant)
            result = execute_plan(entry)
        print(
            json.dumps(
                {
                    "run_id": entry.run_id,
                    "task_id": entry.task_id,
                    "variant": entry.variant,
                    "result_type": type(result).__name__,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 0
    except ValueError as exc:
        parser.error(str(exc))
        raise  # unreachable


__all__ = [
    "CORE18_DEV25_INDICES",
    "DEFAULT_BATCH_ID",
    "DEFAULT_EXP_ROOT",
    "DSH_DEV12_INDICES",
    "DSH_HOST",
    "DSH_MODEL",
    "NODE_EXE",
    "PINNED_DSH_ENTRY_JS",
    "Stage25RunPlan",
    "TASK_ROOT_NAMES",
    "V3_BATCH_ID",
    "V3_VARIANTS",
    "V3_WAVE",
    "VARIANTS",
    "W1_BATCH_ID",
    "W1_VARIANTS",
    "W1_WAVE",
    "WAVE2_TASK_INDICES",
    "WAVE2_VARIANT",
    "WAVES",
    "arm_for_variant",
    "build_plan",
    "execute_plan",
    "execute_v3_plan",
    "execute_w1_plan",
    "load_dev25_specs",
    "main",
    "plan_for",
    "plan_v3_dsh_dev",
    "plan_w1_core18",
    "resolve_task_id",
    "run_dir_for",
    "run_id_for",
    "task_w0_dir",
]


if __name__ == "__main__":
    raise SystemExit(main())
