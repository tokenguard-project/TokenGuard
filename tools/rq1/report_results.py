"""RQ1 result assembly: feedback links to final labels, kappa, per-trace matrices, batch combine.

Subcommands (plan 10.15 section 8.4):

``annotations``  Write feedback_materials.jsonl and blank author link templates for a
                 batch; once author_a/author_b/resolved links exist, check them against
                 the unit map, expand resolved links to final.jsonl (every row
                 label_status=author_Y or model_Y) and write annotation_agreement.json.
``summarize``    Per-trace four-cell counts (tool/model/total), main and unit-kind
                 tables, redundancy types, FP/FN summaries for one replay run.
``combine``      Sum per_trace rows of the selected active runs and recompute metrics.

Main formulas come from src.engine.evaluation.score; this tool only groups and joins.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.engine.evaluation.score import score_predictions  # noqa: E402

KINDS = ("tool", "model")
CELLS = ("tp", "fp", "fn", "tn")
EXCLUSION_HEADING = "## 排除的单位"
EXCLUSION_REASONS = ("no_request", "edit_without_content", "no_call_event")
NOT_IN_BATCH = "不在本批"


# -- io -------------------------------------------------------------------------------


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[Mapping[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# -- metrics --------------------------------------------------------------------------


def metrics(cells: Mapping[str, int]) -> dict[str, float | None]:
    tp, fp, fn = cells["tp"], cells["fp"], cells["fn"]
    return {
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def kappa(cells: Mapping[str, int]) -> dict[str, Any]:
    """Cohen's kappa over unit membership; n10 = in A only, n01 = in B only."""

    n00, n01, n10, n11 = (cells[key] for key in ("n00", "n01", "n10", "n11"))
    total = n00 + n01 + n10 + n11
    if not total:
        return {**cells, "N": 0, "Po": None, "Pe": None, "kappa": None}
    po = (n00 + n11) / total
    pe = ((n10 + n11) / total) * ((n01 + n11) / total) + ((n00 + n01) / total) * ((n00 + n10) / total)
    return {**cells, "N": total, "Po": po, "Pe": pe, "kappa": None if pe == 1 else (po - pe) / (1 - pe)}


# -- annotations ------------------------------------------------------------------------


def _feedback_position(ref: str | None) -> int | None:
    match = re.search(r"\d+", re.sub(r"#\d+", "", ref or ""))
    return int(match[0]) if match else None


def _feedback_text(events_by_trace: Mapping[str, list[dict[str, Any]]], trace_id: str, ref: str) -> str | None:
    index = _feedback_position(ref)
    if index is None:
        return None
    for event in events_by_trace.get(trace_id, ()):
        source = event.get("source_ref") or {}
        position = source.get("record_index", source.get("turn_index", source.get("message_index")))
        if position == index and event.get("kind") == "message":
            return event.get("content")
    return None


def feedback_materials(
    units: list[dict[str, Any]], screening: list[dict[str, Any]], events: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """One row per negative feedback of the batch's traces, from the selection screening."""

    traces = {unit["trace_id"] for unit in units}
    events_by_trace: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        if event.get("trace_id") in traces:
            events_by_trace[event["trace_id"]].append(event)
    rows = []
    for record in screening:
        if record.get("trace_id") not in traces:
            continue
        final = record.get("final") or {}
        for position, feedback in enumerate(final.get("feedbacks") or ()):
            ref = feedback.get("feedback_ref")
            rows.append(
                {
                    "trace_id": record["trace_id"],
                    "feedback_id": f"{record['trace_id']}#f{position:03d}",
                    "feedback_ref": ref,
                    "source": record.get("source"),
                    "text": _feedback_text(events_by_trace, record["trace_id"], ref),
                    "screening_related": feedback.get("related"),
                    "screening_reason": feedback.get("reason"),
                }
            )
    return rows


def link_template(materials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "trace_id": row["trace_id"],
            "feedback_id": row["feedback_id"],
            "feedback_ref": row["feedback_ref"],
            "related": None,
            "call_ids": [],
            "message_ids": [],
            "status": "pending",
            "note": "",
        }
        for row in materials
    ]


def _link_units(rows: list[dict[str, Any]], units: Mapping[str, dict[str, Any]], *, name: str) -> dict[str, set[str]]:
    """Units pointed to per feedback; validates IDs, kinds and statuses."""

    pointed: dict[str, set[str]] = {}
    for row in rows:
        feedback_id = row["feedback_id"]
        location = f"{name}:{row['_line']}"
        if not isinstance(row.get("related"), bool):
            raise ValueError(f"{location}: feedback {feedback_id!r} related must be boolean")
        if feedback_id in pointed:
            raise ValueError(f"{name}: feedback {feedback_id!r} appears twice")
        status = row.get("status")
        if status not in {"complete", "unresolved", "pending"}:
            raise ValueError(f"{name}: feedback {feedback_id!r} has status {status!r}")
        targets: set[str] = set()
        for field, kind in (("call_ids", "tool"), ("message_ids", "model")):
            for unit_id in row.get(field) or ():
                unit = units.get(unit_id)
                if unit is None:
                    raise ValueError(f"{name}: {unit_id!r} of {feedback_id!r} is not in U")
                if unit["unit_kind"] != kind or unit["trace_id"] != row["trace_id"]:
                    raise ValueError(f"{name}: {unit_id!r} is not a {kind} unit of {row['trace_id']!r}")
                if row["related"] and status == "complete":
                    targets.add(unit_id)
        if row["related"]:
            if status == "complete" and not targets and not str(row.get("note") or "").strip():
                raise ValueError(f"{name}: related feedback {feedback_id!r} has no unit and no reason")
        pointed[feedback_id] = targets
    return pointed


def run_annotations(
    input_dir: Path, annotations_dir: Path, screening_path: Path | None, out_dir: Path | None = None,
    label_source: str = "author",
) -> dict[str, Any]:
    """Batch-level materials and links live in ``annotations_dir``; a sub-batch input
    uses only its own traces and writes final/agreement files to ``out_dir``."""

    out_dir = out_dir or annotations_dir
    if label_source not in {"author", "model"}:
        raise ValueError("label_source must be author or model")
    names = ("model_pass1_links", "model_pass2_links", "model_final_links") if label_source == "model" else (
        "author_a_links", "author_b_links", "resolved_links")
    # Invalidate earlier results before inspecting edited links, including invalid edits.
    for filename in ("final.jsonl", "annotation_agreement.json", "y_incomplete.jsonl"):
        (out_dir / filename).unlink(missing_ok=True)
    write_json(out_dir / "annotation_manifest.json", {"status": "resolution_incomplete", "label_source": label_source})
    units = read_jsonl(input_dir / "unit_map.jsonl")
    by_id = {unit["call_id"]: unit for unit in units}
    traces = {unit["trace_id"] for unit in units}
    materials_path = annotations_dir / "feedback_materials.jsonl"
    all_materials = read_jsonl(materials_path) if materials_path.exists() else []
    if screening_path is not None:
        fresh = feedback_materials(units, read_jsonl(screening_path), read_jsonl(input_dir / "events.jsonl"))
        existing_ids = {row["feedback_id"] for row in all_materials}
        all_materials.extend(row for row in fresh if row["feedback_id"] not in existing_ids)
        write_jsonl(materials_path, all_materials)
    elif not materials_path.exists() or traces - {row["trace_id"] for row in all_materials}:
        raise ValueError("feedback materials do not cover these traces; pass --screening to verify feedbacks")
    for name in names:
        write_jsonl(annotations_dir / f"{name}.template.jsonl", link_template(all_materials))
    if not (out_dir / "y_template.csv").exists():
        write_csv(
            out_dir / "y_template.csv",
            [
                {
                    "call_id": unit["call_id"],
                    "unit_kind": unit["unit_kind"],
                    "trace_id": unit["trace_id"],
                    "message_id": unit.get("message_id") or (unit["call_id"] if unit["unit_kind"] == "model" else ""),
                    "parent_message_id": unit.get("parent_message_id") or "",
                    "source_ref": json.dumps(unit.get("source_ref") or {}, ensure_ascii=False),
                }
                for unit in units
            ],
            ["call_id", "unit_kind", "trace_id", "message_id", "parent_message_id", "source_ref"],
        )
    materials = [row for row in read_jsonl(materials_path) if row["trace_id"] in traces]
    feedback_ids = {row["feedback_id"] for row in materials}
    manifest: dict[str, Any] = {
        "input": str(input_dir),
        "trace_count": len(traces),
        "unit_count": len(units),
        "feedback_count": len(materials),
        "materials_sha256": sha256(materials_path),
        "label_source": label_source,
        "status": f"awaiting_{label_source}_links",
    }
    paths = {name: annotations_dir / f"{name}.jsonl" for name in names}
    if not all(path.exists() for path in paths.values()):
        manifest["missing"] = sorted(name for name, path in paths.items() if not path.exists())
        write_json(out_dir / "annotation_manifest.json", manifest)
        return manifest
    pointed = {}
    for name, path in paths.items():
        with path.open(encoding="utf-8") as stream:
            rows = [{**json.loads(line), "_line": number} for number, line in enumerate(stream, start=1) if line.strip()]
        rows = [row for row in rows if row["trace_id"] in traces]
        ids = {row["feedback_id"] for row in rows}
        if (label_source == "author" or name == names[2]) and ids != feedback_ids:
            raise ValueError(f"{name}: feedback IDs differ from feedback_materials.jsonl")
        if label_source == "author" or name == names[2]:
            material_traces = {row["feedback_id"]: row["trace_id"] for row in materials}
            if any(row["trace_id"] != material_traces[row["feedback_id"]] for row in rows):
                raise ValueError(f"{name}: feedback trace differs from feedback_materials.jsonl")
        pointed[name] = (_link_units(rows, by_id, name=str(path)), rows)
    statuses = Counter(row["status"] for row in pointed[names[2]][1])
    manifest.update(
        {
            "resolved_status": dict(statuses),
            "files": {name: sha256(path) for name, path in paths.items()},
        }
    )
    if any(row["status"] == "pending" for _, rows in pointed.values() for row in rows):
        manifest["status"] = "resolution_incomplete"
        write_json(out_dir / "annotation_manifest.json", manifest)
        return manifest
    unresolved = [row for row in pointed[names[2]][1] if row["status"] == "unresolved"]
    incomplete_traces = {row["trace_id"] for row in unresolved}
    complete_units = {uid: unit for uid, unit in by_id.items() if unit["trace_id"] not in incomplete_traces}
    write_jsonl(out_dir / "y_incomplete.jsonl", [
        {key: row.get(key) for key in ("trace_id", "feedback_id", "feedback_ref", "note")}
        for row in unresolved
    ])
    manifest.update(
        y_incomplete_trace_count=len(incomplete_traces),
        y_incomplete_unit_count=len(units) - len(complete_units),
        y_incomplete_traces=sorted(incomplete_traces),
    )
    # Agreement: pre-discussion memberships over Y-completed traces.
    in_a = set().union(set(), *pointed[names[0]][0].values())
    in_b = set().union(set(), *pointed[names[1]][0].values())
    cells = Counter()
    for unit_id in complete_units:
        cells[f"n{int(unit_id in in_a)}{int(unit_id in in_b)}"] += 1
    agreement = kappa({key: cells[key] for key in ("n00", "n01", "n10", "n11")})
    per_trace_ab: dict[str, Counter] = defaultdict(Counter)
    for unit_id, unit in complete_units.items():
        per_trace_ab[unit["trace_id"]][f"n{int(unit_id in in_a)}{int(unit_id in in_b)}"] += 1
    write_json(
        out_dir / "annotation_agreement.json",
        {"domain": "U (tool and model units)", "label_source": label_source,
         "judgments": "two independent model readings: pass1, pass2" if label_source == "model" else "two pre-discussion author judgments: author_a, author_b",
         **agreement, "per_trace": {t: dict(c) for t, c in sorted(per_trace_ab.items())}},
    )
    # Final: y = 1 exactly for units in the union of resolved links.
    reference: dict[str, list[str]] = defaultdict(list)
    for row in pointed[names[2]][1]:
        for unit_id in sorted(pointed[names[2]][0][row["feedback_id"]]):
            reference[unit_id].append(f"{names[2]}.jsonl:{row['_line']}")
    final_rows = []
    for unit in complete_units.values():
        positive = unit["call_id"] in reference
        row = {
            "call_id": unit["call_id"],
            "unit_kind": unit["unit_kind"],
            "trace_id": unit["trace_id"],
            "y": int(positive),
            "finalized": True,
            "label_status": f"{label_source}_Y",
            "annotation_ref": ";".join(reference[unit["call_id"]]) if positive else "annotation_manifest.json",
        }
        if unit["unit_kind"] == "model":
            row["message_id"] = unit["call_id"]
        final_rows.append(row)
    write_jsonl(out_dir / "final.jsonl", final_rows)
    manifest["status"] = "final"
    manifest["y_count"] = sum(row["y"] for row in final_rows)
    manifest["final_sha256"] = sha256(out_dir / "final.jsonl")
    write_json(out_dir / "annotation_manifest.json", manifest)
    return manifest


# -- summarize --------------------------------------------------------------------------


def _read_type_mapping(path: Path | None) -> dict[str, dict[str, str]]:
    path = path if path is not None else Path(__file__).with_name("type_mapping.csv")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {row["variant"]: row for row in csv.DictReader(stream)}


def per_trace_rows(
    units: list[dict[str, Any]],
    predictions: Mapping[str, dict[str, Any]],
    labels: Mapping[str, int] | None,
    ab: Mapping[str, Mapping[str, int]] | None,
    meta: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for unit in units:
        trace_id = unit["trace_id"]
        kind = unit["unit_kind"]
        row = rows.setdefault(
            trace_id,
            {
                "trace_id": trace_id,
                "task_id": unit.get("task_id"),
                **meta,
                **{f"{k}_units": 0 for k in KINDS},
                **{f"{k}_y": 0 for k in KINDS},
                **{f"{k}_{c}": 0 for k in KINDS for c in CELLS},
                **{f"{k}_detected": 0 for k in KINDS},
                **{f"{k}_cannot_decide": 0 for k in KINDS},
            },
        )
        prediction = predictions[unit["call_id"]]
        detected = prediction["verdict"] == "REDUNDANT"
        row[f"{kind}_units"] += 1
        row[f"{kind}_detected"] += detected
        row[f"{kind}_cannot_decide"] += prediction["verdict"] == "CANNOT_DECIDE"
        if labels is not None:
            truth = labels[unit["call_id"]]
            row[f"{kind}_y"] += truth
            cell = ("tp" if detected else "fn") if truth else ("fp" if detected else "tn")
            row[f"{kind}_{cell}"] += 1
    for trace_id, row in rows.items():
        for cell in CELLS:
            row[cell] = row[f"tool_{cell}"] + row[f"model_{cell}"]
        cells = ab.get(trace_id, {}) if ab else {}
        for key in ("n00", "n01", "n10", "n11"):
            row[f"ab_{key}"] = cells.get(key, 0) if ab else None
    return [rows[trace_id] for trace_id in sorted(rows)]


PER_TRACE_FIELDS = [
    "trace_id", "task_id", "batch_id", "run_dir", "input_fingerprint", "run_fingerprint", "code_commit",
    "annotation_sha256", "label_status",
    *[f"{k}_units" for k in KINDS], *[f"{k}_y" for k in KINDS],
    *[f"{k}_{c}" for k in KINDS for c in CELLS], *CELLS,
    *[f"{k}_detected" for k in KINDS], *[f"{k}_cannot_decide" for k in KINDS],
    "ab_n00", "ab_n01", "ab_n10", "ab_n11",
]


def totals(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    summed = {key: sum(int(row.get(key) or 0) for row in rows) for key in PER_TRACE_FIELDS[9:-4]}
    by_kind = {}
    for kind in KINDS:
        cells = {cell: summed[f"{kind}_{cell}"] for cell in CELLS}
        by_kind[kind] = {"units": summed[f"{kind}_units"], "y": summed[f"{kind}_y"], **cells, **metrics(cells)}
    cells = {cell: summed[cell] for cell in CELLS}
    return {
        "trace_count": len(rows),
        "units": summed["tool_units"] + summed["model_units"],
        "y": summed["tool_y"] + summed["model_y"],
        **cells,
        **metrics(cells),
        "cannot_decide": summed["tool_cannot_decide"] + summed["model_cannot_decide"],
        "by_unit_kind": by_kind,
    }


def check_closure(summary: Mapping[str, Any]) -> None:
    cells = sum(summary[cell] for cell in CELLS)
    if cells and cells != summary["units"]:
        raise ValueError(f"matrix total {cells} differs from |U| {summary['units']}")
    for cell in CELLS:
        parts = sum(summary["by_unit_kind"][kind][cell] for kind in KINDS)
        if parts != summary[cell]:
            raise ValueError(f"{cell}: tool+model {parts} differs from total {summary[cell]}")
    if cells and summary["tp"] + summary["fn"] != summary["y"]:
        raise ValueError("TP+FN differs from |Y|")


def _fmt(value: float | None) -> str:
    return "N/A" if value is None else f"{value * 100:.2f}%"


Y_INCOMPLETE_FIELDS = ["trace_id", "tool_units", "model_units", "tool_detected", "model_detected", "feedback_ids"]


def _incomplete_notice(rows: list[Mapping[str, Any]]) -> str:
    if not rows:
        return ""
    units = sum(int(row[f"{kind}_units"]) for row in rows for kind in KINDS)
    return f"Y 未完成、未计入的轨迹：{len(rows)} 条，{units} 个单位（名单见 y_incomplete_traces.csv）\n"


def read_excluded_units(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is not None and "call_id" not in reader.fieldnames:
            raise ValueError(f"{path}: exclusion CSV needs a call_id column")
        excluded: dict[str, str] = {}
        for row in reader:
            call_id = str(row.get("call_id") or "").strip()
            if call_id:
                excluded.setdefault(call_id, str(row.get("reason") or "").strip())
    return excluded


def _exclusion_reason_order(reason: str) -> tuple[int, str]:
    if reason in EXCLUSION_REASONS:
        return (0, str(EXCLUSION_REASONS.index(reason)))
    if reason == NOT_IN_BATCH:
        return (2, "")
    return (1, reason)


def exclusion_summary(
    excluded: Mapping[str, str],
    units: list[dict[str, Any]],
    predictions: Mapping[str, Mapping[str, Any]],
    labels: Mapping[str, int] | None,
) -> list[dict[str, Any]]:
    by_id = {unit["call_id"]: unit for unit in units}
    reasons: dict[str, dict[str, Any]] = {}
    missing = 0
    for call_id, reason in excluded.items():
        if call_id not in by_id:
            missing += 1
            continue
        reason = reason or "未标注"
        row = reasons.setdefault(
            reason, {"reason": reason, "units": 0, "y": 0, "tool_redundant": 0}
        )
        row["units"] += 1
        if labels is not None and labels.get(call_id) == 1:
            row["y"] += 1
        if predictions[call_id]["verdict"] == "REDUNDANT":
            row["tool_redundant"] += 1
    rows = sorted(reasons.values(), key=lambda row: _exclusion_reason_order(row["reason"]))
    if missing:
        rows.append({"reason": NOT_IN_BATCH, "units": missing, "y": 0, "tool_redundant": 0})
    return rows


def exclusion_markdown(rows: Iterable[Mapping[str, Any]]) -> str:
    lines = [
        "",
        EXCLUSION_HEADING,
        "",
        "| 原因 | 单位 | Y=1 | 工具判冗余 |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        reason = str(row["reason"]).replace("|", "/").replace("\n", " ")
        lines.append(f"| {reason} | {row['units']} | {row['y']} | {row['tool_redundant']} |")
    return "\n".join(lines) + "\n"


def parse_exclusion_section(text: str) -> dict[str, dict[str, int]] | None:
    lines = text.splitlines()
    if EXCLUSION_HEADING not in lines:
        return None
    start = lines.index(EXCLUSION_HEADING)
    rows: dict[str, dict[str, int]] = {}
    for line in lines[start + 1:]:
        stripped = line.strip()
        if stripped.startswith("## "):
            break
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) != 4:
            continue
        try:
            units, y, redundant = int(cells[1]), int(cells[2]), int(cells[3])
        except ValueError:
            continue
        rows[cells[0]] = {"units": units, "y": y, "tool_redundant": redundant}
    return rows


def sum_exclusion_sections(sections: Iterable[Mapping[str, Mapping[str, int]]]) -> list[dict[str, Any]]:
    totals: dict[str, dict[str, Any]] = {}
    for section in sections:
        for reason, counts in section.items():
            # Each part counts the listed units of the other parts here; a sum would mean nothing.
            if reason == NOT_IN_BATCH:
                continue
            row = totals.setdefault(
                reason, {"reason": reason, "units": 0, "y": 0, "tool_redundant": 0}
            )
            row["units"] += int(counts.get("units") or 0)
            row["y"] += int(counts.get("y") or 0)
            row["tool_redundant"] += int(counts.get("tool_redundant") or 0)
    return sorted(totals.values(), key=lambda row: _exclusion_reason_order(row["reason"]))


def main_table_markdown(summary: Mapping[str, Any], scope: str) -> str:
    lines = [
        f"# RQ1 主表（{scope}）",
        "",
        "| 组 | 轨迹 | 单位 | Y | TP | FP | FN | TN | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| 完整工具 | {summary['trace_count']} | {summary['units']} | {summary['y']} | {summary['tp']} | {summary['fp']} | "
        f"{summary['fn']} | {summary['tn']} | {_fmt(summary['precision'])} | {_fmt(summary['recall'])} | {_fmt(summary['f1'])} |",
        "",
        "| 单位类型 | 单位 | Y | TP | FP | FN | TN | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for kind in KINDS:
        part = summary["by_unit_kind"][kind]
        lines.append(
            f"| {kind} | {part['units']} | {part['y']} | {part['tp']} | {part['fp']} | {part['fn']} | {part['tn']} | "
            f"{_fmt(part['precision'])} | {_fmt(part['recall'])} | {_fmt(part['f1'])} |"
        )
    lines += ["", f"弃权（CANNOT_DECIDE，计未检出）：{summary['cannot_decide']}", ""]
    return "\n".join(lines)


def write_tables(out: Path, rows: list[dict[str, Any]], scope: str) -> dict[str, Any]:
    summary = totals(rows)
    check_closure(summary)
    write_csv(out / "per_trace.csv", rows, PER_TRACE_FIELDS)
    main_fields = ["scope", "trace_count", "units", "y", *CELLS, "precision", "recall", "f1", "cannot_decide"]
    write_csv(out / "rq1_main.csv", [{"scope": scope, **summary}], main_fields)
    (out / "rq1_main.md").write_text(main_table_markdown(summary, scope), encoding="utf-8")
    write_csv(
        out / "rq1_by_unit_kind.csv",
        [{"unit_kind": kind, **summary["by_unit_kind"][kind]} for kind in KINDS],
        ["unit_kind", "units", "y", *CELLS, "precision", "recall", "f1"],
    )
    return summary


def run_summarize(
    input_dir: Path,
    run_dir: Path,
    annotations_dir: Path,
    review_dir: Path | None,
    type_mapping: Path | None,
    out: Path,
    batch_id: str,
    exclude_units: Path | None = None,
) -> dict[str, Any]:
    all_units = read_jsonl(input_dir / "unit_map.jsonl")
    predictions = {row["call_id"]: row for row in read_jsonl(run_dir / "predictions.jsonl")}
    if set(predictions) != {unit["call_id"] for unit in all_units}:
        raise ValueError("predictions do not cover exactly the unit map")
    excluded = read_excluded_units(exclude_units) if exclude_units is not None else {}
    excluded_ids = {call_id for call_id in excluded if call_id in predictions}
    units = [unit for unit in all_units if unit["call_id"] not in excluded_ids]
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    final_path = annotations_dir / "final.jsonl"
    labels = None
    all_labels = None
    annotation_sha = None
    label_status = "no_Y"
    annotation_manifest_path = annotations_dir / "annotation_manifest.json"
    annotation_manifest = json.loads(annotation_manifest_path.read_text(encoding="utf-8")) if annotation_manifest_path.exists() else {}
    incomplete_rows = []
    if (final_path.exists() and annotation_manifest.get("status") == "final"
            and annotation_manifest.get("final_sha256") == sha256(final_path)):
        final = read_jsonl(final_path)
        traces = {unit["trace_id"] for unit in all_units}
        incomplete_traces = traces - {row["trace_id"] for row in final}
        if incomplete_traces != set(annotation_manifest.get("y_incomplete_traces", [])):
            raise ValueError("final traces disagree with annotation_manifest y_incomplete_traces")
        incomplete_units = [
            unit for unit in units if unit["trace_id"] in incomplete_traces
        ]
        incomplete_rows = per_trace_rows(incomplete_units, predictions, None, None, {})
        feedback_ids: dict[str, list[str]] = defaultdict(list)
        incomplete_path = annotations_dir / "y_incomplete.jsonl"
        for row in read_jsonl(incomplete_path) if incomplete_path.exists() else []:
            feedback_ids[row["trace_id"]].append(row["feedback_id"])
        for row in incomplete_rows:
            row["feedback_ids"] = ";".join(feedback_ids[row["trace_id"]])
        units = [unit for unit in units if unit["trace_id"] not in incomplete_traces]
        statuses = {row.get("label_status") for row in final}
        label_status = statuses.pop() if len(statuses) == 1 else "mixed"
        if not final:
            label_status = f"{annotation_manifest.get('label_source', 'author')}_Y"
        all_labels = {row["call_id"]: int(row["y"]) for row in final}
        final = [row for row in final if row["call_id"] not in excluded_ids]
        labels = {row["call_id"]: int(row["y"]) for row in final}
        annotation_sha = sha256(final_path)
        report = score_predictions(units, [predictions[unit["call_id"]] for unit in units], final)
    agreement_path = annotations_dir / "annotation_agreement.json"
    ab = json.loads(agreement_path.read_text(encoding="utf-8"))["per_trace"] if agreement_path.exists() else None
    meta = {
        "batch_id": batch_id,
        "run_dir": str(run_dir),
        "input_fingerprint": manifest.get("input_fingerprint"),
        "run_fingerprint": manifest.get("run_fingerprint"),
        "code_commit": (manifest.get("code") or {}).get("commit"),
        "annotation_sha256": annotation_sha,
        "label_status": label_status,
    }
    rows = per_trace_rows(units, predictions, labels, ab, meta)
    scope = f"{batch_id}，{'阶段性：Y 未完成' if labels is None else '首批' if batch_id.startswith('current') else batch_id}"
    if label_status == "model_Y":
        scope += "；Y 由模型标注"
    summary = write_tables(out, rows, scope)
    notice = _incomplete_notice(incomplete_rows)
    if labels is not None:
        write_csv(out / "y_incomplete_traces.csv", incomplete_rows, Y_INCOMPLETE_FIELDS)
    else:
        (out / "y_incomplete_traces.csv").unlink(missing_ok=True)
    main_text = main_table_markdown(summary, scope) + notice
    if exclude_units is not None:
        main_text += exclusion_markdown(
            exclusion_summary(excluded, all_units, predictions, all_labels)
        )
    (out / "rq1_main.md").write_text(main_text, encoding="utf-8")
    if labels is not None and {cell: report["matrix"][cell] for cell in CELLS} != {cell: summary[cell] for cell in CELLS}:
        raise ValueError("per-trace sums disagree with score_predictions")
    # Merged variants count units (TP+FP); contributing hit kinds count separately.
    mapping = _read_type_mapping(type_mapping)
    type_rows: dict[str, dict[str, Any]] = {}
    kind_counts: dict[str, Counter] = defaultdict(Counter)
    unmapped_ids: dict[str, list[str]] = defaultdict(list)
    for unit in units:
        prediction = predictions[unit["call_id"]]
        if prediction["verdict"] != "REDUNDANT":
            continue
        variant = str(prediction.get("variant") or "").strip()
        mapped = mapping.get(variant, {})
        row = type_rows.setdefault(
            variant,
            {"variant": variant, "category": mapped.get("category", "未映射"),
             "variant_name": mapped.get("variant_name", "未映射"), "tool": 0, "model": 0},
        )
        row[unit["unit_kind"]] += 1
        kind_counts[variant].update({hit["kind"] for hit in prediction.get("hits") or () if hit.get("kind")})
        if not mapped:
            unmapped_ids[variant].append(unit["call_id"])
    type_list = sorted(type_rows.values(), key=lambda row: (not bool(row["variant"]), row["variant"]))
    for row in type_list:
        row["total"] = row["tool"] + row["model"]
        row["kind_counts"] = json.dumps(dict(sorted(kind_counts[row["variant"]].items())), ensure_ascii=False)
        row["unmapped_unit_ids"] = ";".join(sorted(unmapped_ids[row["variant"]]))
    write_csv(out / "redundancy_types.csv", type_list,
              ["variant", "category", "variant_name", "tool", "model", "total", "kind_counts", "unmapped_unit_ids"])
    if sum(row["total"] for row in type_list) != sum(r["tool_detected"] + r["model_detected"] for r in rows):
        raise ValueError("type counts do not add up to detections")
    # FP review outcome counts and FN clues.
    fp_resolved = review_dir / "fp_resolved.jsonl" if review_dir else None
    fp_total = summary["fp"] if labels is not None else None
    review_rows = read_jsonl(fp_resolved) if fp_resolved and fp_resolved.exists() else []
    if excluded_ids:
        remaining_traces = {unit["trace_id"] for unit in units}
        review_rows = [
            row for row in review_rows
            if row.get("call_id") not in excluded_ids
            and (row.get("call_id") or row.get("trace_id") in remaining_traces)
        ]
    if labels is not None and incomplete_rows:
        complete_ids = {unit["call_id"] for unit in units}
        complete_traces = {unit["trace_id"] for unit in units}
        review_rows = [row for row in review_rows if row.get("call_id") in complete_ids or row.get("trace_id") in complete_traces]
    fp_counts = Counter(row.get("outcome") for row in review_rows)
    write_csv(
        out / "fp_summary.csv",
        [{"fp": fp_total, "redundant": fp_counts.get("redundant", 0), "not_redundant": fp_counts.get("not_redundant", 0),
          "unresolved": (fp_total or 0) - fp_counts.get("redundant", 0) - fp_counts.get("not_redundant", 0)}],
        ["fp", "redundant", "not_redundant", "unresolved"],
    )
    fn_lines = ["# FN 自动线索", ""]
    if labels is None:
        fn_lines.append("Y 未完成，尚无 FN。")
    else:
        reasons = Counter(
            str(predictions[row["call_id"]].get("error_reason") or "未检出（有效阴性判定）")
            for row in report["fn_review"]
        )
        fn_lines += [f"FN 合计 {summary['fn']}；按自动线索：", ""] + [f"- {k}: {v}" for k, v in reasons.most_common()]
        fn_lines += ["", "作者归纳另附，范围在 FN 数量确定后决定。"]
    (out / "fn_summary.md").write_text("\n".join(fn_lines) + "\n", encoding="utf-8")
    if agreement_path.exists():
        (out / "annotation_agreement.json").write_text(agreement_path.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        (out / "annotation_agreement.json").unlink(missing_ok=True)
    results = [
        main_text,
        "## 冗余类型（全部检出，含 TP 与 FP）",
        "",
        "| 类别 | 变体 | 变体名称 | 工具 | 模型 | 单位合计 | kind 贡献（不计入单位合计） | 未映射单位 |",
        "|---|---|---|---:|---:|---:|---|---|",
        *[
            f"| {r['category']} | {r['variant']} | {r['variant_name']} | {r['tool']} | {r['model']} | {r['total']} | "
            + "; ".join(f"{kind}: {count}" for kind, count in sorted(kind_counts[r['variant']].items()))
            + f" | {r['unmapped_unit_ids']} |"
            for r in type_list
        ],
        "",
        f"运行：{run_dir}（{meta['code_commit']}，输入指纹 {meta['input_fingerprint']}）",
        "",
    ]
    (out / "rq1_results.md").write_text("\n".join(results), encoding="utf-8")
    return summary


# -- combine ----------------------------------------------------------------------------


def run_combine(active_runs: Path, selection: Path, out: Path) -> dict[str, Any]:
    with selection.open(encoding="utf-8-sig", newline="") as stream:
        selected = {row["trace_id"] for row in csv.DictReader(stream)}
    with active_runs.open(encoding="utf-8-sig", newline="") as stream:
        active = list(csv.DictReader(stream))
    chosen: dict[str, dict[str, Any]] = {}
    per_trace_cache: dict[str, dict[str, dict[str, Any]]] = {}
    incomplete_cache: dict[str, dict[str, dict[str, Any]]] = {}
    exclusion_cache: dict[str, dict[str, dict[str, int]] | None] = {}
    incomplete: dict[str, dict[str, Any]] = {}
    for row in active:
        if row["trace_id"] not in selected:
            continue
        if row["trace_id"] in chosen or row["trace_id"] in incomplete:
            raise ValueError(f"trace {row['trace_id']!r} has more than one active run")
        if row.get("status") != "complete":
            raise ValueError(f"trace {row['trace_id']!r} run is not complete")
        results_dir = row["results_dir"]
        if results_dir not in per_trace_cache:
            with (Path(results_dir) / "per_trace.csv").open(encoding="utf-8", newline="") as stream:
                per_trace_cache[results_dir] = {r["trace_id"]: r for r in csv.DictReader(stream)}
            incomplete_path = Path(results_dir) / "y_incomplete_traces.csv"
            incomplete_cache[results_dir] = {}
            if incomplete_path.exists():
                with incomplete_path.open(encoding="utf-8", newline="") as stream:
                    incomplete_cache[results_dir] = {r["trace_id"]: r for r in csv.DictReader(stream)}
            main_path = Path(results_dir) / "rq1_main.md"
            exclusion_cache[results_dir] = (
                parse_exclusion_section(main_path.read_text(encoding="utf-8")) if main_path.exists() else None
            )
        trace_row = per_trace_cache[results_dir].get(row["trace_id"])
        incomplete_row = incomplete_cache[results_dir].get(row["trace_id"])
        if trace_row is not None and incomplete_row is not None:
            raise ValueError(f"trace {row['trace_id']!r} is in both per_trace and y_incomplete_traces")
        if incomplete_row is not None:
            incomplete[row["trace_id"]] = incomplete_row
            continue
        if trace_row is None:
            raise ValueError(f"trace {row['trace_id']!r} is missing from {results_dir}")
        if trace_row["label_status"] not in {"author_Y", "model_Y"}:
            raise ValueError(f"trace {row['trace_id']!r} has no final author/model Y")
        chosen[row["trace_id"]] = trace_row
    missing = sorted(selected - set(chosen) - set(incomplete))
    if missing:
        raise ValueError(f"{len(missing)} selected traces have no active result, e.g. {missing[:3]}")
    rows = [chosen[trace_id] for trace_id in sorted(chosen)]
    sources = {row["label_status"] for row in rows}
    if len(sources) > 1:
        raise ValueError("selected traces have mixed label sources")
    scope = "最终名单" + ("；Y 由模型标注" if sources == {"model_Y"} else "")
    summary = write_tables(out, rows, scope)
    incomplete_rows = [incomplete[trace_id] for trace_id in sorted(incomplete)]
    write_csv(out / "y_incomplete_traces.csv", incomplete_rows, Y_INCOMPLETE_FIELDS)
    main_text = main_table_markdown(summary, scope) + _incomplete_notice(incomplete_rows)
    sections = [section for section in exclusion_cache.values() if section is not None]
    if sections:
        main_text += exclusion_markdown(sum_exclusion_sections(sections))
    (out / "rq1_main.md").write_text(main_text, encoding="utf-8")
    cells = {key: sum(int(row[f"ab_{key}"] or 0) for row in rows) for key in ("n00", "n01", "n10", "n11")}
    label_source = "model" if sources == {"model_Y"} else "author"
    write_json(out / "annotation_agreement.json", {
        "domain": "U (tool and model units)", "label_source": label_source,
        "judgments": "two independent model readings: pass1, pass2" if label_source == "model" else "two pre-discussion author judgments: author_a, author_b",
        **kappa(cells),
    })
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="report_results.py")
    commands = parser.add_subparsers(dest="command", required=True)
    annotations = commands.add_parser("annotations")
    annotations.add_argument("--input", required=True, type=Path)
    annotations.add_argument("--annotations-dir", required=True, type=Path)
    annotations.add_argument("--screening", type=Path)
    annotations.add_argument("--out", type=Path)
    annotations.add_argument("--label-source", choices=("author", "model"), default="author")
    summarize = commands.add_parser("summarize")
    summarize.add_argument("--input", required=True, type=Path)
    summarize.add_argument("--run", required=True, type=Path)
    summarize.add_argument("--annotations-dir", required=True, type=Path)
    summarize.add_argument("--review-dir", type=Path)
    summarize.add_argument("--type-mapping", type=Path)
    summarize.add_argument("--batch-id", required=True)
    summarize.add_argument("--out", required=True, type=Path)
    summarize.add_argument("--exclude-units", type=Path)
    combine = commands.add_parser("combine")
    combine.add_argument("--active-runs", required=True, type=Path)
    combine.add_argument("--selection", required=True, type=Path)
    combine.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "annotations":
        result = run_annotations(args.input, args.annotations_dir, args.screening, args.out, args.label_source)
    elif args.command == "summarize":
        result = run_summarize(
            args.input, args.run, args.annotations_dir, args.review_dir, args.type_mapping,
            args.out, args.batch_id, args.exclude_units,
        )
    else:
        result = run_combine(args.active_runs, args.selection, args.out)
    print(json.dumps({k: v for k, v in result.items() if k != "by_unit_kind"}, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
