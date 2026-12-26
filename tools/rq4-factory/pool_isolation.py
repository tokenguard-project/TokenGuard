"""Connected-component pool isolation, 302/173 accounting, P-5 stratified ordering, and P-10 J9 firewall."""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import manifest_schema

RQ5_HOLDOUT_GROUPS: Final[frozenset[str]] = frozenset(
    {"G373", "G377", "G290", "G081", "G205", "G079", "G274", "G299"}
)
RQ5_BACKUP_IDS: Final[frozenset[int]] = frozenset({242})
DEV6_GROUPS: Final[frozenset[str]] = frozenset(
    {"G001", "G154", "G254", "G260", "G421", "G463"}
)
CANARY_FORMAL_IDS: Final[tuple[int, ...]] = (17, 294, 226, 421, 1)
CANARY_RESERVE_IDS: Final[tuple[int, ...]] = (97, 146, 187)

_REPO_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9_.-]+/[a-z0-9_.-]+$")
_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[；;,\s]+")
_NEAR_R_RE: Final[re.Pattern[str]] = re.compile(r"#(\d+)")


class IsolationError(RuntimeError):
    """Raised when split isolation, #479/G470 collision, or extension bridge checks fail."""

    def __init__(self, report: IsolationAuditReport) -> None:
        self.report = report
        super().__init__(report.summary)


@dataclass(frozen=True)
class IsolationAuditReport:
    """Machine-verifiable isolation audit result."""

    passed: bool
    summary: str
    canary_outside_pilot_dev: tuple[int, ...]
    pilot_dev_eval_cc_overlap: tuple[int, ...]
    rq5_eval_cc_overlap: tuple[int, ...]
    rq5_pilot_dev_cc_overlap: tuple[int, ...]
    g470_members: tuple[int, ...]


@dataclass(frozen=True)
class PoolSplitPlan:
    """Deterministic pool split plan satisfying M-18 (302/173) and P-5 ordering."""

    seed: int
    canary_ids: tuple[int, ...]
    canary_reserve_ids: tuple[int, ...]
    rq5_holdout_ids: tuple[int, ...]
    rq5_backup_ids: tuple[int, ...]
    dev6_all_ids: tuple[int, ...]
    pilot_dev_task_ids: tuple[int, ...]
    pilot_dev_all_ids: tuple[int, ...]
    eval_strict_ids: tuple[int, ...]
    eval_broad_ids: tuple[int, ...]
    eval_rescue_ids: tuple[int, ...]
    eval_union_ids: tuple[int, ...]
    stratified_eval_order: tuple[dict[str, Any], ...]
    counts: dict[str, int]


class _UnionFind:
    def __init__(self, items: Iterable[int]) -> None:
        self.parent: dict[int, int] = {x: x for x in items}

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb


@dataclass
class ComponentGraph:
    """Transitive connected-component graph over funnel records."""

    rows_by_idx: dict[int, dict[str, str]]
    idx_to_root: dict[int, int]
    components: dict[int, tuple[int, ...]]

    @property
    def component_count(self) -> int:
        return len(self.components)

    def component_of(self, idx: int) -> int:
        return self.idx_to_root[idx]

    def component_label(self, idx: int) -> str:
        return f"CC{self.idx_to_root[idx]:03d}"

    def members_of(self, idx: int) -> tuple[int, ...]:
        return self.components[self.idx_to_root[idx]]

    def ccs_for_ids(self, ids: Iterable[int]) -> set[int]:
        return {self.idx_to_root[i] for i in ids if i in self.idx_to_root}


def extract_normalized_repos(text: str | None) -> set[str]:
    """Normalize ``owner/repo`` tokens after stripping ``@L<line>`` and ``.git``."""
    if not text:
        return set()
    repos: set[str] = set()
    for raw_part in _SPLIT_RE.split(text.strip()):
        part = raw_part.split("@", 1)[0].strip().lower()
        part = re.sub(r"^https?://github\.com/", "", part)
        part = part.rstrip("/")
        part = re.sub(r"\.git$", "", part)
        if _REPO_TOKEN_RE.fullmatch(part):
            repos.add(part)
    return repos


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_components_from_rows(rows: Sequence[Mapping[str, str]]) -> ComponentGraph:
    """Build 9-field transitive Union-Find components from funnel rows."""
    rows_by_idx: dict[int, dict[str, str]] = {}
    by_trace: dict[str, int] = {}
    for row in rows:
        idx = int(row["idx"])
        clean = {k: (v or "") for k, v in row.items()}
        rows_by_idx[idx] = clean
        tid = clean.get("trace_id", "").strip()
        if tid:
            by_trace[tid] = idx

    uf = _UnionFind(rows_by_idx.keys())
    buckets: dict[tuple[str, str], list[int]] = defaultdict(list)

    for idx, row in rows_by_idx.items():
        if row.get("split_group", "").strip():
            buckets[("sg", row["split_group"].strip())].append(idx)
        if row.get("group_source", "").strip():
            buckets[("gs", row["group_source"].strip().lower())].append(idx)
        for repo_field in ("source_repo", "R_github", "git_remote_or_clone"):
            for repo in extract_normalized_repos(row.get(repo_field, "")):
                buckets[("repo", repo)].append(idx)
        if row.get("R_norm_sha256", "").strip():
            buckets[("rhash", row["R_norm_sha256"].strip())].append(idx)
        if row.get("R_group", "").strip():
            buckets[("rgrp", row["R_group"].strip())].append(idx)

        parent_tid = row.get("parent_trace_id", "").strip()
        if parent_tid and parent_tid in by_trace:
            uf.union(idx, by_trace[parent_tid])
        near_r = row.get("near_R", "").strip()
        if near_r:
            for match in _NEAR_R_RE.findall(near_r):
                other = int(match)
                if other in rows_by_idx:
                    uf.union(idx, other)

    for members in buckets.values():
        if len(members) > 1:
            base = members[0]
            for member in members[1:]:
                uf.union(base, member)

    comps_mut: dict[int, list[int]] = defaultdict(list)
    idx_to_root: dict[int, int] = {}
    for idx in sorted(rows_by_idx.keys()):
        root = uf.find(idx)
        idx_to_root[idx] = root
        comps_mut[root].append(idx)

    components = {root: tuple(members) for root, members in sorted(comps_mut.items())}
    return ComponentGraph(
        rows_by_idx=rows_by_idx,
        idx_to_root=idx_to_root,
        components=components,
    )


def build_connected_components(funnel_tsv: Path) -> ComponentGraph:
    """Load the 498-ID funnel TSV and compute transitive connected components."""
    return build_components_from_rows(_read_tsv(funnel_tsv))


def _ids_for_split_groups(graph: ComponentGraph, groups: set[str] | frozenset[str]) -> set[int]:
    seeds = [
        idx
        for idx, row in graph.rows_by_idx.items()
        if row.get("split_group", "").strip() in groups
    ]
    ccs = graph.ccs_for_ids(seeds)
    return {m for cc in ccs for m in graph.components[cc]}


def _is_strict(row: Mapping[str, str]) -> bool:
    return row.get("C1") == "PASS" and row.get("C2") != "FAIL" and row.get("C3") == "PASS"


def _is_broad(row: Mapping[str, str]) -> bool:
    return row.get("C1") != "FAIL" and row.get("C2") != "FAIL" and row.get("C3") != "FAIL"


def _is_rescue(row: Mapping[str, str]) -> bool:
    return (
        row.get("tier") == "TIER_C_EXCLUDED"
        and row.get("C1") == "PASS"
        and row.get("C2") == "FAIL"
        and row.get("C3") == "PASS"
    )


def stratified_eval_order(
    graph: ComponentGraph,
    candidate_ids: Sequence[int],
    *,
    seed: int = 20261215,
) -> list[dict[str, Any]]:
    """Produce a P-5 stratified, public-seed deterministic evaluation order."""
    by_sub: dict[str, list[int]] = defaultdict(list)
    for idx in sorted(set(candidate_ids)):
        sub = graph.rows_by_idx[idx].get("task_sub", "").strip() or "UNKNOWN"
        by_sub[sub].append(idx)

    queues: dict[str, list[int]] = {}
    totals: dict[str, int] = {}
    for sub in sorted(by_sub.keys()):
        items = list(by_sub[sub])
        rng = random.Random(f"{seed}:{sub}")
        rng.shuffle(items)
        queues[sub] = items
        totals[sub] = len(items)

    total_n = sum(totals.values())
    if total_n == 0:
        return []

    emitted: dict[str, int] = {sub: 0 for sub in queues}
    ordered: list[dict[str, Any]] = []
    for step in range(1, total_n + 1):
        available = [sub for sub, q in queues.items() if q]
        # Largest target-vs-emitted deficit keeps prefix slices stratified at any N.
        chosen_sub = max(
            available,
            key=lambda sub: (
                (step * totals[sub] / total_n) - emitted[sub],
                totals[sub],
                sub,
            ),
        )
        idx = queues[chosen_sub].pop(0)
        emitted[chosen_sub] += 1
        ordered.append(
            {
                "rank": step,
                "idx": idx,
                "component_id": graph.component_label(idx),
                "task_big": graph.rows_by_idx[idx].get("task_big", ""),
                "task_sub": chosen_sub,
            }
        )
    return ordered


def select_pilot_dev_and_eval_pools(
    graph: ComponentGraph,
    *,
    extra_dev_count: int = 19,
    seed: int = 20261215,
    include_canary_reserves_in_dev: bool = True,
) -> PoolSplitPlan:
    """Lock RQ5 + #242 + Dev6, pick singleton extra Dev tasks, and freeze Eval pools."""
    rq5_holdout_ids = _ids_for_split_groups(graph, RQ5_HOLDOUT_GROUPS)
    rq5_backup_ccs = graph.ccs_for_ids(RQ5_BACKUP_IDS)
    rq5_backup_all_ids = {m for cc in rq5_backup_ccs for m in graph.components[cc]}
    dev6_all_ids = _ids_for_split_groups(graph, DEV6_GROUPS)

    locked_out_ccs = (
        graph.ccs_for_ids(rq5_holdout_ids)
        | rq5_backup_ccs
        | graph.ccs_for_ids(dev6_all_ids)
    )
    after_lock_main = [
        idx
        for idx, row in sorted(graph.rows_by_idx.items())
        if row.get("has_main") == "1" and graph.component_of(idx) not in locked_out_ccs
    ]
    after_lock_ccs = graph.ccs_for_ids(after_lock_main)

    # Singleton Strict candidates (size == 1, C1=PASS, C3=PASS, C2!=FAIL)
    eligible_singletons = [
        idx
        for idx in after_lock_main
        if len(graph.members_of(idx)) == 1
        and _is_strict(graph.rows_by_idx[idx])
    ]
    mandatory_canary_new = [i for i in CANARY_FORMAL_IDS if i in eligible_singletons]
    reserve_pool = set(CANARY_RESERVE_IDS)
    chosen_extra = list(mandatory_canary_new)
    if include_canary_reserves_in_dev:
        chosen_extra.extend(i for i in CANARY_RESERVE_IDS if i in eligible_singletons)

    remaining_singletons = [
        i for i in eligible_singletons if i not in set(chosen_extra) and i not in reserve_pool
    ]
    needed = extra_dev_count - len(chosen_extra)
    if needed < 0 or needed > len(remaining_singletons):
        raise ValueError(
            f"cannot pick {extra_dev_count} singleton dev tasks from {len(eligible_singletons)}"
        )

    rng = random.Random(f"pilot-dev:{seed}")
    shuffled_remaining = list(remaining_singletons)
    rng.shuffle(shuffled_remaining)
    chosen_extra.extend(sorted(shuffled_remaining[:needed]))
    chosen_extra = sorted(chosen_extra)

    dev6_primary_rep = [1, 154, 257, 260, 421, 463]
    pilot_dev_task_ids = sorted(set(dev6_primary_rep) | set(chosen_extra))
    pilot_dev_all_ids = sorted(dev6_all_ids | set(chosen_extra))

    final_excluded_ccs = locked_out_ccs | graph.ccs_for_ids(chosen_extra)
    eval_main_pool = [
        idx
        for idx, row in sorted(graph.rows_by_idx.items())
        if row.get("has_main") == "1" and graph.component_of(idx) not in final_excluded_ccs
    ]

    eval_strict = [i for i in eval_main_pool if _is_strict(graph.rows_by_idx[i])]
    eval_broad = [i for i in eval_main_pool if _is_broad(graph.rows_by_idx[i])]
    eval_rescue = [i for i in eval_main_pool if _is_rescue(graph.rows_by_idx[i])]
    eval_union = sorted(set(eval_broad) | set(eval_rescue))

    ordered_eval = stratified_eval_order(graph, eval_union, seed=seed)

    counts = {
        "total_funnel_ids": len(graph.rows_by_idx),
        "total_ccs": graph.component_count,
        "after_rq5_242_dev6_main_ids": len(after_lock_main),
        "after_rq5_242_dev6_ccs": len(after_lock_ccs),
        "eligible_singleton_dev_cands": len(eligible_singletons),
        "after_19_dev_main_ids": len(eval_main_pool),
        "after_19_dev_ccs": len(graph.ccs_for_ids(eval_main_pool)),
        "strict_ids": len(eval_strict),
        "strict_ccs": len(graph.ccs_for_ids(eval_strict)),
        "broad_ids": len(eval_broad),
        "broad_ccs": len(graph.ccs_for_ids(eval_broad)),
        "rescue_ids": len(eval_rescue),
        "rescue_ccs": len(graph.ccs_for_ids(eval_rescue)),
        "union_ids": len(eval_union),
        "union_ccs": len(graph.ccs_for_ids(eval_union)),
    }

    return PoolSplitPlan(
        seed=seed,
        canary_ids=CANARY_FORMAL_IDS,
        canary_reserve_ids=CANARY_RESERVE_IDS,
        rq5_holdout_ids=tuple(sorted(rq5_holdout_ids)),
        rq5_backup_ids=tuple(sorted(rq5_backup_all_ids)),
        dev6_all_ids=tuple(sorted(dev6_all_ids)),
        pilot_dev_task_ids=tuple(pilot_dev_task_ids),
        pilot_dev_all_ids=tuple(pilot_dev_all_ids),
        eval_strict_ids=tuple(eval_strict),
        eval_broad_ids=tuple(eval_broad),
        eval_rescue_ids=tuple(eval_rescue),
        eval_union_ids=tuple(eval_union),
        stratified_eval_order=tuple(ordered_eval),
        counts=counts,
    )


def verify_split_isolation(
    graph: ComponentGraph,
    *,
    canary_ids: set[int],
    pilot_dev_ids: set[int],
    eval_ids: set[int],
    rq5_holdout_groups: set[str],
    rq5_backup_ids: set[int],
    canary_reserve_ids: set[int] | None = None,
    strict: bool = True,
) -> IsolationAuditReport:
    """Enforce zero component overlap across RQ5, Pilot Dev (incl. Canary), and Eval."""
    required_canary = set(canary_ids) | set(canary_reserve_ids or ())
    canary_outside = tuple(sorted(required_canary - pilot_dev_ids))

    pilot_ccs = graph.ccs_for_ids(pilot_dev_ids)
    eval_ccs = graph.ccs_for_ids(eval_ids)
    rq5_seed_ids = _ids_for_split_groups(graph, rq5_holdout_groups) | set(rq5_backup_ids)
    rq5_ccs = graph.ccs_for_ids(rq5_seed_ids)

    pilot_eval_overlap = tuple(sorted(pilot_ccs & eval_ccs))
    rq5_eval_overlap = tuple(sorted(rq5_ccs & eval_ccs))
    rq5_pilot_overlap = tuple(sorted(rq5_ccs & pilot_ccs))

    g470_members: tuple[int, ...] = ()
    if 479 in graph.idx_to_root and (
        479 in rq5_seed_ids or graph.component_of(479) in rq5_ccs
    ):
        cc479 = graph.component_of(479)
        if cc479 in eval_ccs or cc479 in pilot_ccs:
            g470_members = graph.components[cc479]

    passed = not (
        canary_outside
        or pilot_eval_overlap
        or rq5_eval_overlap
        or rq5_pilot_overlap
    )
    summary = "isolation_pass" if passed else (
        f"isolation_fail: canary_outside={canary_outside}, "
        f"pilot_eval={pilot_eval_overlap}, rq5_eval={rq5_eval_overlap}, "
        f"rq5_pilot={rq5_pilot_overlap}, g470_members={g470_members}"
    )
    report = IsolationAuditReport(
        passed=passed,
        summary=summary,
        canary_outside_pilot_dev=canary_outside,
        pilot_dev_eval_cc_overlap=pilot_eval_overlap,
        rq5_eval_cc_overlap=rq5_eval_overlap,
        rq5_pilot_dev_cc_overlap=rq5_pilot_overlap,
        g470_members=g470_members,
    )
    if strict and not passed:
        raise IsolationError(report)
    return report


def validate_extension_candidates(
    base_graph: ComponentGraph,
    *,
    existing_partitions: Mapping[str, set[int]],
    extension_candidates: Sequence[Mapping[str, str]],
) -> ComponentGraph:
    """Recompute joint closure with same-source extension tasks and reject cross-partition bridges (P1-09)."""
    merged_rows = list(base_graph.rows_by_idx.values()) + [dict(r) for r in extension_candidates]
    joint = build_components_from_rows(merged_rows)

    cc_owners: dict[int, set[str]] = defaultdict(set)
    for part_name, ids in existing_partitions.items():
        for idx in ids:
            cc_owners[joint.component_of(idx)].add(part_name)

    bridges = {cc: sorted(owners) for cc, owners in cc_owners.items() if len(owners) > 1}
    if bridges:
        report = IsolationAuditReport(
            passed=False,
            summary=f"extension_bridge_detected: {bridges}",
            canary_outside_pilot_dev=(),
            pilot_dev_eval_cc_overlap=tuple(sorted(bridges.keys())),
            rq5_eval_cc_overlap=(),
            rq5_pilot_dev_cc_overlap=(),
            g470_members=(),
        )
        raise IsolationError(report)
    return joint


def export_alignment_11class_table(
    funnel_tsv: Path,
    p04_csv: Path,
    split_lock: Mapping[str, Any],
    out_tsv: Path,
    *,
    j9_tsv: Path | None = None,
    firewall_out: Path | None = None,
) -> dict[str, Any]:
    """Export post-split 11-class alignment TSV and CC-level J9 Git-audit firewall JSON (P-10)."""
    graph = build_connected_components(funnel_tsv)
    p04_rows = _read_csv(p04_csv)

    eval_union_ids = [int(i) for i in split_lock.get("eval_union_ids", split_lock.get("eval_ids", []))]
    eval_broad_ids = [int(i) for i in split_lock.get("eval_broad_ids", [])]
    eval_union_set = set(eval_union_ids)
    eval_broad_set = set(eval_broad_ids)

    bm_482 = Counter(
        row["task_sub"] for row in graph.rows_by_idx.values() if row.get("has_main") == "1"
    )
    broad_sub = Counter(graph.rows_by_idx[i]["task_sub"] for i in eval_broad_set if i in graph.rows_by_idx)
    broad_ws_sub = Counter(
        graph.rows_by_idx[i]["task_sub"]
        for i in eval_broad_set
        if i in graph.rows_by_idx
        and graph.rows_by_idx[i].get("self_contained") != "是（独立输入或可新建）"
    )
    union_sub = Counter(graph.rows_by_idx[i]["task_sub"] for i in eval_union_set if i in graph.rows_by_idx)

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "task_big",
        "task_sub",
        "benchmark_segments_p04",
        "benchmark_main_ids_482",
        "eval_broad_post_split",
        "eval_broad_workspace",
        "eval_union_post_split",
    ]
    table_rows: list[dict[str, Any]] = []
    totals = [0, 0, 0, 0, 0]
    for prow in p04_rows:
        t_big = prow.get("任务大类", "").strip()
        t_sub = prow.get("任务小类", "").strip()
        if t_sub not in manifest_schema.OFFICIAL_11_SUBTASKS:
            continue
        seg_count = int(prow.get("trace数", "0") or 0)
        vals = [
            seg_count,
            bm_482[t_sub],
            broad_sub[t_sub],
            broad_ws_sub[t_sub],
            union_sub[t_sub],
        ]
        for k, val in enumerate(vals):
            totals[k] += val
        table_rows.append(
            {
                "task_big": t_big,
                "task_sub": t_sub,
                "benchmark_segments_p04": vals[0],
                "benchmark_main_ids_482": vals[1],
                "eval_broad_post_split": vals[2],
                "eval_broad_workspace": vals[3],
                "eval_union_post_split": vals[4],
            }
        )

    with out_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, header, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(table_rows)
        writer.writerow(
            {
                "task_big": "合计",
                "task_sub": "全部11类",
                "benchmark_segments_p04": totals[0],
                "benchmark_main_ids_482": totals[1],
                "eval_broad_post_split": totals[2],
                "eval_broad_workspace": totals[3],
                "eval_union_post_split": totals[4],
            }
        )

    firewall_payload: dict[str, Any] = {
        "firewall_mode": "git_commit_audit_firewall",
        "dev_access_policy": "cc_boolean_and_aggregates_only",
        "total_ccs": graph.component_count,
    }
    if j9_tsv is not None and j9_tsv.exists():
        by_trace = {
            row["trace_id"]: idx
            for idx, row in graph.rows_by_idx.items()
            if row.get("trace_id")
        }
        j9_rows = _read_tsv(j9_tsv)
        exposed_ccs = {
            graph.component_of(by_trace[jr["trace_id"]])
            for jr in j9_rows
            if jr.get("trace_id") in by_trace
        }
        eval_j9_zero_ids = [
            i for i in eval_union_set if graph.component_of(i) not in exposed_ccs
        ]
        firewall_payload.update(
            {
                "j9_row_count": len(j9_rows),
                "j9_exposed_cc_count": len(exposed_ccs),
                "eval_union_total_ids": len(eval_union_set),
                "eval_union_j9_zero_exposure_ids": len(eval_j9_zero_ids),
                "eval_union_j9_zero_exposure_ccs": len(graph.ccs_for_ids(eval_j9_zero_ids)),
                "cc_exposure_flags": {
                    f"CC{cc:03d}": (cc in exposed_ccs)
                    for cc in sorted(graph.components.keys())
                },
            }
        )
    if firewall_out is not None:
        firewall_out.parent.mkdir(parents=True, exist_ok=True)
        firewall_out.write_text(
            json.dumps(firewall_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    return {
        "rows": table_rows,
        "totals": totals,
        "firewall": firewall_payload,
    }


__all__ = [
    "CANARY_FORMAL_IDS",
    "CANARY_RESERVE_IDS",
    "ComponentGraph",
    "DEV6_GROUPS",
    "IsolationAuditReport",
    "IsolationError",
    "PoolSplitPlan",
    "RQ5_BACKUP_IDS",
    "RQ5_HOLDOUT_GROUPS",
    "build_components_from_rows",
    "build_connected_components",
    "export_alignment_11class_table",
    "extract_normalized_repos",
    "select_pilot_dev_and_eval_pools",
    "stratified_eval_order",
    "validate_extension_candidates",
    "verify_split_isolation",
]
