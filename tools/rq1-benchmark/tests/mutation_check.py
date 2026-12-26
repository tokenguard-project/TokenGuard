# -*- coding: utf-8 -*-
"""Mutation check: each changed scoring rule must be caught by a test.

Runs on a temporary copy of score_all.py + tests; the working tree is not
modified.  Exit 0 only when every mutation makes the chosen test fail.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1]
PY = sys.executable
C = "test_closure.py::"
MUTATIONS = [
    ("any-allowed-type -> exact string", "test_score_v2.py::test_v2_dual_label_any_allowed_type_is_tp",
     'hit_any = bool(set(pred) & set(label_types))',
     'hit_any = ",".join(label_types) in pred'),
    ("missing replay treated as completed", "test_score_v2.py::test_v2_completed_zero_hit_is_fn_but_missing_replay_is_unjudged",
     '        if not completed:\n',
     '        if False:  # mutation\n'),
    ("unknown manifest key defaults in scope", "test_score_v2.py::test_v2_unknown_key_and_out_of_scope_do_not_enter_totals",
     '    if status == "nokey":\n        return "无键", status',
     '    if status == "nokey":\n        return part_group(r["part"]), "in"'),
    ("AD mask exclude ignored", "test_score_v2.py::test_v2_ad_mask_wide_and_exclude",
     '            if mask_mode == "exclude":\n',
     '            if False:  # mutation\n'),
    ("F.7 prediction not dropped", "test_score_v2.py::test_v2_f7_prediction_is_dropped_not_fp",
     '                if t == "F.7":\n                    f7[unit] += 1\n                    continue',
     '                if t == "F.7":\n                    f7[unit] += 1'),
    ("domestic x not excluded", "test_score_v2.py::test_v2_release_x_hit_is_fp_domestic_x_and_f7_are_excluded",
     '            if is_domestic:\n',
     '            if False:  # mutation\n'),
    ("wrong-type overall FP removed", "test_score_v2.py::test_v2_wrong_type_counts_fn_and_fp",
     '            if not hit_any and pred:\n                add(eff_part, "ineff", "ALL", harness, "unit", "FP")',
     '            if False:\n                add(eff_part, "ineff", "ALL", harness, "unit", "FP")'),
    ("family=ALL aggregation removed", "test_score_v2.py::test_v2_all_part_all_family_subtype_aggregation",
     '    agg.update(extra)',
     '    pass  # mutation'),
    # ---- score-closure-1205 rules -------------------------------------
    ("no completion list treated as completed", C + "test_closure_no_inputs_marks_every_positive_unjudged",
     'completed = cres["completed"] or state == "no_case"',
     'completed = True  # mutation'),
    ("trace-wide done overrides failed segment", C + "test_closure_trace_done_cannot_cover_failed_segment",
     '(comp["trace_idx"].get(trace), 3)):',
     '(comp["trace_idx"].get(trace), 9)):'),
    ("unit failure does not override hit", C + "test_closure_unit_failure_overrides_hit_but_broad_failure_does_not",
     '            unit_specific_failure = (cres["specificity"] in (5, 6)\n                                     and state not in ("not_listed", "no_completion_list"))',
     '            unit_specific_failure = False  # mutation'),
    ("intent no_case treated as undecided", C + "test_closure_intent_no_case_is_fn_but_missing_rescue_is_unjudged",
     '        elif state == "no_case":\n            oc = "FN" if r["y"] == "1" else "TN"\n        elif state in ("cannot_decide", "missing_answer", "parse_failed",',
     '        elif False:\n            oc = "FN" if r["y"] == "1" else "TN"\n        elif state in ("cannot_decide", "missing_answer", "parse_failed",'),
    ("CANNOT_DECIDE treated as decided negative", C + "test_closure_intent_cannot_decide_and_verdict_none",
     '        elif ans_state == "cannot_decide":\n            oc, perr = "未判", "cannot_decide"',
     '        elif ans_state == "cannot_decide":\n            oc, perr = "FN", ""'),
    ("verdict=None treated as missing answer", C + "test_closure_intent_cannot_decide_and_verdict_none",
     '        elif ans_state == "verdict_none":\n            oc, perr = "未判", "verdict_none"',
     '        elif ans_state == "verdict_none":\n            oc, perr = "未判", "missing_answer"'),
    ("kind string softens true hit", C + "test_closure_intent_kind_string_does_not_soften_true_hit",
     'hard = any(not gated(x) for x in entries)',
     'hard = any(not x[0] for x in entries)'),
    ("intent main R excludes R3", C + "test_closure_intent_main_r_and_r3first_are_separate",
     'r_den = tp + fn + r3',
     'r_den = tp + fn'),
    ("R3-first row includes soft-only", C + "test_closure_intent_main_r_and_r3first_are_separate",
     '        if oc != "R3":\n',
     '        if True:\n'),
    ("mask default goes back to wide", C + "test_closure_mask_default_excludes_and_second_hit_cannot_resurrect",
     'default="exclude"',
     'default="wide"'),
    ("diff falls back to shared unit id", C + "test_closure_diff_matches_uid_not_shared_unit",
     '        old = prev_by_uid.get(uid)',
     '        old = prev_by_uid.get(uid) or next((v for v in prev_by_uid.values() if v.get("unit") == cur.get("unit")), None)'),
    ("description-only diff becomes a result change", C + "test_closure_diff_separates_result_from_literal_description",
     '        rc = before != after',
     '        rc = bool(fields)'),
    ("harness aliases not merged", C + "test_closure_manifest_harness_wins_and_copilot_cursor_merge",
     '    return HARNESS_ALIASES.get(text.lower(), text)',
     '    return text'),
    ("label0 sample not deduplicated", C + "test_closure_sample_dedup_and_scope_filter",
     '        if unit in sample_seen:',
     '        if False:'),
    ("single-type zero-hit TN omitted", C + "test_closure_single_type_equals_per_label_without_multi",
     '                if not pred:\n                    for t in label_types:\n                        add(eff_part, "ineff", t, harness, "single_type", "TN")',
     '                if False:\n                    for t in label_types:\n                        add(eff_part, "ineff", t, harness, "single_type", "TN")'),
]


def main() -> int:
    failures = []
    for name, node, old, new in MUTATIONS:
        with tempfile.TemporaryDirectory(prefix="score-mut-") as td:
            d = Path(td) / "tool"
            d.mkdir()
            shutil.copy2(TOOL / "score_all.py", d / "score_all.py")
            shutil.copytree(TOOL / "tests", d / "tests")
            p = d / "score_all.py"
            text = p.read_text(encoding="utf-8")
            if text.count(old) != 1:
                failures.append((name, f"pattern count {text.count(old)}"))
                continue
            p.write_text(text.replace(old, new), encoding="utf-8")
            r = subprocess.run([PY, "-I", "-B", "-X", "utf8", "-m", "pytest",
                                str(d / "tests" / node.split("::")[0]),
                                "-q", "-k", node.split("::")[1]],
                               cwd=str(d), capture_output=True, text=True)
            ok = r.returncode != 0
            print(f"{'KILLED' if ok else 'SURVIVED'}\t{name}\trc={r.returncode}")
            if not ok:
                failures.append((name, r.stdout[-500:] + r.stderr[-500:]))
    if failures:
        print("MUTATION FAILURES:")
        for f in failures:
            print(f)
        return 1
    print(f"PASS {len(MUTATIONS)}/{len(MUTATIONS)} mutations killed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
