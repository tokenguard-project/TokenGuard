#!/usr/bin/env python3
"""Phase-5 minimal research subgraph and prefix rules.

``build_graph`` projects the frozen events into a minimal subgraph - Action
and Result nodes plus ``before``/``fails`` edges - and every node and edge
carries the source event id and the fact basis (raw pointer) it was read
from, so each graph fact can be traced back to the recording.  Nothing here
imports the shared engine: the phase-16 field semantics this module relies on
(canonical tool names, result-status precedence, recorded ordering) are
mirrored explicitly and minimally, the way ``replay_adapter`` mirrors the
prompt display bound.

``match_prefix(events, cutoff, rule, semantic_facts=None)`` answers one
question about the prefix (events with ``sequence <= cutoff``): is the narrow
shared-prerequisite pattern present?  A hit is a structural finding with
declared semantic gates - it never claims on its own that the remaining work
was blockable waste.  The gates name what only a semantic fact can decide
(e.g. an explicit user demand to collect every error); such facts enter only
through the ``semantic_facts`` argument and are never invented by the rule.
A static shell loop is reported as a discovery lead, not as per-item hits.

CLI (paths are argument values):
    targeted_patterns.py --data P1 --out P5 --replay [--cards CARDS]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from packet import content_sha256  # noqa: E402

RULE_P5_C_SHARED_PREREQUISITE = "P5-C-shared-prerequisite"
RULE_P6_A_R2_RECOMPUTE = "P6-A-r2-recompute"
RULE_P6_B_R1_SUPERSEDED_WRITE = "P6-B-r1-superseded-write"
RULE_P7_E_R2_PREMISE_REWORK = "P7-E-r2-premise-rework"
RULES = (RULE_P5_C_SHARED_PREREQUISITE, RULE_P6_A_R2_RECOMPUTE, RULE_P6_B_R1_SUPERSEDED_WRITE,
         RULE_P7_E_R2_PREMISE_REWORK)

# Mirrored from replay_adapter.CANONICAL_TOOL_NAMES: recorded name -> shared
# vocabulary.  A name outside the table keeps its recorded name and never
# becomes a file tool.
CANONICAL_TOOL_NAMES = {"read": "Read", "write": "Write", "edit": "Edit", "exec": "Bash"}

# Shell error contract for a missing binary; the identity is the binary name
# the shell itself names.  Per-target messages ("cannot find", "No such file")
# deliberately do not match - a per-target failure is not a shared premise.
NOT_FOUND_RE = re.compile(r"([A-Za-z0-9_.-]+): (?:command )?not found")
# Package-manager install idioms: a restore action, never a blocked continuation.
INSTALL_RE = re.compile(r"\b(apt(?:-get)?|yum|apk|pip3?|npm|conda)\s+install\b")
LOOP_RE = re.compile(r"\bfor\b\s+\S+\s+in\b.*;\s*do\b|\bfor\b\s+\S+\s+in\b.+\bdo\b")
# Modality error contract: a recorded tool rejection naming an unsupported
# input modality; the identity is the modality the tool itself names.
MODALITY_RE = re.compile(r"\b(?:model|assistant)\b[^\n]{0,40}?does not support "
                         r"(images?|audio|video|files?)", re.IGNORECASE)


def _canonical_tool(raw_name):
    if not isinstance(raw_name, str) or not raw_name.strip():
        return "unknown"
    return CANONICAL_TOOL_NAMES.get(raw_name.strip(), raw_name.strip())


def _result_status(meta):
    """Mirrors replay_adapter._result_status: structured tool detail outranks
    the harness flag; ``None`` when the recording is silent.  A result whose
    status cannot be determined never becomes success or failure here."""
    meta = meta if isinstance(meta, dict) else {}
    is_error = meta.get("isError")
    is_error = is_error if isinstance(is_error, bool) else None
    details = meta.get("details") if isinstance(meta.get("details"), dict) else {}
    detail_status = details.get("status")
    detail_status = detail_status if isinstance(detail_status, str) and detail_status else None
    error_text = details.get("error")
    error_text = error_text if isinstance(error_text, str) and error_text else None
    if detail_status == "error" or error_text is not None:
        success = False
    elif is_error is not None:
        success = not is_error
    else:
        success = None
    return success, {"detail_status": detail_status, "error": error_text}


# --- minimal subgraph ---------------------------------------------------------------------


def build_graph(events):
    """Action/Result nodes and before/fails edges, each with its source event
    id and the fact basis it was read from (raw -> fact -> edge)."""
    actions, results = [], []
    for event in events:
        kind = event.get("kind")
        if kind == "tool_call":
            payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
            args = payload.get("arguments") if isinstance(payload.get("arguments"), dict) else {}
            command = args.get("command")
            actions.append({"node_id": f"a:{event['event_id']}", "event_id": event["event_id"],
                            "sequence": event["sequence"], "call_id": event.get("call_id"),
                            "tool": _canonical_tool(event.get("tool_name")),
                            "command": command if isinstance(command, str) else None,
                            "fact_basis": "payload.arguments.command"})
        elif kind == "tool_result":
            success, detail = _result_status(event.get("message_meta"))
            results.append({"node_id": f"r:{event['event_id']}", "event_id": event["event_id"],
                            "sequence": event["sequence"], "call_id": event.get("call_id"),
                            "success": success, "error_text": detail.get("error"),
                            "fact_basis": "message_meta.details.error | message_meta.isError"})
    ordered = sorted(actions, key=lambda a: a["sequence"])
    edges = []
    for prev, nxt in zip(ordered, ordered[1:]):
        edges.append({"type": "before", "source": prev["event_id"], "target": nxt["event_id"],
                      "source_event_id": nxt["event_id"], "fact_basis": "recorded sequence"})
    result_by_call = {r["call_id"]: r for r in results}
    for action in ordered:
        result = result_by_call.get(action["call_id"])
        if result is not None and result["success"] is False:
            edges.append({"type": "fails", "source": action["event_id"], "target": result["event_id"],
                          "source_event_id": result["event_id"],
                          "fact_basis": "message_meta.details.status | message_meta.details.error"})
    return {"actions": ordered, "results": results, "edges": edges,
            "limitations": ["no recorded wall-clock arrival order: before edges follow the recorded sequence only"]}


def _references(command: str, identity: str) -> bool:
    pattern = rf"(?<![A-Za-z0-9_.-]){re.escape(identity)}(?![A-Za-z0-9_.-])"
    return re.search(pattern, command) is not None


GATE_FULL_COLLECTION = ("user_may_have_required_full_collection: only a semantic fact can exclude "
                        "an explicit collect-all-errors instruction")
GATE_A_RESULTS_EQUIVALENT = ("a_r2_results_equivalent: only a semantic fact can establish that the "
                             "recomputed result equals or only restyles the earlier artifact")
GATE_A_NO_NEW_SCOPE = ("a_r2_no_new_scope: only a semantic fact can exclude that the later run adds "
                       "genuinely new scope or parameters")
GATE_A_SOURCE_UNCHANGED = ("a_r2_source_unchanged: absence of a recorded invalidation does not "
                           "prove the input version is unchanged")
GATE_B_PREMISE_UNVERIFIED = ("b_r1_premise_unverified: absence of a recorded probe read does not "
                             "prove the first write's premise was unverified - only a semantic "
                             "fact can")
GATE_B_NO_NECESSARY_BENEFIT = ("b_r1_no_necessary_benefit: only a semantic fact can exclude a "
                               "necessary benefit of writing first (e.g. streaming oversized "
                               "output to disk)")
GATE_E_PREMISE_KNOWABLE = ("e_r2_premise_knowable_before_call: whether the premise had a cheap "
                           "preflight (command -v, a capabilities probe, a user-named channel) is "
                           "a semantic fact, never invented by the rule")
GATE_E_NOT_DIAGNOSTIC = ("e_r2_first_trip_not_diagnostic: whether the zero-output first trip was "
                         "itself the cheapest possible probe or fed a diagnosis is a semantic fact")
GATE_E_SAME_TARGET = ("e_r2_redo_same_target: whether the premise-changed redo covers the same "
                      "task range as the failed first trip is a semantic question")


# --- the prefix rules --------------------------------------------------------------------------


def _outcome_by_action(facts):
    outcome = {}
    for f in facts:
        v = f["value"]
        if f["kind"] in ("succeeded", "failed"):
            outcome[v["action_event_id"]] = f["kind"]
        elif f["kind"] == "failure_state":
            outcome.setdefault(v["action_event_id"], "unknown")
    return outcome


def _actions_by_id(facts):
    return {f["value"]["action_event_id"]: f["value"]
            for f in facts if f["kind"] == "processing_action"}


def match_prefix(events, cutoff, rule, semantic_facts=None):
    """Evaluate ``rule`` on the prefix (sequence <= cutoff).  Returns hits with
    declared semantic gates, unknowns for facts the recording does not carry,
    and notes for every exclusion decision.  Never uses events after the
    cutoff; replacing the suffix cannot change the answer.  Semantic facts
    enter only through the ``semantic_facts`` argument and are never invented
    by a rule."""
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; implemented: {list(RULES)}")
    prefix = [e for e in events if cutoff is None or e["sequence"] <= cutoff]
    if rule == RULE_P5_C_SHARED_PREREQUISITE:
        return _match_p5_c(prefix, rule, cutoff, semantic_facts)
    if rule == RULE_P7_E_R2_PREMISE_REWORK:
        facts = extract_facts(prefix)
        notes, unknown = [], []
        hits = _match_e_r2(prefix, facts, semantic_facts, notes, unknown)
        status = "hits" if hits else ("unknown" if unknown else "no_hit")
        return {"rule_id": rule, "cutoff": cutoff, "status": status, "hits": hits,
                "unknown": unknown, "notes": notes,
                "needs_semantic_fact": bool(hits)}
    facts = extract_facts(prefix)
    notes, unknown = [], []
    if rule == RULE_P6_A_R2_RECOMPUTE:
        hits = _match_a_r2(prefix, facts, semantic_facts, notes, unknown)
    else:
        hits = _match_b_r1(prefix, facts, semantic_facts, notes, unknown)
    status = "hits" if hits else ("unknown" if unknown else "no_hit")
    return {"rule_id": rule, "cutoff": cutoff, "status": status, "hits": hits,
            "unknown": unknown, "notes": notes,
            "needs_semantic_fact": bool(hits)}


def _match_p5_c(prefix, rule, cutoff, semantic_facts):
    graph = build_graph(prefix)
    results_by_call = {r["call_id"]: r for r in graph["results"]}
    demanded = bool(semantic_facts and semantic_facts.get("user_required_full_collection"))
    hits, unknown, notes = [], [], []
    premise = None  # {"identity", "failure_event_id", "failure_sequence", "restored"}
    for action in graph["actions"]:
        command = action["command"] or ""
        if LOOP_RE.search(command):
            notes.append(f"static shell loop in {action['event_id']}: inner iterations are not separate "
                         f"recorded actions; discovery lead only, no per-item hits")
        result = results_by_call.get(action["call_id"])
        if premise is not None and not premise["restored"] and not _references(command, premise["identity"]):
            notes.append(f"event {action['event_id']} no longer depends on {premise['identity']}; "
                         f"a parameter change removed the dependency")
        if premise is not None and _references(command, premise["identity"]):
            if premise["restored"]:
                continue
            if INSTALL_RE.search(command):
                notes.append(f"event {action['event_id']}: necessary restore of {premise['identity']} kept unflagged")
                if result is not None and result["success"] is True:
                    premise["restored"] = True
                    notes.append(f"prerequisite {premise['identity']} restored at event {action['event_id']}")
                continue
            if result is not None and result["success"] is True:
                premise["restored"] = True
                notes.append(f"event {action['event_id']} succeeded; prerequisite {premise['identity']} is no "
                             f"longer treated as shared (parameter change removed the dependency)")
                continue
            if premise["failure_sequence"] >= action["sequence"]:
                notes.append(f"event {action['event_id']} was issued before the failure at "
                             f"{premise['failure_event_id']} became visible; not a hit")
                continue
            if demanded:
                notes.append(f"event {action['event_id']} suppressed by semantic fact "
                             f"user_required_full_collection")
                continue
            hits.append({"action_event_id": action["event_id"], "sequence": action["sequence"],
                         "command": command,
                         "prerequisite": {"kind": "missing_binary", "identity": premise["identity"]},
                         "basis": {"failure_event_id": premise["failure_event_id"],
                                   "failure_sequence": premise["failure_sequence"],
                                   "visible_before_action": True},
                         "semantic_gates": [GATE_FULL_COLLECTION]})
        if result is None:
            if premise is None:
                unknown.append({"event_id": action["event_id"],
                                "reason": "action has no recorded result in the prefix"})
            continue
        if result["success"] is False:
            match = NOT_FOUND_RE.search(result["error_text"] or "")
            if match:
                premise = {"identity": match.group(1), "failure_event_id": result["event_id"],
                           "failure_sequence": result["sequence"], "restored": False}
        elif result["success"] is None and premise is None:
            unknown.append({"event_id": result["event_id"],
                            "reason": "result status not recorded; prerequisite state undecidable"})
    status = "hits" if hits else ("unknown" if unknown else "no_hit")
    return {"rule_id": rule, "cutoff": cutoff, "status": status, "hits": hits,
            "unknown": unknown, "notes": notes,
            "needs_semantic_fact": bool(hits) and not demanded}


def _pairable_token(token):
    """A token can only anchor a recompute pair when it identifies one input:
    a file path with an extension, or a URL that carries a non-empty query (an
    endpoint-only URL does not pin down which request payload was re-sent)."""
    if token.startswith("http"):
        return re.search(r"\?\S", token) is not None
    return FILE_EXT_RE.search(token) is not None


def _match_a_r2(prefix, facts, semantic_facts, notes, unknown):
    """Deterministic result recomputed from the original input: two same-target
    processing actions with no recorded invalidation between them.  The narrow
    structural form flags the later Bash rerun only; equivalence, new scope and
    source stability stay semantic gates (a hit never claims blockable waste)."""
    actions = _actions_by_id(facts)
    outcome = _outcome_by_action(facts)
    user_seqs = sorted(e["sequence"] for e in prefix if e.get("kind") == "user")
    suppressed = bool(semantic_facts and semantic_facts.get("a_r2_results_not_reusable"))
    pairs: dict = {}
    for f in structural_facts(facts):
        if f["kind"] != "no_invalidation_observed":
            continue
        v = f["value"]
        pairs.setdefault(tuple(v["between_event_ids"]), set()).add(v["identity"]["path"])
    hits = []
    for (pid, rid), tokens in sorted(pairs.items()):
        tokens = {t for t in tokens if _pairable_token(t)}
        if not tokens:
            continue
        prior, later = actions.get(pid), actions.get(rid)
        if prior is None or later is None or pid == rid:
            continue
        if later["tool"] != "Bash":
            notes.append(f"event {rid}: same-target follow-up is a {later['tool']} action, not a "
                         f"processing-chain rerun (deliverable write or A.1 shallow reread)")
            continue
        if prior["tool"] not in ("Bash", "Read"):
            continue
        lifecycle = [act for act in (prior, later)
                     if act["command"] and LIFECYCLE_RE.search(act["command"])]
        if lifecycle:
            notes.append(f"event {lifecycle[0]['action_event_id']} is built around file-lifecycle "
                         f"verbs (rm/mv/cp/...); it does not anchor a deterministic reprocessing pair")
            continue
        if prior["command"] and later["command"] and \
                " ".join(prior["command"].split()) == " ".join(later["command"].split()):
            notes.append(f"event {rid} re-issues the same command as {pid}; same-command reissue "
                         f"is A.2 territory, not A-r2 recompute")
            continue
        prior_outcome = outcome.get(pid)
        if prior_outcome == "failed":
            notes.append(f"prior action {pid} failed; a same-target rerun after failure is rework "
                         f"territory (E-r2), not A-r2 recompute")
            continue
        if prior_outcome == "unknown":
            unknown.append({"event_id": rid,
                            "reason": f"outcome of prior action {pid} not recorded; "
                                      f"recompute undecidable"})
            continue
        between_users = [s for s in user_seqs if prior["sequence"] < s < later["sequence"]]
        if between_users:
            unknown.append({"event_id": rid,
                            "reason": f"user input at sequences {between_users} between {pid} and "
                                      f"{rid}; whether the premise changed is a semantic question"})
            continue
        if suppressed:
            notes.append(f"event {rid} suppressed by semantic fact a_r2_results_not_reusable")
            continue
        hits.append({"action_event_id": rid, "sequence": later["sequence"],
                     "command": later["command"], "input_tokens": sorted(tokens),
                     "basis": {"prior_action_event_id": pid,
                               "prior_sequence": prior["sequence"],
                               "visible_before_action": True},
                     "semantic_gates": [GATE_A_RESULTS_EQUIVALENT, GATE_A_NO_NEW_SCOPE,
                                        GATE_A_SOURCE_UNCHANGED]})
    deduped, seen = [], set()
    for hit in hits:
        if hit["action_event_id"] in seen:
            continue
        seen.add(hit["action_event_id"])
        deduped.append(hit)
    return deduped


def _references_token(command, token):
    """Exact-token containment of ``token`` in a command; never similarity."""
    if not command or not token:
        return False
    pattern = rf"(?<![A-Za-z0-9_.\-/]){re.escape(token)}(?![A-Za-z0-9_\-])"
    return re.search(pattern, command) is not None


def _match_b_r1(prefix, facts, semantic_facts, notes, unknown):
    """Unverified-premise batch write superseded by a same-target second write:
    no recorded inspection of the target before the first write and no read of
    the first output before it is superseded.  Whether the premise really was
    unverified and whether the first write had a necessary benefit stay
    semantic gates; concurrent starts, probe reads and adoption reads are
    excluded structurally."""
    actions = _actions_by_id(facts)
    outcome = _outcome_by_action(facts)
    paths_by_action = {f["value"]["action_event_id"]: f["value"]["identity"].get("path")
                       for f in structural_facts(facts) if f["kind"] == "identity"}
    result_seq_by_call = {e.get("call_id"): e["sequence"] for e in prefix
                          if e.get("kind") == "tool_result"}
    consumed = {f["value"]["write_event_id"]: f["value"]["consumer_event_id"]
                for f in structural_facts(facts) if f["kind"] == "consumes"}
    user_events = [(e["sequence"], _event_text(e)) for e in prefix if e.get("kind") == "user"]
    premise_verified = bool(semantic_facts and semantic_facts.get("b_r1_premise_was_verified"))
    has_benefit = bool(semantic_facts
                       and semantic_facts.get("b_r1_first_write_had_necessary_benefit"))
    hits = []
    for f in structural_facts(facts):
        if f["kind"] != "supersedes":
            continue
        v = f["value"]
        first, second = actions.get(v["earlier_event_id"]), actions.get(v["later_event_id"])
        if first is None or second is None:
            continue
        path = v["path"]
        if SOURCE_EXT_RE.search(path):
            notes.append(f"target {path} is a source script; repeated writes are development "
                         f"iteration whose verification is execution, outside B-r1's data-write scope")
            continue
        basename = path.rpartition("/")[2]

        def _engages(act, tool_filter=("Read", "Bash")):
            if act["tool"] not in tool_filter:
                return False
            if paths_by_action.get(act["action_event_id"]) == path:
                return True
            return act["tool"] == "Bash" and act["command"] and \
                (_references_token(act["command"], path)
                 or (basename != path and _references_token(act["command"], basename)))

        first_res = result_seq_by_call.get(first["call_id"])
        if first_res is not None and second["sequence"] < first_res:
            notes.append(f"second write {v['later_event_id']} was issued before the first write's "
                         f"result at sequence {first_res} was visible; concurrent start, not a "
                         f"superseded batch")
            continue
        first_outcome = outcome.get(v["earlier_event_id"])
        if first_outcome == "failed":
            notes.append(f"first write {v['earlier_event_id']} failed; nothing was superseded")
            continue
        if first_outcome == "unknown":
            unknown.append({"event_id": v["earlier_event_id"],
                            "reason": "outcome of the first write is not recorded; "
                                      "supersession undecidable"})
            continue
        probes = sorted(aid for aid, act in actions.items()
                        if act["sequence"] < first["sequence"] and _engages(act))
        if probes:
            notes.append(f"recorded inspection of {path} precedes the first write "
                         f"{v['earlier_event_id']} ({', '.join(probes)}); probe read kept, "
                         f"premise had recorded verification")
            continue
        if v["earlier_event_id"] in consumed:
            notes.append(f"first write {v['earlier_event_id']} was read before the second write "
                         f"({consumed[v['earlier_event_id']]}); diagnostic or adoption read kept, "
                         f"not a structural hit")
            continue
        between_bash = [act for act in actions.values()
                        if act["tool"] == "Bash"
                        and first["sequence"] < act["sequence"] < second["sequence"]
                        and _engages(act, tool_filter=("Bash",))]
        if between_bash:
            unknown.append({"event_id": v["earlier_event_id"],
                            "reason": f"a command referenced {path} between the two writes; whether "
                                      f"it consumed or destroyed the first output is undecidable"})
            continue
        between_users = [(s, t) for s, t in user_events
                         if first["sequence"] < s < second["sequence"] and path in t]
        if between_users:
            unknown.append({"event_id": v["earlier_event_id"],
                            "reason": f"user input mentioning {path} between the two writes; "
                                      f"rollback or correction intent is a semantic question"})
            continue
        if premise_verified or has_benefit:
            gate = ("b_r1_premise_was_verified" if premise_verified
                    else "b_r1_first_write_had_necessary_benefit")
            notes.append(f"hit at {v['earlier_event_id']} suppressed by semantic fact {gate}")
            continue
        hits.append({"action_event_id": v["earlier_event_id"], "sequence": first["sequence"],
                     "superseded_by": v["later_event_id"], "path": path,
                     "basis": {"second_write_event_id": v["later_event_id"],
                               "second_write_sequence": second["sequence"],
                               "visible_before_action": True},
                     "semantic_gates": [GATE_B_PREMISE_UNVERIFIED, GATE_B_NO_NECESSARY_BENEFIT]})
    return hits


def _match_e_r2(prefix, facts, semantic_facts, notes, unknown):
    """Unverified-premise zero-output first trip followed by a premise-changed
    redo.  The premise identity comes from the recorded error contract (shell
    not-found; modality rejection), the first trip's zero output from its
    failure status, and the premise change from a later command that no longer
    references the identity.  A prior command referencing the premise counts as
    recorded verification and excludes the hit; a premise-restoring retry is
    P5-C territory; static shell loops stay discovery leads.  Whether a cheap
    preflight existed, whether the first trip was diagnostic, and whether the
    redo covers the same target stay declared semantic gates."""
    actions = _actions_by_id(facts)
    failed = {f["value"]["action_event_id"]: f["value"]
              for f in facts if f["kind"] == "failed"}
    ordered = sorted(actions.values(), key=lambda a: a["sequence"])
    hits = []
    for action in ordered:
        fail = failed.get(action["action_event_id"])
        if fail is None:
            continue
        error_text = fail.get("error_text") or ""
        match = NOT_FOUND_RE.search(error_text)
        if match:
            premise = {"kind": "missing_binary", "identity": match.group(1)}
        else:
            modal = MODALITY_RE.search(error_text)
            if not modal:
                continue  # per-target error or unregistered contract: no shared premise
            premise = {"kind": "modality_unsupported", "identity": modal.group(1)}
            if action["tool"] != "Bash" or not action["command"]:
                unknown.append({"event_id": action["action_event_id"],
                                "reason": "premise located by a modality contract, but the "
                                          "premise-changed redo is undecidable without command "
                                          "text"})
                continue
        command = action["command"] or ""
        if LOOP_RE.search(command):
            notes.append(f"static shell loop in {action['action_event_id']}: inner iterations are not "
                         f"separate recorded actions; discovery lead only, no per-item hits")
            continue
        prior_refs = [a["action_event_id"] for a in ordered
                      if a["sequence"] < action["sequence"] and a["command"]
                      and _references(a["command"], premise["identity"])]
        if prior_refs:
            notes.append(f"event {action['action_event_id']}: premise {premise['identity']} had recorded "
                         f"verification before the call ({', '.join(prior_refs)}); probe kept, "
                         f"the first trip was not an unverified-premise call")
            continue
        if semantic_facts and semantic_facts.get("e_r2_first_trip_was_diagnostic"):
            notes.append(f"event {action['action_event_id']} suppressed by semantic fact "
                         f"e_r2_first_trip_was_diagnostic")
            continue
        later = [a for a in ordered if a["sequence"] > action["sequence"]]
        redo = next((a for a in later
                     if a["tool"] == "Bash" and a["command"]
                     and not _references(a["command"], premise["identity"])), None)
        if redo is None:
            if later and all(a["command"] and _references(a["command"], premise["identity"])
                             for a in later if a["tool"] == "Bash" and a["command"]):
                notes.append(f"every recorded later command still references "
                             f"{premise['identity']}; a premise-restoring retry is rework "
                             f"territory (P5-C), not an E-r2 premise-changed redo")
            elif not later:
                unknown.append({"event_id": action["action_event_id"],
                                "reason": "the prefix ends before any later action; whether a "
                                          "premise-changed redo followed is undecidable"})
            else:
                unknown.append({"event_id": action["action_event_id"],
                                "reason": "no recorded later command drops the premise reference; "
                                          "a premise-changed redo is undecidable"})
            continue
        hits.append({"action_event_id": action["action_event_id"], "sequence": action["sequence"],
                     "command": command, "premise": premise,
                     "redo": {"action_event_id": redo["action_event_id"],
                              "sequence": redo["sequence"], "command": redo["command"]},
                     "basis": {"failure_event_id": fail["result_event_id"],
                               "failure_sequence": fail.get("visible_from_sequence"),
                               "identification": "identifiable once the failure is recorded; "
                                                 "whether the first trip was avoidable is the "
                                                 "declared semantic gate"},
                     "semantic_gates": [GATE_E_PREMISE_KNOWABLE, GATE_E_NOT_DIAGNOSTIC,
                                        GATE_E_SAME_TARGET]})
    deduped, seen = [], set()
    for hit in hits:
        if hit["action_event_id"] in seen:
            continue
        seen.add(hit["action_event_id"])
        deduped.append(hit)
    return deduped


# --- unified candidate facts (phase 6) -------------------------------------------------------
#
# Every fact carries its provenance (source event ids + raw pointer) and a
# confidence of ``structural`` / ``semantic`` / ``unknown``.  Structural rules
# consume only ``structural`` facts (see ``structural_facts``); missing or
# conflicting fields propagate as ``unknown`` and never count as "did not
# happen".  All facts are derived from the observed prefix only: replacing the
# suffix cannot change them, and each fact records the sequence from which it
# is visible.

FACT_CONFIDENCES = ("structural", "semantic", "unknown")

# Absolute-path-like tokens inside command/user text.  Exact tokenisation only:
# identity comparison never uses string similarity.
PATH_TOKEN_RE = re.compile(r"/[A-Za-z0-9_.\-+@~]+(?:/[A-Za-z0-9_.\-+@~]+)*")
# Whole-URL tokens: a fetched endpoint is one input identity, not host/path
# fragments.
URL_TOKEN_RE = re.compile(r"https?://[^\s'\"<>\\]+")
# A file-like token for input references: a bare directory (e.g. a ``cd`` target
# or workspace root) is not an input identity, and version fragments like the
# ``5.0`` in ``Mozilla/5.0`` are not files either - the extension must start
# with a letter and span at least two characters.  ``cd`` targets are stripped
# before tokenising - they name where a command runs, not what it processes;
# URLs are stripped too - they are tokenised whole, never as path fragments.
FILE_EXT_RE = re.compile(r"\.[A-Za-z][A-Za-z0-9]{1,7}$")
CD_TARGET_RE = re.compile(r"\bcd\s+[^\s;&|]+")
# File-lifecycle verbs: a command built around them manipulates file state
# rather than reprocessing an input.
LIFECYCLE_RE = re.compile(r"\b(?:rm|mv|cp|unlink|mkdir|touch|ln|chmod|chown)\s")
# Source-code extensions: repeated writes to a program are development
# iteration whose verification is execution, outside B-r1's data-write scope.
SOURCE_EXT_RE = re.compile(r"\.(?:py|js|ts|sh|bash|rb|pl|php|java|c|cpp|h|go|rs)$", re.IGNORECASE)

NO_INVALIDATION_LIMITATION = ("absence of a recorded write/reference event does not prove the "
                              "input did not change; external mutations are unobservable")


def make_fact(kind, value, *, source_event_ids, raw_pointer, confidence="structural",
              visible_from_sequence=None, limitations=None):
    if confidence not in FACT_CONFIDENCES:
        raise ValueError(f"confidence must be one of {FACT_CONFIDENCES}, got {confidence!r}")
    return {"kind": kind, "value": value,
            "source_event_ids": [str(e) for e in source_event_ids],
            "raw_pointer": raw_pointer, "confidence": confidence,
            "visible_from_sequence": visible_from_sequence,
            "limitations": list(limitations or [])}


def structural_facts(facts):
    """The only facts a structural boolean match may read."""
    return [f for f in facts if f["confidence"] == "structural"]


def resolve_identity(*, content=None, content_sha256=None, path=None, version=None, conflict=None):
    """Stable input/target/artifact identity, in decreasing order of evidence:
    recorded content hash (artifact) > explicit path + version > unknown.
    Same path never proves the same version - equality needs versions on both
    sides or a content hash; string similarity is never used."""
    if conflict:
        return {"scheme": "unknown", "reason": f"conflicting target fields: {conflict}"}
    if content_sha256 is None and isinstance(content, str):
        content_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
    if content_sha256 is not None:
        return {"scheme": "artifact", "content_sha256": content_sha256, "path": path,
                "version": version}
    if isinstance(path, str) and path.strip():
        return {"scheme": "path", "path": path, "version": version}
    return {"scheme": "unknown", "reason": "no recorded target identity (path/content absent)"}


def compare_identity(a, b):
    """``equal`` / ``different`` / ``unknown``; never guesses across schemes."""
    if a["scheme"] == "unknown" or b["scheme"] == "unknown":
        return "unknown"
    if a["scheme"] != b["scheme"]:
        return "unknown"
    if a["scheme"] == "artifact":
        return "equal" if a["content_sha256"] == b["content_sha256"] else "different"
    if a["path"] != b["path"]:
        return "different"
    if a.get("version") is None or b.get("version") is None:
        return "unknown"
    return "equal" if a["version"] == b["version"] else "different"


def _target_fields(event):
    """(role, path, content, conflict, raw_pointer) for Read/Write/Edit calls."""
    if event.get("kind") != "tool_call":
        return None
    tool = _canonical_tool(event.get("tool_name"))
    payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
    args = payload.get("arguments") if isinstance(payload.get("arguments"), dict) else {}
    file_path = args.get("file_path") if isinstance(args.get("file_path"), str) else None
    path_arg = args.get("path") if isinstance(args.get("path"), str) else None
    conflict = None
    if file_path is not None and path_arg is not None and file_path != path_arg:
        conflict = f"file_path={file_path!r} vs path={path_arg!r}"
    content = args.get("content") if isinstance(args.get("content"), str) else None
    if tool in ("Write", "Edit"):
        return "artifact", file_path or path_arg, content, conflict, \
            "payload.arguments.file_path | payload.arguments.content"
    if tool == "Read":
        return "input", path_arg or file_path, None, conflict, "payload.arguments.path"
    return None


def _event_text(event):
    payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
    text = payload.get("text")
    return text if isinstance(text, str) else ""


def _command_references(command):
    """Input-ish references of a command: whole URLs plus absolute file paths
    carrying an extension.  ``cd`` targets are removed first - they name where
    a command runs, not what it processes - and URL matches are removed too so
    a URL is one token, never host/path fragments."""
    if not command:
        return set()
    refs = set()
    remainder = command
    for m in URL_TOKEN_RE.findall(remainder):
        refs.add(m.rstrip(".,;"))
        remainder = remainder.replace(m, " ")
    for token in PATH_TOKEN_RE.findall(CD_TARGET_RE.sub(" ", remainder)):
        if FILE_EXT_RE.search(token):
            refs.add(token)
    return refs


def _action_record(event):
    payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
    args = payload.get("arguments") if isinstance(payload.get("arguments"), dict) else {}
    command = args.get("command") if isinstance(args.get("command"), str) else None
    tool = _canonical_tool(event.get("tool_name"))
    target = _target_fields(event)
    references = set()
    if command:
        references |= _command_references(command)
    if target is not None and target[1]:
        references.add(target[1])
    return {"event_id": event["event_id"], "sequence": event["sequence"],
            "call_id": event.get("call_id"), "tool": tool, "command": command,
            "role": target[0] if target else None, "path": target[1] if target else None,
            "content": target[2] if target else None, "conflict": target[3] if target else None,
            "references": sorted(references)}


def extract_facts(events, cutoff=None):
    """Traceable candidate facts over the observed prefix (sequence <= cutoff).

    Kinds: ``processing_action``, ``identity``, ``coverage``, ``failed`` /
    ``succeeded`` / ``failure_state``, ``before``, ``supersedes``, ``consumes``,
    ``premise_changed``, ``no_invalidation_observed``.  A missing or conflicting
    recorded field yields a fact with ``confidence="unknown"``, never silence.
    """
    prefix = [e for e in events if cutoff is None or e["sequence"] <= cutoff]
    facts: list[dict] = []
    actions: list[dict] = []
    results_by_call: dict = {}
    user_events: list[dict] = []
    for event in prefix:
        eid, seq, kind = event["event_id"], event["sequence"], event.get("kind")
        if kind == "tool_call":
            record = _action_record(event)
            actions.append(record)
            facts.append(make_fact(
                "processing_action",
                {"action_event_id": eid, "sequence": seq, "tool": record["tool"],
                 "command": record["command"], "call_id": record["call_id"]},
                source_event_ids=[eid], raw_pointer="payload.arguments",
                visible_from_sequence=seq))
            if record["role"] is not None:
                if record["role"] == "artifact" and record["content"] is not None \
                        and not record["path"]:
                    identity = {"scheme": "unknown",
                                "reason": "content recorded without a target path"}
                else:
                    identity = resolve_identity(content=record["content"], path=record["path"],
                                                conflict=record["conflict"])
                confidence = "unknown" if identity["scheme"] == "unknown" else "structural"
                facts.append(make_fact(
                    "identity", {"role": record["role"], "action_event_id": eid,
                                 "identity": identity},
                    source_event_ids=[eid],
                    raw_pointer="payload.arguments.file_path | payload.arguments.content"
                    if record["role"] == "artifact" else "payload.arguments.path",
                    confidence=confidence, visible_from_sequence=seq))
                if confidence == "structural":
                    coverage = {"action_event_id": eid, "identities": [identity], "reason": None}
                else:
                    coverage = {"action_event_id": eid, "identities": [],
                                "reason": identity.get("reason", "target unknown")}
                facts.append(make_fact("coverage", coverage, source_event_ids=[eid],
                                       raw_pointer="payload.arguments", confidence=confidence,
                                       visible_from_sequence=seq))
            else:
                facts.append(make_fact(
                    "coverage",
                    {"action_event_id": eid, "identities": [],
                     "reason": "command-scope coverage is not structurally determinable"},
                    source_event_ids=[eid], raw_pointer="payload.arguments.command",
                    confidence="unknown", visible_from_sequence=seq))
        elif kind == "tool_result":
            success, detail = _result_status(event.get("message_meta"))
            results_by_call[event.get("call_id")] = (event, success, detail)
        elif kind == "user":
            user_events.append({"event_id": eid, "sequence": seq, "text": _event_text(event)})
    for record in sorted(actions, key=lambda r: r["sequence"]):
        entry = results_by_call.get(record["call_id"])
        if entry is None:
            facts.append(make_fact(
                "failure_state",
                {"action_event_id": record["event_id"],
                 "reason": "no recorded result in the observed prefix"},
                source_event_ids=[record["event_id"]], raw_pointer="recorded tool_result absence",
                confidence="unknown", visible_from_sequence=record["sequence"]))
            continue
        result_event, success, detail = entry
        ids = [record["event_id"], result_event["event_id"]]
        visible = max(record["sequence"], result_event["sequence"])
        if success is False:
            facts.append(make_fact(
                "failed", {"action_event_id": record["event_id"],
                           "result_event_id": result_event["event_id"],
                           "error_text": detail.get("error")},
                source_event_ids=ids, raw_pointer="message_meta.details.error | message_meta.isError",
                visible_from_sequence=visible))
        elif success is True:
            facts.append(make_fact(
                "succeeded", {"action_event_id": record["event_id"],
                              "result_event_id": result_event["event_id"]},
                source_event_ids=ids, raw_pointer="message_meta.details.status | message_meta.isError",
                visible_from_sequence=visible))
        else:
            facts.append(make_fact(
                "failure_state",
                {"action_event_id": record["event_id"], "reason": "result status not recorded"},
                source_event_ids=ids, raw_pointer="message_meta", confidence="unknown",
                visible_from_sequence=visible))
    ordered = sorted(actions, key=lambda r: r["sequence"])
    for prev, nxt in zip(ordered, ordered[1:]):
        facts.append(make_fact(
            "before", {"earlier_event_id": prev["event_id"], "later_event_id": nxt["event_id"]},
            source_event_ids=[prev["event_id"], nxt["event_id"]], raw_pointer="recorded sequence",
            visible_from_sequence=nxt["sequence"]))
    writes_by_path: dict[str, list[dict]] = {}
    for record in ordered:
        if record["role"] == "artifact" and record["path"]:
            writes_by_path.setdefault(record["path"], []).append(record)
    for record in ordered:
        if record["role"] != "input" or not record["path"]:
            continue
        prior = [w for w in writes_by_path.get(record["path"], [])
                 if w["sequence"] < record["sequence"]]
        if not prior:
            continue
        latest = max(prior, key=lambda w: w["sequence"])
        facts.append(make_fact(
            "consumes",
            {"consumer_event_id": record["event_id"], "write_event_id": latest["event_id"],
             "path": record["path"]},
            source_event_ids=[record["event_id"], latest["event_id"]],
            raw_pointer="payload.arguments.path | payload.arguments.file_path",
            visible_from_sequence=record["sequence"]))
    for path, writes in sorted(writes_by_path.items()):
        for earlier, later in zip(writes, writes[1:]):
            facts.append(make_fact(
                "supersedes",
                {"later_event_id": later["event_id"], "earlier_event_id": earlier["event_id"],
                 "path": path,
                 "earlier_content_sha256": resolve_identity(content=earlier["content"])
                 .get("content_sha256"),
                 "later_content_sha256": resolve_identity(content=later["content"])
                 .get("content_sha256")},
                source_event_ids=[earlier["event_id"], later["event_id"]],
                raw_pointer="payload.arguments.file_path", visible_from_sequence=later["sequence"]))
    referenced_tokens = sorted({t for r in ordered for t in r["references"]})
    for token in referenced_tokens:
        consumers = [r for r in ordered
                     if token in r["references"]
                     and not (r["role"] == "artifact" and r["path"] == token)]
        invalidators = [r for r in ordered if r["role"] == "artifact" and r["path"] == token]
        user_refs = [u for u in user_events if token in u["text"]]
        for first, second in zip(consumers, consumers[1:]):
            between_writes = [w for w in invalidators
                              if first["sequence"] < w["sequence"] < second["sequence"]]
            between_users = [u for u in user_refs
                             if first["sequence"] < u["sequence"] < second["sequence"]]
            sources = [first["event_id"], second["event_id"]]
            visible = max(first["sequence"], second["sequence"])
            if between_writes or between_users:
                invalidating = (between_writes + between_users)[0]
                kind_of = "write" if invalidating in between_writes else "user_input"
                source_id = invalidating["event_id"] if kind_of == "write" \
                    else invalidating["event_id"]
                visible = max(visible, invalidating["sequence"])
                sources.append(source_id)
                facts.append(make_fact(
                    "premise_changed",
                    {"identity": {"scheme": "path", "path": token, "version": None},
                     "between_event_ids": [first["event_id"], second["event_id"]],
                     "invalidating_event_id": source_id, "invalidation_kind": kind_of},
                    source_event_ids=sources, raw_pointer="payload.arguments.file_path | payload.text",
                    visible_from_sequence=visible))
            else:
                facts.append(make_fact(
                    "no_invalidation_observed",
                    {"identity": {"scheme": "path", "path": token, "version": None},
                     "between_event_ids": [first["event_id"], second["event_id"]],
                     "limitation": NO_INVALIDATION_LIMITATION},
                    source_event_ids=[first["event_id"], second["event_id"]],
                    raw_pointer="payload.arguments", visible_from_sequence=visible,
                    limitations=[NO_INVALIDATION_LIMITATION]))
    return facts


def load_bundle_run_ids(data) -> list[str]:
    """Allowlist run ids from the frozen handoff, with its content hash verified."""
    handoff = json.loads((Path(data) / "handoff.json").read_text(encoding="utf-8"))
    content = handoff.get("content")
    if not isinstance(content, dict) or content_sha256(content) != handoff.get("content_sha256"):
        raise ValueError("handoff.json content_sha256 does not match its content")
    return sorted(content.get("allowlist", []))


def load_run_events(data, run_id) -> list[dict]:
    path = Path(data) / "packets" / run_id / "events.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _rule_applicable(rule, graph):
    """Each rule replays only over records that could ever match it; anything
    else is not_applicable, never a silent drop."""
    tools = {a["tool"] for a in graph["actions"]}
    if rule == RULE_P6_B_R1_SUPERSEDED_WRITE:
        return bool(tools & {"Write", "Edit"})
    return "Bash" in tools  # P5-C and A-r2 read the command stream


def run_replay(data, out, cards_path=None) -> dict:
    """Replay every implemented rule over every allowlist run.  Runs are never
    dropped: a run without applicable actions is not_applicable, an undecidable
    prefix is unknown - all retained in the output."""
    run_ids = load_bundle_run_ids(data)
    cards_note = None
    if cards_path is not None:
        raw = Path(cards_path).read_bytes()
        cards_note = {"cards_path": str(cards_path), "cards_sha256": hashlib.sha256(raw).hexdigest()}
    rows = []
    for run_id in run_ids:
        events = load_run_events(data, run_id)
        graph = build_graph(events)
        for rule in RULES:
            if not _rule_applicable(rule, graph):
                reason = ("no recorded write/edit actions" if rule == RULE_P6_B_R1_SUPERSEDED_WRITE
                          else "no recorded Bash/exec actions")
                rows.append({"run_id": run_id, "rule_id": rule, "status": "not_applicable",
                             "hits": [], "unknown": [], "notes": [reason],
                             "needs_semantic_fact": False})
                continue
            result = match_prefix(events, None, rule)
            rows.append(dict(result, run_id=run_id))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "prefix_replay.jsonl"
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"replay": str(path), "runs": len(run_ids), "rows": len(rows),
               "by_status": {}}
    for row in rows:
        summary["by_status"][row["status"]] = summary["by_status"].get(row["status"], 0) + 1
    if cards_note:
        summary["cards"] = cards_note
    (out / "replay_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
    return summary


# --- existing-type expansion (phase 7) ---------------------------------------------------------
#
# The pinned engine's shared detectors (replayed by replay_detect.py) are the
# already-existing-type evidence channel.  Their hits are review leads, never
# admitted instances (``enters_instance_library=false``): this deliverable only
# re-keys them onto the taxonomy's small-class ids so the existing-type
# expansion stays machine-verifiable and separate from new-candidate
# instances.  Semantic review is not replaced.

DETECTOR_TYPE_MAP = {
    "repetition_read": "A.1",
    "zero_info_repeat": "A.2",
    "idle_loop": "A.4",
    "zero_info_undo": "B.1",
    "verification_gap": "B.2",
    "blind_retry": "C.1",
}


def write_existing_type_deliverables(detector_hits_path, out, engine_commit=None, runs=None) -> dict:
    """Map engine detector hits onto existing small-class ids and write
    ``existing_type_instances.jsonl`` (grouped by type_id+task_id, i.e. deduped
    by task per type) plus ``existing_type_summary.json`` (zero counts are
    reported honestly with the input scope)."""
    path = Path(detector_hits_path)
    hits = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()] if path.exists() else []
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
    grouped = {}
    unmapped = {}
    for hit in hits:
        type_id = DETECTOR_TYPE_MAP.get(hit.get("detector"))
        if type_id is None:
            name = hit.get("detector") or "unattributed"
            unmapped[name] = unmapped.get(name, 0) + 1
            continue
        key = (type_id, hit.get("task_id"), hit.get("run_id"))
        row = grouped.setdefault(key, {"type_id": type_id, "task_id": hit.get("task_id"),
                                       "run_id": hit.get("run_id"), "event_ids": [],
                                       "hit_ids": [], "limitations": [],
                                       "detectors": sorted({hit.get("detector")}),
                                       "support": hit.get("support"),
                                       "review_status": "lead",
                                       "review_note": "engine detector lead "
                                                      "(enters_instance_library=false); "
                                                      "semantic review is not replaced",
                                       "source_hash": source_hash})
        for eid in hit.get("member_event_ids") or []:
            if eid not in row["event_ids"]:
                row["event_ids"].append(eid)
        if hit.get("hit_id") not in row["hit_ids"]:
            row["hit_ids"].append(hit.get("hit_id"))
        for lim in hit.get("limitations") or []:
            if lim not in row["limitations"]:
                row["limitations"].append(lim)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = sorted(grouped.values(), key=lambda r: (r["type_id"], r["task_id"] or ""))
    with open(out / "existing_type_instances.jsonl", "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    by_type = {}
    for row in rows:
        entry = by_type.setdefault(row["type_id"], {"hits": 0, "tasks": 0, "review_status": "lead"})
        entry["hits"] += len(row["hit_ids"])
        entry["tasks"] += 1
    zero_count = not rows
    summary = {"input": {"detector_hits": str(path), "detector_hits_sha256": source_hash,
                         "engine_commit": engine_commit, "runs": runs},
               "by_type": by_type,
               "unmapped_detectors": unmapped,
               "zero_count": zero_count,
               "zero_explanation": "no engine-detector hits in the input range, or every hit was "
                                   "unmapped; the input scope is recorded above"
                                   if zero_count else None,
               "note": "existing-type instances stay review leads until semantic review; they "
                       "never mix with new-candidate instances"}
    (out / "existing_type_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, help="phase-one bundle directory (read-only)")
    parser.add_argument("--out", required=True, help="phase-five output directory for replay results")
    parser.add_argument("--cards", default=None, help="candidate_cards.jsonl to record as provenance")
    parser.add_argument("--replay", action="store_true", help="replay implemented rules over allowlist runs")
    parser.add_argument("--existing-types", default=None, metavar="DETECTOR_HITS",
                        help="detector_hits.jsonl from replay_detect.py: write the existing-type "
                             "expansion deliverables into --out")
    parser.add_argument("--engine-commit", default=None, help="pinned engine commit, recorded as provenance")
    parser.add_argument("--runs", type=int, default=None, help="allowlist size, recorded as provenance")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    if not args.replay and not args.existing_types:
        parser.error("nothing to do: pass --replay and/or --existing-types")
        return 2
    summary = {}
    if args.replay:
        summary.update(run_replay(args.data, args.out, args.cards))
    if args.existing_types:
        summary["existing_types"] = write_existing_type_deliverables(
            args.existing_types, args.out, engine_commit=args.engine_commit, runs=args.runs)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
