"""Observed operation facts and past-only prerequisite specification edges.

This layer never changes legacy outcomes or legacy edges. Semantic extraction
is confined to semantics; relationships compare explicit graph facts.
"""

from __future__ import annotations

import hashlib
import json
import math
import posixpath
import re
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from src.engine import settings
from src.engine.modeling.graph.edges import CausalEdge
from src.engine.semantics.known_premise import (
    _GENERIC_ERROR_WORDS,
    call_facts,
    ishuman,
    nonpath_tokens,
    normalized_path,
    object_violation,
    rawtext,
    schema_facts,
    subject_components,
)

# Form classes that carry no element payload: the same class rejects many
# different calls, so K9 treats them as repeats only when the retried element
# (a shared arg/command token or a failure-named element) repeats too.
_GENERIC_FORMS = {
    "worktree_guard", "shell_equals", "range",
    # Guard classes that reject whatever element the call carried; the
    # repeated element, not the class name, is the rejected form.
    "read_required", "hook_failed",
}
_GENERIC_FORM_PREFIX = ("shell_glob", "path:", "required:")

# RQ1_K9_ENV_FOCUS: shell wrappers print the same banner on every result
# ("Script completed", "Script failed"), so it lands in every failure focus
# and substring-matches unrelated failures.  It is transport text, not the
# failure's own words — the same reason _FOCUS_WRAPPER drops "Command exited".
_K9_FOCUS_ENVELOPE = re.compile(
    r"(?i)\b(?:script|command|task)\s+(?:completed|failed|finished|succeeded)\b")


def _k9_clean_focus(text):
    return re.sub(r"\s+", " ", _K9_FOCUS_ENVELOPE.sub(" ", text or "")).strip()


# RQ1_K9_AMBIENT_EVID: tokens the environment itself supplies — the working
# directory's path words, the invoked program, dates and uuid fragments —
# repeat across *unrelated* calls in the same cwd, so they cannot evidence
# that two failures share a rejected element.  Only the task's own concrete
# words (a missing file, a parameter name, an object id) can.
_K9_PROGRAM_WORDS = {
    "python", "python3", "node", "nodejs", "npm", "npx", "pnpm", "yarn",
    "bun", "deno", "pytest", "vitest", "jest", "playwright", "bash",
    "zsh", "fish", "sh", "pwsh", "powershell", "cmd", "git", "cargo",
    "rustc", "go", "java", "ruby", "php", "perl", "docker", "kubectl",
    "curl", "wget", "ssh", "scp", "rsync", "tar", "zip", "unzip", "jq",
    "grep", "rg", "ag", "ack", "find", "fd", "ls", "cat", "head",
    "tail", "sed", "awk", "echo", "printf", "cd", "pwd", "mkdir", "rm",
    "cp", "mv", "touch", "chmod", "chown", "ln", "which", "whereis",
    "env", "export", "source", "exec", "eval", "xargs", "tee", "sort",
    "uniq", "wc", "diff", "patch", "make", "cmake", "ninja", "mvn",
    "gradle", "tsc", "tsx", "esbuild", "vite", "webpack", "eslint",
    "prettier", "mise", "asdf", "uv", "pip", "pip3", "pipx", "conda",
    "timeout", "time", "nice", "nohup", "sudo", "su", "exit", "test",
}
_K9_AMBIENT_WORDS = _K9_PROGRAM_WORDS | {
    "completed", "complete", "failed", "finished", "running", "output",
    "result", "results", "status", "error", "warning", "info", "debug",
    "assets", "background", "chat", "session", "context", "history",
    "workspace", "worktree", "worktrees", "project", "projects", "repo",
    "source", "sources", "build", "dist", "target", "debug", "release",
    "node_modules", "vendor", "public", "static", "assets", "docs",
    "scripts", "tests", "test", "spec", "fixtures", "samples", "demo",
    "tmp", "temp", "cache", "home", "users", "user", "root", "admin",
    # Conventional-commit type words and VCS boilerplate: they repeat inside
    # commit messages of unrelated changes, naming no rejected element.
    "chore", "feat", "fix", "docs", "style", "refactor", "perf", "revert",
    "merge", "commit", "branch", "push", "pull", "fetch", "checkout",
}
# A pure-digit run long enough to be a date/timestamp, or a short hex word
# that is only a fragment of a longer id (uuid tail), repeats ambiently.
_K9_AMBIENT_SHAPE = re.compile(r"^(?:\d{6,}|[0-9a-f]{4,8})$")


def _k9_ambient_tokens(record):
    ambient = set(_K9_AMBIENT_WORDS)
    command = (record.get("command") or "").strip()
    if command:
        ambient.add(
            command.split()[0].casefold().rsplit("/", 1)[-1].rsplit("\\", 1)[-1])
    for field in ("cwd", "resolved_cwd"):
        for comp in re.split(r"[/\\]", str(record.get(field) or "").casefold()):
            if len(comp) >= 3:
                ambient.add(comp)
                ambient.update(
                    w for w in re.split(r"[^a-z0-9_.]+", comp) if len(w) >= 3)
    for path in record.get("resource_key") or []:
        # Only the directory portion is environmental; the basename may be
        # the very element the failure names.
        for comp in str(path).replace("\\", "/").split("/")[:-1]:
            if len(comp) >= 3:
                ambient.add(comp.casefold())
    return ambient


def _k9_drop_ambient(tokens, ambient):
    return {
        t for t in tokens
        if t.casefold() not in ambient and not _K9_AMBIENT_SHAPE.match(t)
    }


def _k9_focus_tokens(record):
    # The failure's own words are task evidence even when they repeat a cwd
    # component: "artifacts" in /home/runner/workspace/artifacts is ambient,
    # "artifacts" inside the error message is the rejected element.
    text = " ".join(
        str(record.get(field) or "")
        for field in ("error_focus", "error_normalized", "missing_subject")
    ).casefold()
    return {t for t in re.split(r"[^a-z0-9_]+", text) if len(t) >= 3}

# Recorded scope declarations ("write them only in: <dir>") are contract
# premises: a later failed call whose path lies outside the declared roots was
# already known to violate them; no earlier refusal is required.
WRITE_SCOPE = re.compile(
    r"(?i)(?:write|create|creates|modify|modifies|save|saves|update|updates|add)"
    r"\w*\s+\w+\s+only in:?\s+([^\s.]+(?:\.[^\s.]+)*)"
)
OUTSIDE_SCOPE = re.compile(r"outside the \S+ director", re.I)

KNOWN_PREMISE_KEYS = frozenset(
    {
        "known_premise_facts",
        "record_failed",
        "failure_evidence",
        "error_kind",
        "culprit_field",
        "culprit_form",
        "missing_subject",
        "completed_at",
        "environment_failure",
        "tool_contract",
        "content_version",
        "range_start",
        "range_end",
        "complete",
        "total_lines",
        "entries_complete",
        "resolved_cwd",
        "execution_scope",
        "resource_key",
        "restriction_kind",
        "affected_scope",
        "required_transition",
        "object_id",
        "state_at",
        "exists",
        "entry_type",
        "state",
        "object_type",
        "payment_method_ids",
        "passenger_count",
        "syntax_context",
        "premise_scope",
        "failure_cause",
        "executed",
    }
)


def _encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _stable(prior, current, records, resets, *, resource="", mode="resource"):
    lo, hi = prior["completed_at"], current["request_at"]
    if any(lo < position < hi for position in resets):
        return False
    for other in records:
        if not lo < other["request_at"] < hi:
            continue
        if other["record_failed"] is True:
            continue
        if mode == "contract":
            if other["repair_events"]:
                return False
        elif mode == "retry":
            if other["state_change"] or other["async_probe"]:
                return False
        elif resource:
            if resource in other["resource_key"] and other["state_change"]:
                return False
            basename = resource.rsplit("/", 1)[-1]
            command = other["command"].replace("\\", "/")
            if command and (
                resource in command or (len(basename) > 3 and basename in command)
            ):
                return False
    return True


def _attach(node, facts):
    node.entity_keys["known_premise_facts"] = _encode(facts)
    for key in KNOWN_PREMISE_KEYS - {"known_premise_facts", "tool_contract"}:
        if key in facts:
            node.entity_keys[key] = _encode(facts[key])


def _fact_input_key(value) -> tuple:
    """Freeze observed values without discarding mapping order or container type."""
    kind = type(value)
    if kind is dict:
        return kind, tuple((_fact_input_key(k), _fact_input_key(v)) for k, v in value.items())
    if kind is list or kind is tuple:
        return kind, tuple(_fact_input_key(item) for item in value)
    if kind in (str, int, bool, type(None)):
        return kind, value
    if kind is float and math.isfinite(value):
        return kind, value.hex()
    raise TypeError("unsupported call fact input")


def _may_read_external_source(results) -> bool:
    """Return True when completion_flag may read an external mutable Copilot log."""
    for result in results:
        if not isinstance(result, dict):
            return True
        if rawtext(result):
            continue
        source_ref = result.get("source_ref")
        if isinstance(source_ref, dict):
            path = Path(str(source_ref.get("path") or ""))
            if (
                path.suffix == ".jsonl"
                and "Copilot CLI" in str(path)
                and isinstance(source_ref.get("record_index"), int)
            ):
                return True
    return False


def _cached_call_facts(cache, call_id, request, results, cwd, *, source=None):
    """Reuse one raw result per call, before history-dependent evidence is added.

    The key includes the effective request, ordered results and inherited cwd.
    Unsupported values and external-file readback paths use the original
    extraction without caching. Graph construction gets an independent copy on
    hits so later evidence updates cannot change it.

    ``cache`` is the builder's own write-through mapping.  ``source`` is an
    optional read-only mapping of the same shape (``call_id -> (key, raw
    facts)``).  A hit in ``source`` is deep-copied and never written, evicted
    or otherwise mutated, so the source may alias another builder's cache.
    """
    if (cache is None and source is None) or _may_read_external_source(results):
        if cache is not None:
            cache.pop(call_id, None)
        return call_facts(request, results, cwd)
    try:
        key = _fact_input_key((request, results, cwd))
    except (TypeError, RecursionError):
        return call_facts(request, results, cwd)
    if cache is not None:
        entry = cache.get(call_id)
        if entry is not None and entry[0] == key:
            try:
                return deepcopy(entry[1])
            except Exception:  # pragma: no cover - defensive: fall back to a recompute
                cache.pop(call_id, None)
    if source is not None:
        entry = source.get(call_id)
        if entry is not None and entry[0] == key:
            try:
                return deepcopy(entry[1])
            except Exception:  # pragma: no cover - defensive: recompute, never mutate
                pass
    facts = call_facts(request, results, cwd)
    if cache is not None:
        try:
            cache[call_id] = (key, deepcopy(facts))
        except Exception:  # pragma: no cover - defensive: keep the uncached result
            cache.pop(call_id, None)
    return facts


def add_known_premise_facts(
    graph, events, *, session_id, dialect, cwd=None, schema=None, calls=None,
    cache=None, source=None,
):
    """Materialize facts, then connect still-valid observations to failed calls.

    ``cache`` is an optional builder-owned mapping ``call_id -> (key, raw facts)``
    used only to avoid re-extracting identical ``call_facts`` inputs.  ``source``
    is an optional read-only mapping of the same shape: matching entries are
    reused by copy, never written or evicted, so a private projection can read
    a confirmed builder's cache without sharing mutable evidence.  All
    history-dependent reconstruction below it still runs in full.
    """
    if not events:
        return
    results = {}
    resets = []
    contract_resets = []
    scope_decl = []
    for position, event in enumerate(events):
        if event.kind in ("context_reset", "context_trim"):
            scope_decl = []
        if event.kind == "message" and event.role in ("system", "user", "assistant"):
            declared_text = event.visible_text or event.content or ""
            if "<state_info" not in declared_text:
                roots = [root.rstrip(".;") for root in WRITE_SCOPE.findall(declared_text)]
                if roots:
                    scope_decl.append((event.order_key, event, roots))
        if event.kind == "tool_result" and event.call_id:
            results.setdefault(event.call_id, []).append((event.order_key, event))
        elif event.kind in ("context_reset", "context_trim") or ishuman(asdict(event)):
            resets.append(event.order_key)
            if event.kind in ("context_reset", "context_trim") or re.search(
                r"(?is)(?:tool|schema|工具|参数定义|参数约束).{0,100}(?:upgrad|updat|更新|升级)"
                r"|(?:upgrad|updat|更新|升级).{0,100}(?:tool|schema|工具|参数定义|参数约束)"
                r"|(?:schema|tool definition|工具定义|参数定义|参数约束).{0,100}(?:chang|修改)"
                r"|(?:chang|修改).{0,100}(?:schema|tool definition|工具定义|参数定义|参数约束)",
                str(event.content or ""),
            ):
                contract_resets.append(event.order_key)
    records = []
    current_cwd = cwd
    for position, event in enumerate(events):
        if event.kind != "tool_call" or not event.call_id:
            continue
        node_id = dialect.node("tool-execution", f"{session_id}:{event.call_id}")
        node = graph.nodes.get(node_id)
        if node is None:
            continue
        paired = results.get(event.call_id, [])
        request = asdict(event)
        indexed = (calls or {}).get(event.call_id)
        if indexed is not None:
            for field in ("tool_name_raw", "arguments", "arguments_raw"):
                if request.get(field) is None:
                    request[field] = getattr(indexed, field, None)
        facts = _cached_call_facts(
            cache,
            event.call_id,
            request,
            [asdict(result) for _, result in paired],
            current_cwd,
            source=source,
        )
        facts.update(
            request_at=event.order_key,
            completed_at=max((at for at, _ in paired), default=event.order_key),
            batch_id=event.batch_id,
            node_id=node_id,
            result_nodes=[
                dialect.node("tool-result", f"{session_id}:{result.event_id}")
                for _, result in paired
            ],
        )
        facts["state_at"] = facts["completed_at"]
        facts["evidence_node"] = facts["result_nodes"][-1] if paired else node_id
        # A missing result is never an observed failed operation.
        if not paired:
            facts["record_failed"] = None
        records.append(facts)
        if facts["cwd_transition"]:
            current_cwd = facts["next_cwd"]

    # Reconstruct full versions through successful structured edits. A failed edit
    # does not invalidate the previous version; partial reads never supply a full one.
    versions = {}
    for current in records:
        paths = current["resource_key"]
        if len(paths) != 1:
            continue
        path = paths[0]
        if (
            current["content_version"] is None
            and current["record_failed"] is False
            and current["changes"]
            and path in versions
        ):
            prior = versions[path]
            if _stable(prior, current, records, resets, resource=path):
                text = prior["content_version"]
                for old, new in current["changes"]:
                    count = text.count(old) if old else 0
                    replace_all = (
                        current["arguments"].get("replace_all") is True
                        or current["arguments"].get("replaceAll") is True
                    )
                    if count != 1 and not (replace_all and count > 0):
                        break
                    text = text.replace(old, new, -1 if replace_all else 1)
                else:
                    current["content_version"] = text
                    current["complete"] = True
                    current["total_lines"] = len(text.splitlines())
        if current["content_version"] is not None:
            versions[path] = current

    # A successful write to a resource a failure named is the agent's answer
    # to that rejection: a later retry works on changed state, so it is a new
    # attempt, not the same rejected form tried again. Only writes count —
    # reads inspect the named element without changing it. The resource is
    # matched by the write path's basename equalling a filename the failure
    # body printed anywhere (the focus truncates before failing-test
    # footers): a shared directory name ("callisto" in the worktree path)
    # proves nothing about which file the failure concerned.
    named_writes = [
        (
            rec["completed_at"],
            {
                str(path).replace("\\", "/").rsplit("/", 1)[-1].casefold()
                for path in rec["resource_key"]
            },
        )
        for rec in records
        if rec["record_failed"] is False
        and rec["resource_key"]
        and (
            rec["changes"]
            or rec["tool_identity"].lower()
            in ("write", "write_file", "write_to_file", "create_file")
            or "apply_patch" in (rec["command"] or "")
            or re.search(r"(?<![=>])>{1,2}(?![=>&])|sed\s+-i", rec["command"] or "")
        )
    ]

    # The rejection is about the call's own shape, not outside state, so no
    # write elsewhere can answer it — the retry still repeats the same form.
    _FORM_ERROR_KINDS = frozenset({
        "form", "restriction", "capability", "read_required", "stale_read",
        "replace_absent", "replace_multiple",
    })

    def _answered(prior, current):
        if prior["error_kind"] in _FORM_ERROR_KINDS:
            return False
        named = set(prior.get("error_files") or ())
        return bool(named) and any(
            prior["completed_at"] < at < current["request_at"]
            and bool(basenames & named)
            for at, basenames in named_writes
        )

    for facts in records:
        _attach(graph.nodes[facts["node_id"]], facts)
        for result_id in facts["result_nodes"]:
            if result_id in graph.nodes:
                _attach(graph.nodes[result_id], facts)

    # A stream with no behavior node (e.g. only a context compaction record)
    # has nothing to attach definitions to or connect.
    if not graph.nodes:
        return
    # Definitions are attached to an existing node so legacy topology is unchanged.
    schema_node = min(graph.nodes.values(), key=lambda node: node.when_start)
    schema_node.entity_keys["tool_contract"] = _encode(schema or [])

    def add(current, criterion, prior, kind, key, **attributes):
        source = prior["evidence_node"] if prior is not None else schema_node.node_id
        target = current["node_id"]
        detail = dict(
            criterion=criterion,
            premise_kind=kind,
            premise_key=key,
            evidence_node=source,
            valid=True,
            **attributes,
        )
        token = hashlib.sha256(
            _encode([source, target, detail]).encode("utf-8")
        ).hexdigest()
        edge = CausalEdge(
            edge_id=f"known-premise:{token}",
            source_node_id=source,
            target_node_id=target,
            edge_type="feedback",
            subkind="known_premise",
            rule_id="known_premise:v1",
            evidence="content",
            source_confidence="deterministic",
            confidence=1.0,
            direction_reason=f"{criterion}: {kind}",
            evidence_keys=["known_premise_facts"],
            session_id=session_id,
            attributes=detail,
        )
        if not graph.spec_edges._has_edge(edge.edge_id):
            graph.spec_edges.add(edge)

    for index, current in enumerate(records):
        if current["record_failed"] is not True or current["environment_failure"]:
            continue
        reason = current["error_kind"]
        subject = current["missing_subject"]
        form = current["culprit_form"]
        prior_records = [
            prior
            for prior in records[:index]
            if prior["completed_at"] < current["request_at"]
            and not (current["batch_id"] and prior["batch_id"] == current["batch_id"])
            and not any(
                prior["completed_at"] < pos < current["request_at"] for pos in resets
            )
        ]
        # A new task does not supply a missing required parameter or change a
        # tool's input contract. Keep this fact distinct from permissions,
        # resource versions and business states, whose user resets remain below.
        if reason == "form" and form.startswith("required:") and not current["excluded_form"]:
            for prior in reversed(records[:index]):
                if (prior["completed_at"] < current["request_at"]
                        and not (current["batch_id"] and prior["batch_id"] == current["batch_id"])
                        and prior["record_failed"] is True and not prior["environment_failure"]
                        and prior["tool_identity"] == current["tool_identity"]
                        and prior["execution_scope"] == current["execution_scope"]
                        and prior["error_kind"] == "form" and prior["culprit_form"] == form
                        and any(prior["completed_at"] < pos < current["request_at"] for pos in resets)
                        and _stable(prior, current, records, contract_resets, mode="contract")):
                    add(current, "K3", prior, "culprit_form", form,
                        premise_scope="tool_parameter_contract")
        # K9 (alg-1114): this failed call repeats a rejected form the same tool
        # already named — across user turns and unrelated state changes, as
        # long as no reset or tool-contract change invalidated the rejection.
        # A failure that names nothing cannot evidence a rejected form; a
        # runtime failure may still repeat one only through the verbatim +
        # shared-element channel below.
        # A failure classified 'outcome' is a check result (a failed test, an
        # assertion), not a rejection of the call's form — K9 needs a
        # rejection on both sides to call the retry a repeated rejected form.
        names_current = bool(
            (form or subject or current["error_named"])
            and current["error_kind"] != "outcome"
        )
        if names_current:
            for prior in reversed(records[:index]):
                if not (
                    prior["completed_at"] < current["request_at"]
                    and not (
                        current["batch_id"]
                        and prior["batch_id"] == current["batch_id"]
                    )
                    and prior["record_failed"] is True
                    and not prior["environment_failure"]
                    and prior["tool_identity"] == current["tool_identity"]
                    and prior["resolved_cwd"] == current["resolved_cwd"]
                    and prior["execution_scope"] == current["execution_scope"]
                    and prior["error_kind"] != "outcome"
                    and (
                        prior["culprit_form"]
                        or prior["missing_subject"]
                        or prior["error_named"]
                    )
                    and not any(
                        prior["completed_at"] < pos < current["request_at"]
                        for pos in contract_resets
                    )
                ):
                    continue
                if _answered(prior, current):
                    continue
                earlier_focus, focus = prior["error_focus"], current["error_focus"]
                if settings.enabled("RQ1_K9_ENV_FOCUS"):
                    earlier_focus = _k9_clean_focus(earlier_focus)
                    focus = _k9_clean_focus(focus)

                def _tokens(record):
                    # Argument *values* and the command text carry the
                    # rejected element; argument key names do not.
                    args = record["arguments"] or {}
                    text = (
                        " ".join(str(v) for v in args.values())
                        + " "
                        + (record["command"] or "")
                    ).casefold()
                    return {
                        t
                        for t in re.split(r"[^a-z0-9_]+", text)
                        if len(t) >= 4
                    }

                # A bare focus token must be carried by both calls; a missing
                # root the subject names need only the current call to carry
                # it — the prior error already attests the path.
                named = (
                    (
                        nonpath_tokens(earlier_focus)
                        & nonpath_tokens(focus)
                        & _tokens(current)
                        & _tokens(prior)
                    )
                    | (
                        subject_components(prior["missing_subject"])
                        & subject_components(subject)
                        & _tokens(current)
                    )
                ) - _GENERIC_ERROR_WORDS
                named_ok = bool(
                    named
                    and (
                        any(len(t) >= 8 for t in named)
                        or (
                            len(named) >= 2
                            and all(len(t) >= 6 for t in named)
                            and any(
                                "_" in t or any(c.isdigit() for c in t)
                                for t in named
                            )
                        )
                    )
                )
                shared = set(prior["rejected_elements"]) & set(
                    current["rejected_elements"]
                )
                if settings.enabled("RQ1_K9_AMBIENT_EVID"):
                    ambient = (
                        _k9_ambient_tokens(prior) | _k9_ambient_tokens(current)
                    ) - (
                        _k9_focus_tokens(prior) | _k9_focus_tokens(current)
                    )
                    named = _k9_drop_ambient(named, ambient)
                    shared = _k9_drop_ambient(shared, ambient)
                    named_ok = bool(
                        named
                        and (
                            any(len(t) >= 8 for t in named)
                            or (
                                len(named) >= 2
                                and all(len(t) >= 6 for t in named)
                                and any(
                                    "_" in t or any(c.isdigit() for c in t)
                                    for t in named
                                )
                            )
                        )
                    )
                # The same error text alone is not a rejected form — a
                # concrete element the call carries must repeat too, or any
                # two same-text failures would look identical.
                shared_strong = any(
                    len(t) >= 8 or "_" in t or any(c.isdigit() for c in t)
                    for t in shared
                )
                # Two failures that each print filename-shaped names and name
                # different ones rejected different elements — identical
                # truncated focus and shared boilerplate do not bridge that.
                files_conflict = bool(
                    prior.get("error_files")
                    and current.get("error_files")
                    and not (
                        set(prior["error_files"]) & set(current["error_files"])
                    )
                )
                if (
                    earlier_focus
                    and focus
                    and (earlier_focus in focus or focus in earlier_focus)
                    and (shared_strong or named_ok)
                    and not files_conflict
                ):
                    add(current, "K9", prior, "error_focus", focus[:120])
                    break
                if prior["error_kind"] != reason:
                    continue
                if form and prior["culprit_form"] == form:
                    # A form class that names no element (a shell-shape guard,
                    # a worktree boundary) rejects many different calls; the
                    # retried element is what makes it the same form.
                    generic = form in _GENERIC_FORMS or form.startswith(
                        _GENERIC_FORM_PREFIX
                    )
                    if not generic or shared_strong or named_ok:
                        add(current, "K9", prior, "culprit_form", form)
                        break
                if subject and prior["missing_subject"] == subject:
                    add(current, "K9", prior, "missing_subject", subject)
                    break
                prior_norm, cur_norm = (
                    prior["error_normalized"], current["error_normalized"]
                )
                if settings.enabled("RQ1_K9_ENV_FOCUS"):
                    prior_norm = _k9_clean_focus(prior_norm)
                    cur_norm = _k9_clean_focus(cur_norm)
                if prior_norm == cur_norm and (prior_norm or shared):
                    ok = named_ok or (
                        reason == "capability" and prior_norm
                    )
                    if ok:
                        add(
                            current, "K9", prior, "error_normalized",
                            prior["error_normalized"][:120],
                        )
                        break
                    continue
                if named_ok:
                    add(current, "K9", prior, "named_element", sorted(named)[0])
                    break
        # A declared write scope ("write them only in: <dir>") binds the call
        # itself: a failed write outside every declared root needed no refusal.
        if reason == "restriction" and current["resource_key"] and scope_decl and (
            form == "plan_directory" or OUTSIDE_SCOPE.search(current["error_normalized"])
        ):
            declared = [d for d in scope_decl if d[0] < current["request_at"]]
            roots = [normalized_path(root) for _, _, rs in declared for root in rs]
            outside = [
                path
                for path in current["resource_key"]
                if not any(
                    path == root or path.startswith(root.rstrip("/") + "/")
                    for root in roots
                )
            ]
            if declared and outside:
                source = dialect.node(
                    "prompt", f"{session_id}:{declared[-1][1].event_id}"
                )
                if source not in graph.nodes:
                    source = schema_node.node_id
                add(
                    current,
                    "K7",
                    {"evidence_node": source},
                    "write_scope",
                    min(outside),
                    declared_roots=roots,
                )
        for prior in reversed(prior_records):
            common = set(current["resource_key"]) & set(prior["resource_key"])
            same_tool = current["tool_identity"] == prior["tool_identity"]
            if prior["record_failed"] is True and not prior["environment_failure"]:
                if (
                    reason in ("missing_resource", "missing_program")
                    and prior["error_kind"] == reason
                    and subject
                    and subject == prior["missing_subject"]
                    and (
                        reason != "missing_program"
                        or current["execution_scope"] == prior["execution_scope"]
                    )
                    and not current["async_probe"]
                    and not current["fallback_probe"]
                    and _stable(prior, current, records, resets, resource=subject)
                ):
                    add(current, "K1", prior, reason, subject)
                if (
                    reason == "missing_resource"
                    and subject
                    and subject in prior["resource_key"]
                    and prior["creation_write"]
                    and not current["fallback_probe"]
                    and not current["async_probe"]
                    and _stable(prior, current, records, resets, resource=subject)
                ):
                    add(current, "K1", prior, "failed_creation", subject)
                if (
                    reason == "form"
                    and prior["error_kind"] == reason
                    and same_tool
                    and form
                    and form == prior["culprit_form"]
                    and not current["excluded_form"]
                    and _stable(prior, current, records, resets, mode="contract")
                ):
                    add(current, "K3", prior, "culprit_form", form)
                if (
                    reason == "restriction"
                    and prior["error_kind"] == reason
                    and form
                    and form == prior["culprit_form"]
                    and not current["excluded_restriction"]
                    and _stable(prior, current, records, resets, mode="contract")
                ):
                    add(current, "K4", prior, "restriction_kind", form)
                if (
                    reason in ("read_required", "stale_read")
                    and prior["error_kind"] == reason
                    and same_tool
                    and (
                        reason == "read_required" or subject == prior["missing_subject"]
                    )
                    and _stable(prior, current, records, resets, resource=subject)
                ):
                    add(current, "K4", prior, "read_version", subject)
                if (
                    reason == "capability"
                    and prior["error_kind"] == reason
                    and same_tool
                    and current["resolved_cwd"] == prior["resolved_cwd"]
                    and current["error_normalized"] == prior["error_normalized"]
                    and _stable(prior, current, records, resets, mode="contract")
                ):
                    add(current, "K4", prior, "capability", current["resolved_cwd"])
                if (
                    current["request_signature"] == prior["request_signature"]
                    and reason == prior["error_kind"]
                    and form == prior["culprit_form"]
                    and subject == prior["missing_subject"]
                    and (
                        reason != "other"
                        or current["error_normalized"] == prior["error_normalized"]
                    )
                    and current["executed"]
                    and prior["executed"]
                    and not current["async_probe"]
                    and _stable(prior, current, records, resets, mode="retry")
                ):
                    add(
                        current,
                        "K8",
                        prior,
                        "request_signature",
                        current["request_signature"],
                    )
                if (
                    reason == "state"
                    and prior["error_kind"] == reason
                    and same_tool
                    and current["object_id"]
                    and current["object_id"] == prior["object_id"]
                    and current["error_normalized"] == prior["error_normalized"]
                    and _stable(prior, current, records, resets, mode="retry")
                ):
                    add(current, "K5", prior, "object_state", current["object_id"])
            if common:
                resource = min(common)
                if _stable(prior, current, records, resets, resource=resource):
                    oldtexts = current["old_texts"]
                    snapshot = prior["content_version"]
                    if reason in ("replace_absent", "replace_multiple"):
                        for old in oldtexts:
                            if not old:
                                continue
                            count = (
                                snapshot.count(old) if snapshot is not None else None
                            )
                            if (reason == "replace_absent" and count == 0) or (
                                reason == "replace_multiple"
                                and count is not None
                                and count > 1
                            ):
                                add(
                                    current,
                                    "K2",
                                    prior,
                                    "content_version",
                                    resource,
                                    old_text_occurrences=count,
                                )
                            for region in prior["regions"]:
                                compact = "".join(old.split())
                                if (
                                    reason == "replace_multiple"
                                    and region.count(old) > 1
                                ) or (
                                    reason == "replace_absent"
                                    and len(compact) >= 25
                                    and compact in "".join(region.split())
                                    and old not in region
                                ):
                                    add(
                                        current,
                                        "K2",
                                        prior,
                                        "continuous_region",
                                        resource,
                                    )
                            if (
                                reason == "replace_absent"
                                and prior["record_failed"] is False
                                and prior["changes"]
                                and any(
                                    len(removed.strip()) >= 25 and removed in old
                                    for removed, _ in prior["changes"]
                                )
                                and all(
                                    old not in region for region in prior["regions"]
                                )
                            ):
                                add(current, "K2", prior, "removed_anchor", resource)
                    if reason == "range" and snapshot is not None:
                        total = prior["total_lines"]
                        start, end = (
                            current["requested_start"],
                            current["requested_end"],
                        )
                        if total is not None and (
                            (isinstance(start, int) and start > total)
                            or (isinstance(end, int) and end > total)
                        ):
                            add(
                                current,
                                "K2",
                                prior,
                                "total_lines",
                                resource,
                                total_lines=total,
                            )
                    if (
                        prior["record_failed"] is False
                        and current["creation"]
                        and (snapshot is not None or prior["state_change"])
                        and (reason == "state" or current["empty_result"])
                    ):
                        add(current, "K5", prior, "exists", resource)
                    if (
                        prior["record_failed"] is False
                        and current["file_observation"]
                        and current["empty_result"]
                        and prior["directory_observation"]
                    ):
                        add(
                            current,
                            "K5",
                            prior,
                            "entry_type",
                            resource,
                            entry_type="directory",
                        )
            if prior["record_failed"] is False:
                if reason == "state" and _stable(
                    prior, current, records, resets, mode="retry"
                ):
                    violation = object_violation(current, prior)
                    if violation:
                        add(current, "K5", prior, violation, current["object_id"])
                if (
                    prior["directory_listing"]
                    and prior["entries_complete"]
                    and subject
                    and prior["resolved_cwd"] == current["resolved_cwd"]
                    and posixpath.dirname(subject)
                    == current["resolved_cwd"].rstrip("/")
                    and _stable(prior, current, records, resets, resource=subject)
                ):
                    name = posixpath.basename(subject)
                    if reason == "missing_resource" and name not in prior["entries"]:
                        add(current, "K2", prior, "entries_complete", subject)
                    if (
                        reason == "state"
                        and current["creation"]
                        and current["state_error"] == "exists"
                        and name in prior["entries"]
                    ):
                        add(current, "K5", prior, "exists", subject)
        for contract in schema_facts(schema, current):
            path_proofs = [
                prior
                for prior in prior_records
                if prior["record_failed"] is True
                and not prior["environment_failure"]
                and prior["culprit_form"].startswith("path:")
                and _stable(prior, current, records, resets, mode="contract")
            ]
            if contract.get("requires_prior_path_refusal") and not path_proofs:
                continue
            if contract.get("requires_prior_echo_refusal"):
                proofs = [
                    prior
                    for prior in prior_records
                    if prior["record_failed"] is True
                    and prior["tool_identity"] == current["tool_identity"]
                    and prior["error_kind"] == "missing_resource"
                    and _stable(prior, current, records, resets, mode="contract")
                ]
                if not proofs:
                    continue
                contract["additional_evidence"] = [proofs[-1]["evidence_node"]]
            if contract.get("requires_prior_path_refusal"):
                contract["additional_evidence"] = [path_proofs[-1]["evidence_node"]]
            add(
                current,
                "K6",
                None,
                contract["premise_kind"],
                contract["premise_key"],
                contract=contract,
            )
