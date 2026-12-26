"""Live PreToolUse adapter for balance second-batch rule R1.

First-batch ``evaluate_rule1`` already decides whether the prospective action
is a repeat command (A2 AND B1).  This adapter only re-shells that verdict into
a ``CandidateContract`` and computes the dynamic replacement-delivery fact that
feeds the R1-only gate; it never re-judges redundancy, never assigns F/C
attributes, and never emits an attribute fact of its own.  The command's
side-effect classification rides along as an audit field only.  Pure function,
no I/O, no storage.
"""

from __future__ import annotations

from typing import Literal

from src.engine.balance.registry import (
    BalanceCandidate,
    PriorObservation,
    evaluate_rule1,
)
from src.engine.balance.safety import CandidateContract, SafetyState
from src.engine.modeling.tool_action_identity import effective_invocation_texts

from src.engine.semantics.shell_effects import (
    _COMMAND_SEPARATORS,
    _DEFAULT_READ_ONLY_HEADS,
    _GIT_READ_ONLY_SUBCOMMANDS,
    _GIT_WRITE_SUBCOMMANDS,
    _GO_MOD_WRITE_SUBCOMMANDS,
    _PACKAGE_WRITE_SUBCOMMANDS,
    _REDIRECTION_OPERATORS,
    _WRITE_HEADS,
    _WRITE_REDIRECTION_OPERATORS,
    find_has_mutating_flag,
    sort_has_output_flag,
)
from src.engine.semantics.shell_words import _ShellToken, _tokenize_command

# Historical name: this is the strictness policy of the R1 successor's
# deliverable gate.  It has nothing to do with the retired S3 attribute; the
# name stays because the replay task fixture's baseline dictionary quotes it.
S3Policy = Literal["strict", "relaxed"]


_GIT_OPTIONS_WITH_VALUES = frozenset(
    {
        "-C",
        "-c",
        "--config-env",
        "--exec-path",
        "--git-dir",
        "--namespace",
        "--super-prefix",
        "--work-tree",
    }
)


def _split_simple_commands(
    tokens: tuple[_ShellToken, ...],
) -> tuple[tuple[_ShellToken, ...], ...] | None:
    """Split a token stream into simple commands at shell separators."""

    if not tokens:
        return None

    commands: list[tuple[_ShellToken, ...]] = []
    current: list[_ShellToken] = []

    for token in tokens:
        value, is_operator = token
        if is_operator and value in _COMMAND_SEPARATORS:
            if not current:
                return None
            commands.append(tuple(current))
            current = []
        else:
            current.append(token)

    if not current:
        return None

    commands.append(tuple(current))
    return tuple(commands)


def _simple_command_words(
    command: tuple[_ShellToken, ...],
) -> list[str] | None:
    """Remove redirection syntax and return the remaining command words."""

    words: list[str] = []
    index = 0

    while index < len(command):
        value, is_operator = command[index]

        if is_operator:
            if value not in _REDIRECTION_OPERATORS:
                return None
            if index + 1 >= len(command) or command[index + 1][1]:
                return None
            index += 2
            continue

        if (
            index + 1 < len(command)
            and command[index + 1][1]
            and command[index + 1][0] in _REDIRECTION_OPERATORS
            and value.isdigit()
        ):
            index += 1
            continue

        words.append(value)
        index += 1

    return words


def _has_write_redirection(command: tuple[_ShellToken, ...]) -> bool:
    """Return whether a parsed command contains a filesystem write redirect."""

    null_device_targets = frozenset({"/dev/null", "dev/null", "null", "nul"})

    def is_null_device_target(target: str) -> bool:
        normalized = target.replace("\\", "/").casefold()
        return normalized in null_device_targets

    for index, (value, is_operator) in enumerate(command):
        if not is_operator:
            continue
        if value in _WRITE_REDIRECTION_OPERATORS:
            if index + 1 < len(command):
                target, target_is_operator = command[index + 1]
                if not target_is_operator and is_null_device_target(target):
                    continue
            return True
        if value == ">&":
            if index + 1 >= len(command):
                return True
            target, target_is_operator = command[index + 1]
            if target_is_operator:
                return True
            if not target or (not target[0].isdigit() and target != "-"):
                if not is_null_device_target(target):
                    return True
    return False


def _basename(command_word: str) -> str:
    """Return a shell command basename without depending on host path rules."""

    return command_word.replace("\\", "/").rsplit("/", 1)[-1]


def _first_subcommand(words: list[str]) -> str | None:
    """Return the first non-option word after a command head."""

    for word in words[1:]:
        if word == "--":
            continue
        if word.startswith("-"):
            continue
        return _basename(word)
    return None


def _git_subcommand(words: list[str]) -> str | None:
    """Return a Git subcommand after common global options."""

    index = 1
    while index < len(words):
        word = words[index]

        if word == "--":
            index += 1
            continue
        if word in _GIT_OPTIONS_WITH_VALUES:
            index += 2
            continue
        if (
            word.startswith("--config-env=")
            or word.startswith("--exec-path=")
            or word.startswith("--git-dir=")
            or word.startswith("--namespace=")
            or word.startswith("--super-prefix=")
            or word.startswith("--work-tree=")
            or (word.startswith("-C") and word != "-C")
            or (word.startswith("-c") and word != "-c")
        ):
            index += 1
            continue
        if word.startswith("-"):
            index += 1
            continue
        return _basename(word)

    return None


def _has_known_write_command(words: list[str]) -> bool:
    """Return whether a command head or known subcommand mutates state."""

    head = _basename(words[0])

    if head in _WRITE_HEADS:
        return True

    if head == "sed" and any(
        argument == "--in-place"
        or argument == "-i"
        or argument.startswith("-i")
        for argument in words[1:]
    ):
        return True

    if head == "find" and find_has_mutating_flag(words):
        return True

    if head == "sort" and sort_has_output_flag(words):
        return True

    if head == "git":
        return _git_subcommand(words) in _GIT_WRITE_SUBCOMMANDS

    package_writes = _PACKAGE_WRITE_SUBCOMMANDS.get(head)
    if package_writes is None:
        return False

    subcommand = _first_subcommand(words)
    if subcommand in package_writes:
        return True
    if head == "go" and subcommand == "mod":
        return any(argument in _GO_MOD_WRITE_SUBCOMMANDS for argument in words[2:])
    return False


def _is_known_read_only_command(
    words: list[str],
    read_only_heads: frozenset[str],
) -> bool:
    """Return whether a command is proven read-only by its head."""

    head = _basename(words[0])
    if head == "find" and find_has_mutating_flag(words):
        return False
    if head == "sort" and sort_has_output_flag(words):
        return False
    if head in read_only_heads:
        return True
    if head == "git":
        return _git_subcommand(words) in _GIT_READ_ONLY_SUBCOMMANDS
    return False


def classify_command_side_effect(
    command: str,
    *,
    read_only_heads: frozenset[str] | None = None,
) -> bool | None:
    """Whether *command* has an irreversible write side effect.

    ``True`` when a write indicator is present, ``False`` when every simple
    command is provably read-only, and ``None`` when the evidence does not
    settle it -- a script this module cannot analyse leaves the fact unknown
    rather than guessed, so the strong rule simply does not match.

    *read_only_heads* names entry points the caller can independently show are
    read-only (a task's declared query tool, say).  It is added to the built-in
    set rather than replacing it, so supplying a declaration can only ever turn
    an unknown into a proven ``False`` -- never make a command this module
    already understood, such as ``ls``, go unknown.
    """

    allowed_read_only_heads = (
        _DEFAULT_READ_ONLY_HEADS
        if read_only_heads is None
        else _DEFAULT_READ_ONLY_HEADS | read_only_heads
    )
    tokens = _tokenize_command(command)
    if tokens is None:
        return None

    commands = _split_simple_commands(tokens)
    if commands is None:
        return None

    all_read_only = True
    for simple_command in commands:
        words = _simple_command_words(simple_command)
        if words is None:
            return None
        if _has_write_redirection(simple_command):
            return True
        if not words:
            return None
        if _has_known_write_command(words):
            return True
        if not _is_known_read_only_command(words, allowed_read_only_heads):
            all_read_only = False

    effective = effective_invocation_texts(command)
    if effective is not None:
        effective_all_read_only = True
        saw_effective = False
        for text in effective:
            eff_tokens = _tokenize_command(text)
            if eff_tokens is None:
                effective_all_read_only = False
                break
            eff_commands = _split_simple_commands(eff_tokens)
            if eff_commands is None:
                effective_all_read_only = False
                break
            for eff_cmd in eff_commands:
                eff_words = _simple_command_words(eff_cmd)
                if eff_words is None or not eff_words:
                    effective_all_read_only = False
                    break
                if _has_write_redirection(eff_cmd) or _has_known_write_command(
                    eff_words
                ):
                    return True
                saw_effective = True
                if not _is_known_read_only_command(
                    eff_words, allowed_read_only_heads
                ):
                    effective_all_read_only = False
            if not effective_all_read_only:
                break
        if saw_effective and effective_all_read_only:
            return False

    return False if all_read_only else None


def replacement_deliverable_from_observation(
    prior: PriorObservation,
    s3_policy: S3Policy,
) -> bool | None:
    """The R1 gate fact: can *prior*'s result be delivered in place of a rerun.

    ``None`` (unknown) only when the prior carries no output evidence at all.
    """

    deliverable = prior.terminal_event == "PostToolUse" and prior.has_output
    if s3_policy == "strict" and not prior.success_proven:
        deliverable = deliverable and not prior.outcome_masked
    if prior.terminal_event == "PostToolUseFailure":
        deliverable = False
    return deliverable


def build_plan_repeat_candidate(
    target_identity: str,
    *,
    finding_id: str,
    redundancy_type: str,
    prior: PriorObservation | None,
    prior_source: str | None,
    target_has_irreversible_write: bool | None,
) -> tuple[CandidateContract, SafetyState]:
    """An R1 candidate for a target an intervention plan already confirmed.

    Balance does not re-judge whether the call is redundant (no
    ``evaluate_rule1``): the plan's finding is the detection.  It only asks
    whether *prior* -- from *prior_source* -- can replace the rerun.
    """

    replacement_ref = prior.tool_use_id if prior is not None else None
    contract = CandidateContract(
        candidate_id=f"{redundancy_type}:{target_identity}",
        target_id=target_identity,
        redundancy_type=redundancy_type,
        detection_evidence={"finding_id": finding_id, "prior_source": prior_source},
        replacement_ref=replacement_ref,
        treatment_set=frozenset({target_identity}),
        evidence_level="structural",
    )
    state = SafetyState(
        stage="pre_execution",
        target_kind="execute",
        target_has_irreversible_write=target_has_irreversible_write,
        replacement_deliverable=(
            replacement_deliverable_from_observation(prior, "strict")
            if prior is not None
            else None
        ),
    )
    return contract, state


def build_repeat_command_candidate(
    candidate: BalanceCandidate,
    *,
    target_has_irreversible_write: bool | None,
    s3_policy: S3Policy = "strict",
) -> tuple[CandidateContract, SafetyState] | None:
    """Map a repeat-command verdict into a second-batch contract and state.

    Returns ``None`` when rule ① does not find a deletable earlier equivalent
    command, so the caller may let the action proceed.
    """

    decision = evaluate_rule1(candidate)
    if not decision.deletable:
        return None

    prior = decision.attributes["A2"].prior_observation
    if prior is None:
        return None

    deliverable = replacement_deliverable_from_observation(prior, s3_policy)

    a2 = decision.attributes["A2"]
    target_id = candidate.strict_identity or candidate.relaxed_identity or candidate.target
    replacement_ref = prior.tool_use_id

    contract = CandidateContract(
        candidate_id=f"repeat_command:{target_id}",
        target_id=target_id,
        redundancy_type="repeat_command",
        detection_evidence={
            "a2": True,
            "b1": True,
            "match_level": a2.match_level,
            "prior_tool_use_id": prior.tool_use_id,
            "target": candidate.target,
            "prior_terminal_event": prior.terminal_event,
            "prior_outcome_masked": prior.outcome_masked,
            "prior_has_output": prior.has_output,
            "predecessor_success_proven": prior.success_proven,
            "s3_policy": s3_policy,
        },
        replacement_ref=replacement_ref,
        treatment_set=frozenset({target_id}),
        evidence_level="structural",
    )

    state = SafetyState(
        stage="pre_execution",
        target_kind="execute",
        target_has_irreversible_write=target_has_irreversible_write,
        replacement_deliverable=deliverable,
    )

    return contract, state


