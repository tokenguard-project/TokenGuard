"""Host-neutral step observations shared by the external baselines.

``StepEvent`` is the smallest common unit consumed by Graphectory,
More with Less, Agent-as-Supervisor and CoACT.  It deliberately carries no
host-specific payload: adapters translate their native callbacks into this
shape before a baseline sees anything.

``message_id`` is the *logical reply* id, not a callback id.  When one
assistant message is split into several parallel ``tool_call`` blocks, every
derived event reuses the same ``message_id``.  More with Less therefore
decrements one logical turn instead of double-counting parallel callbacks.

``BaselineEffectReceipt`` records what a baseline decided *and* whether the
host actually delivered that decision on the next model request.  A decision
that never reached the request must not be reported as token savings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping


@dataclass(frozen=True)
class StepEvent:
    """One host-neutral observation step.

    ``call_id`` identifies a single tool invocation and may be missing for
    assistant-only messages.  ``is_final_answer`` marks the message that ends
    the task; ``assistant_text`` keeps the visible reply so baselines can
    distinguish an answer from a tool-calling turn.
    """

    session_id: str
    message_id: str
    call_id: str | None = None
    tool_name: str | None = None
    tool_input: Mapping[str, object] = field(default_factory=dict)
    tool_output: str = ""
    status: Literal["pending", "ok", "error", "denied"] = "ok"
    is_final_answer: bool = False
    cwd: str | None = None
    assistant_text: str = ""


@dataclass(frozen=True)
class BaselineEffectReceipt:
    """The intervention a baseline asked for and what the host delivered.

    ``action`` is the baseline vocabulary (``allow``, ``block_pre``,
    ``prune_step``, ``keep_and_guide``, ``hard_stop``, ``rewrite``,
    ``compress``, ``bypass``).  ``applied_to_next_request`` separates the
    core decision from the host receipt: only ``True`` proves the change was
    present when the next model request was assembled.
    """

    baseline_name: str
    action: str
    applied_to_next_request: bool = False
    original_chars: int = 0
    delivered_chars: int = 0
    note: str = ""
