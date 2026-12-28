"""Chain signature builder: abstract a BehaviorNode path into a stable signature.

Produces signatures that are span_id-free, collapse consecutive repeats, and
are suitable for exact / prefix / structural matching across sessions.
"""

from __future__ import annotations

from src.engine.modeling.graph.nodes import BehaviorNode


def _abstract_label(node: BehaviorNode) -> str:
    """Derive a kind-scoped abstract label for *node*.

    Heuristic:
    - Use the ``what`` field to extract the tool name / target.
    - If ``what`` is unset, fall back to ``node.kind`` alone.
    """
    kind = node.kind
    what = (node.what or "").strip()

    if not what:
        return kind

    # Common pattern: "tool_execution: Grep files matching pattern"
    # We want "[tool_execution:Grep]"
    if ":" in what:
        tool_or_target = what.split(":", 1)[0].strip()
        if tool_or_target:
            return f"{kind}:{tool_or_target}"

    # If what is a short label, use it directly
    if len(what) <= 40:
        return f"{kind}:{what}"

    # Truncate longer descriptions
    return f"{kind}:{what[:37]}..."


def build_chain_signature(
    nodes: list[BehaviorNode],
    *,
    collapse_repeats: bool = True,
) -> str:
    """Build a chain signature from an ordered list of :class:`BehaviorNode`.

    Parameters:
        nodes: Ordered list of nodes forming a causal chain (upstream → downstream).
        collapse_repeats: If ``True`` (default), consecutive nodes with the
            same abstract label are folded into ``[label × N]``.

    Returns:
        A string of the form ``"label1 → label2 → [label3 × 3] → label4"``.
        Returns an empty string for an empty node list.

    Notes:
        The signature intentionally does NOT include ``node_id`` or
        ``span_id`` so it can be matched across sessions.
    """
    if not nodes:
        return ""

    labels: list[str] = [_abstract_label(n) for n in nodes]

    if not collapse_repeats:
        return " → ".join(labels)

    # Collapse consecutive repeats
    collapsed: list[str] = []
    i = 0
    while i < len(labels):
        label = labels[i]
        count = 1
        while i + count < len(labels) and labels[i + count] == label:
            count += 1
        if count == 1:
            collapsed.append(label)
        else:
            collapsed.append(f"[{label} × {count}]")
        i += count

    return " → ".join(collapsed)
