"""Which messages are the human's own words.

It answers whether one recorded message starts a new human turn and whether its
text can carry user intent.  Task notifications and client-written user-role
messages keep their role but are not the user speaking.
"""

TASK_NOTIFICATION_PREFIX = "<task-notification>"
TEAMMATE_MESSAGE_PREFIX = "<teammate-message"
COMPACTION_SUMMARY_PREFIX = "This session is being continued from a previous conversation"


def is_human_message(event: "ReplayEvent") -> bool:
    """Task completion notices do not start a new human turn."""
    source_ref = getattr(event, "source_ref", None) or {}
    action = source_ref.get("user_action_kind")
    return (event.kind == "message" and str(event.role or "").casefold() == "user"
            and str(event.origin or "").casefold() == "human"
            and action not in {"interrupt", "local_command_output", "ide_open_file", "ide_selection"}
            and not (action == "user_shell" and (event.content or "").lstrip().startswith(
                ("<bash-stdout>", "<bash-stderr>")))
            and not (event.content or "").lstrip().startswith(TASK_NOTIFICATION_PREFIX))


# Client-written user-role messages: agent-team reports and Claude Code's summary after a
# context compaction. They keep their turn role, but are not the user's own words (E inputs).
_CLIENT_WRITTEN_PREFIXES = (
    TEAMMATE_MESSAGE_PREFIX,
    COMPACTION_SUMMARY_PREFIX,
    "<task-notification>",
    "<local-command-caveat>",
    "<command-name>",
    "<command-message>",
    "<command-args>",
    "<skill",
    "<system-reminder>",
    "Caveat: The messages below",
)


def is_user_intent_message(event: "ReplayEvent") -> bool:
    """A human message whose text the user wrote, so it can carry user intent."""
    if not is_human_message(event):
        return False
    source_ref = getattr(event, "source_ref", None) or {}
    if source_ref.get("is_meta") is True:
        return False
    if str(getattr(event, "origin", "") or "").casefold() != "human":
        return False
    if source_ref.get("client_template") or source_ref.get("message_class") == "client_template":
        return False
    return not (event.content or "").lstrip().startswith(_CLIENT_WRITTEN_PREFIXES)


def message_effect_unknown(event: "ReplayEvent") -> bool:
    """An external operation's report cannot prove local files stayed unchanged."""
    source_ref = getattr(event, "source_ref", None) or {}
    action = source_ref.get("user_action_kind")
    text = (event.content or "").lstrip()
    return (event.kind == "message" and str(event.role or "").casefold() == "user"
            and (action == "local_command_output"
                 or action == "user_shell" and text.startswith(("<bash-stdout>", "<bash-stderr>"))
                 or event.origin == "client" and text.startswith(TEAMMATE_MESSAGE_PREFIX)))
