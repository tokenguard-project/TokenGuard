"""Which tool names and argument names mean read, search, list, write, shell or external.

The tables are keyed by the name a client renders; the ``ACTION_*`` values are
the roles a recorded call can have.  Names only -- no graph or detection logic.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Tool:
    name: str
    uses: frozenset[str]


TOOLS: tuple[Tool, ...] = (
    Tool("Bash", frozenset({"structural.shell", "structural.zero_info_repeat"})),
    Tool("Delete", frozenset({"structural.write"})),
    Tool("Edit", frozenset({"legacy_graph.write", "structural.content_write", "structural.write", "structural.zero_info_repeat", "tool_identity.in_process"})),
    Tool("Glob", frozenset({"legacy_graph.read", "structural.search", "structural.zero_info_repeat", "tool_identity.in_process"})),
    Tool("Grep", frozenset({"legacy_graph.read", "structural.search", "structural.zero_info_repeat", "tool_identity.in_process"})),
    Tool("LS", frozenset({"legacy_graph.read", "structural.search", "structural.zero_info_repeat"})),
    Tool("ListDir", frozenset({"structural.search"})),
    Tool("MultiEdit", frozenset({"structural.write"})),
    Tool("NotebookEdit", frozenset({"legacy_graph.write", "structural.write", "tool_identity.in_process"})),
    Tool("NotebookRead", frozenset({"structural.read"})),
    Tool("Read", frozenset({"legacy_graph.read", "structural.read", "structural.zero_info_repeat", "tool_identity.in_process"})),
    Tool("WebFetch", frozenset({"structural.remote"})),
    Tool("WebSearch", frozenset({"structural.remote"})),
    Tool("WorkspaceBash", frozenset({"structural.shell"})),
    Tool("Write", frozenset({"legacy_graph.write", "structural.content_write", "structural.write", "structural.zero_info_repeat", "tool_identity.in_process"})),
    Tool("ack", frozenset({"action_map.search"})),
    Tool("ag", frozenset({"action_map.search"})),
    Tool("agent", frozenset({"structural.subagent"})),
    Tool("apply_diff", frozenset({"action_map.write"})),
    Tool("apply_patch", frozenset({"action_map.write"})),
    Tool("ask_question", frozenset({"e_scope.meta"})),
    Tool("ask_user", frozenset({"e_scope.meta"})),
    Tool("askuserquestion", frozenset({"e_scope.meta"})),
    Tool("cmd", frozenset({"action_map.shell"})),
    Tool("cmd.exe", frozenset({"action_map.shell"})),
    Tool("codebase_search", frozenset({"action_map.search"})),
    Tool("command", frozenset({"action_map.shell"})),
    Tool("copilot_createfile", frozenset({"action_map.write"})),
    Tool("copilot_multireplacestring", frozenset({"action_map.write"})),
    Tool("copilot_readfile", frozenset({"action_map.read"})),
    Tool("copilot_replacestring", frozenset({"action_map.write"})),
    Tool("copy_file", frozenset({"action_map.write"})),
    Tool("create_directory", frozenset({"action_map.write"})),
    Tool("create_file", frozenset({"action_map.write"})),
    Tool("delete_file", frozenset({"action_map.write"})),
    Tool("dir", frozenset({"action_map.list"})),
    Tool("directory_tree", frozenset({"action_map.list"})),
    Tool("edit", frozenset({"action_map.write", "e_kinds.write"})),
    Tool("edit_file", frozenset({"action_map.write"})),
    Tool("edit_file_v2", frozenset({"action_map.write"})),
    Tool("enterplanmode", frozenset({"e_scope.meta"})),
    Tool("exec", frozenset({"action_map.shell", "structural.shell"})),
    Tool("exec_command", frozenset({"action_map.shell", "structural.shell"})),
    Tool("execute_command", frozenset({"action_map.shell"})),
    Tool("exitplanmode", frozenset({"e_scope.meta"})),
    Tool("fetch_url", frozenset({"action_map.external", "structural.remote"})),
    Tool("fetch_webpage", frozenset({"action_map.external"})),
    Tool("file_search", frozenset({"action_map.search"})),
    Tool("find", frozenset({"action_map.search"})),
    Tool("find_files", frozenset({"action_map.search"})),
    Tool("find_symbol", frozenset({"action_map.search"})),
    Tool("get_document_content", frozenset({"action_map.read"})),
    Tool("get_file_contents", frozenset({"action_map.read"})),
    Tool("get_file_metadata", frozenset({"action_map.read"})),
    Tool("get_file_tree", frozenset({"action_map.list"})),
    Tool("get_terminal_output", frozenset({"e_scope.meta"})),
    Tool("glob", frozenset({"action_map.search"})),
    Tool("glob_file_search", frozenset({"action_map.search"})),
    Tool("grep", frozenset({"action_map.search"})),
    Tool("grep_search", frozenset({"action_map.search"})),
    Tool("insert_edit_into_file", frozenset({"action_map.write"})),
    Tool("list_code_definition_names", frozenset({"action_map.list"})),
    Tool("list_dir", frozenset({"action_map.list", "structural.search"})),
    Tool("list_dir_v2", frozenset({"action_map.list"})),
    Tool("list_directory", frozenset({"action_map.list"})),
    Tool("list_files", frozenset({"action_map.list"})),
    Tool("local_shell", frozenset({"action_map.shell"})),
    Tool("local_shell_call", frozenset({"action_map.shell", "structural.shell"})),
    Tool("ls", frozenset({"action_map.list"})),
    Tool("manage_todo_list", frozenset({"evidence.bookkeeping", "structural.bookkeeping"})),
    Tool("move_file", frozenset({"action_map.write"})),
    Tool("multi_edit", frozenset({"action_map.write"})),
    Tool("multiedit", frozenset({"action_map.write", "e_kinds.write"})),
    Tool("notebook_edit", frozenset({"action_map.write"})),
    Tool("notebook_read", frozenset({"action_map.read"})),
    Tool("notebookedit", frozenset({"e_kinds.write"})),
    Tool("notebookread", frozenset({"action_map.read"})),
    Tool("open_file", frozenset({"action_map.read"})),
    Tool("powershell", frozenset({"action_map.shell"})),
    Tool("pwsh", frozenset({"action_map.shell"})),
    Tool("question", frozenset({"e_scope.meta"})),
    Tool("read", frozenset({"action_map.read"})),
    Tool("read_agent", frozenset({"e_scope.meta"})),
    Tool("read_file", frozenset({"action_map.read"})),
    Tool("read_file_v2", frozenset({"action_map.read"})),
    Tool("read_multiple_files", frozenset({"action_map.read"})),
    Tool("read_notebook", frozenset({"action_map.read"})),
    Tool("read_text_file", frozenset({"action_map.read"})),
    Tool("replace_in_file", frozenset({"action_map.write"})),
    Tool("replace_string_in_file", frozenset({"action_map.write"})),
    Tool("rg", frozenset({"action_map.search"})),
    Tool("ripgrep", frozenset({"action_map.search"})),
    Tool("ripgrep_raw_search", frozenset({"action_map.search"})),
    Tool("run_command", frozenset({"action_map.shell"})),
    Tool("run_in_terminal", frozenset({"action_map.shell"})),
    Tool("run_shell_command", frozenset({"action_map.shell"})),
    Tool("run_terminal_cmd", frozenset({"action_map.shell"})),
    Tool("run_terminal_command_v2", frozenset({"action_map.shell"})),
    Tool("save_file", frozenset({"action_map.write"})),
    Tool("schedule", frozenset({"e_scope.meta"})),
    Tool("search_files", frozenset({"action_map.search"})),
    Tool("search_for_pattern", frozenset({"action_map.search"})),
    Tool("search_query", frozenset({"action_map.external"})),
    Tool("search_replace", frozenset({"action_map.write"})),
    Tool("sendmessage", frozenset({"e_scope.meta"})),
    Tool("shell", frozenset({"structural.shell"})),
    Tool("shell_command", frozenset({"action_map.shell"})),
    Tool("skill", frozenset({"e_scope.meta"})),
    Tool("sleep", frozenset({"e_scope.meta"})),
    Tool("spawn_agent", frozenset({"structural.subagent"})),
    Tool("spawn_subagent", frozenset({"structural.subagent"})),
    Tool("sql", frozenset({"evidence.copilot_cli_bookkeeping"})),
    Tool("subagent", frozenset({"structural.subagent"})),
    Tool("task", frozenset({"structural.subagent"})),
    Tool("taskcreate", frozenset({"e_scope.meta"})),
    Tool("taskget", frozenset({"e_scope.meta"})),
    Tool("tasklist", frozenset({"e_scope.meta"})),
    Tool("taskoutput", frozenset({"e_scope.meta"})),
    Tool("taskupdate", frozenset({"e_scope.meta"})),
    Tool("teamcreate", frozenset({"e_scope.meta"})),
    Tool("teamdelete", frozenset({"e_scope.meta"})),
    Tool("terminal", frozenset({"action_map.shell"})),
    Tool("texteditgroup", frozenset({"action_map.write"})),
    Tool("todo_write", frozenset({"structural.bookkeeping"})),
    Tool("todowrite", frozenset({"evidence.bookkeeping", "structural.bookkeeping"})),
    Tool("tool_search", frozenset({"e_scope.meta"})),
    Tool("toolsearch", frozenset({"e_scope.meta"})),
    Tool("unknown", frozenset({"structural.repeat_error_unnamed"})),
    Tool("update_current_step", frozenset({"e_scope.meta"})),
    Tool("update_plan", frozenset({"evidence.bookkeeping", "structural.bookkeeping"})),
    Tool("view", frozenset({"action_map.read"})),
    Tool("view_image", frozenset({"action_map.read"})),
    Tool("vscode_askquestions", frozenset({"e_scope.meta"})),
    Tool("wait", frozenset({"e_scope.meta"})),
    Tool("web_fetch", frozenset({"action_map.external", "structural.remote"})),
    Tool("web_search", frozenset({"action_map.external", "structural.remote"})),
    Tool("webfetch", frozenset({"action_map.external"})),
    Tool("websearch", frozenset({"action_map.external"})),
    Tool("write", frozenset({"action_map.write", "e_kinds.write"})),
    Tool("write_file", frozenset({"action_map.write"})),
    Tool("write_to_file", frozenset({"action_map.write"})),
)


def names_for(use: str) -> frozenset[str]:
    names = frozenset(tool.name for tool in TOOLS if use in tool.uses)
    if not names:
        raise ValueError(f"Unknown tool use: {use!r}")
    return names


_CLAUDE_TOOLS = {
    **{name: ("agent_meta", None, "none") for name in names_for("e_scope.meta")},
    "read": ("file_read", "Read", "read"),
    "grep": ("search", "Grep", "read"),
    "glob": ("search", "Glob", "read"),
    "ls": ("list_files", "LS", "read"),
    "write": ("file_write", "Write", "write"),
    "edit": ("file_edit", "Edit", "write"),
    "notebookedit": ("notebook_edit", "NotebookEdit", "write"),
    "bash": ("shell_command", "Bash", "unknown"),
    "workspacebash": ("shell_command", "WorkspaceBash", "unknown"),
    "websearch": ("remote_search", "WebSearch", "read"),
    "webfetch": ("remote_fetch", "WebFetch", "read"),
    "todowrite": ("bookkeeping", "TodoWrite", "none"),
    # Claude Code dispatches a sub-agent through Task (older) or Agent (newer).
    "sendmessage": ("agent_message", "SendMessage", "none"),
    "send_message": ("agent_message", "SendMessage", "none"),
    "task": ("subagent", "Task", "unknown"),
    "agent": ("subagent", "Agent", "unknown"),
}

# Pi/OpenClaw session tools that correspond to Claude Code's Read/Write/Edit/
# Bash, Grep/Glob/LS and WebSearch/WebFetch (10-28). The rest (browser, which
# changes the page; messaging, scheduling, ...) stays generic.
_PI_TOOLS = {
    "ffgrep": ("search", "Grep", "read"),
    "fffind": ("search", "Glob", "read"),
    "read": ("file_read", "Read", "read"),
    "write": ("file_write", "Write", "write"),
    "edit": ("file_edit", "Edit", "write"),
    "bash": ("shell_command", "Bash", "unknown"),
    "exec": ("shell_command", "Bash", "unknown"),
    "grep": ("search", "Grep", "read"),
    "search": ("search", "Grep", "read"),
    "find": ("search", "Glob", "read"),
    "ls": ("list_files", "LS", "read"),
    "web_search": ("remote_search", "WebSearch", "read"),
    "web_fetch": ("remote_fetch", "WebFetch", "read"),
    "subagent": ("subagent", "subagent", "unknown"),
}

# Antigravity tools that correspond to Claude Code's Read/Write/Edit/Bash,
# Grep and WebSearch/WebFetch (11-08). Names are the client's raw names; the
# rest (manage_task on background tasks, schedule timers, ask_question, ...)
# stays generic.
_ANTIGRAVITY_TOOLS = {
    "view_file": ("file_read", "Read", "read"),
    "read_file": ("file_read", "Read", "read"),
    "write_to_file": ("file_write", "Write", "write"),
    "write_file": ("file_write", "Write", "write"),
    "replace_file_content": ("file_edit", "Edit", "write"),
    "multi_replace_file_content": ("file_edit", "MultiEdit", "write"),
    "edit_file": ("file_edit", "Edit", "write"),
    "run_command": ("shell_command", "Bash", "unknown"),
    "search_web": ("remote_search", None, "read"),
    "read_url_content": ("remote_fetch", None, "read"),
    "browser_subagent": ("subagent", None, "unknown"),
}

# Copilot CLI tools (11-08). read/view/rg/grep_search/file_search/glob/list_dir/
# run_in_terminal/get_terminal_output/fetch_webpage stay on the shared name
# table; memory is dispatched by its command argument inside the adapter (the
# client exposes its file tree through the text-editor commands). The rest
# (browser automation, session sql, kill_terminal, ...) stays generic.
_COPILOT_CLI_TOOLS = {
    "session_store_sql": ("read_only_query", None, "none"),
    "get_terminal_output": ("read_only_query", None, "none"),
    "bash": ("shell_command", "Bash", "unknown"),
    "send_to_terminal": ("shell_command", "Bash", "unknown"),
    "read_file": ("file_read", "Read", "read"),
    "create_file": ("file_write", "Write", "write"),
    "edit": ("file_edit", "Edit", "write"),
    "replace_string_in_file": ("file_edit", "Edit", "write"),
    "multi_replace_string_in_file": ("file_edit", "MultiEdit", "write"),
    "apply_patch": ("patch", "Edit", "write"),
    "manage_todo_list": ("bookkeeping", None, "none"),
    "get_errors": ("lint_check", None, "none"),
    "semantic_search": ("search", "Grep", "read"),
    "task": ("subagent", None, "unknown"),
    "runsubagent": ("subagent", None, "unknown"),
}

# OpenCode tools (11-08). grep/glob/webfetch stay on the shared name table;
# skill is already an agent meta tool by name. The rest stays generic.
_OPENCODE_TOOLS = {
    "codegraph_codegraph_explore": ("search", "Grep", "read"),
    "tinyfish_search": ("remote_search", None, "read"),
    "tinyfish_fetch_content": ("remote_fetch", None, "read"),
    "context7_*": ("remote_read", None, "read"),
    "bash": ("shell_command", "Bash", "unknown"),
    "shell": ("shell_command", "Bash", "unknown"),
    "read": ("file_read", "Read", "read"),
    "write": ("file_write", "Write", "write"),
    "edit": ("file_edit", "Edit", "write"),
    "apply_patch": ("patch", "Edit", "write"),
    "todowrite": ("bookkeeping", None, "none"),
    "task": ("subagent", None, "unknown"),
    "question": ("agent_meta", "AskUserQuestion", "none"),
}

_CODEX_TOOLS = {
    "_fetch_issue": "remote_read",
    "_get_pr_reactions": "remote_read",
    "_fetch_commit_workflow_runs": "remote_read",
    "_fetch_workflow_run_jobs": "remote_read",
    "_get_commit_combined_status": "remote_read",
    "_get_pr_info": "remote_read",
    "_list_pull_request_review_threads": "remote_read",
    "_list_pull_request_reviews": "remote_read",
    "web_search_call": {"search": "remote_search", "open_page": "remote_fetch", "find_in_page": "remote_fetch"},
}

# APB BFCL and tau2: the tools that only return data and change nothing are reads
# of the environment (remote_read). Every other tool there stays generic, so it
# still ends what earlier reads showed.
# tau2: the tools its source declares ToolType.READ (sierra-research/tau2-bench,
# src/tau2/domains/{airline,retail,telecom}/tools.py and telecom/user_tools.py),
# plus calculate (declared GENERIC; plain arithmetic).
_TAU2_READ_TOOLS = frozenset({
    "can_send_mms", "check_apn_settings", "check_app_permissions", "check_app_status",
    "check_data_restriction_status", "check_installed_apps", "check_network_mode_preference",
    "check_network_status", "check_payment_request", "check_sim_status", "check_status_bar",
    "check_vpn_status", "check_wifi_calling_status", "check_wifi_status",
    "find_user_id_by_email", "find_user_id_by_name_zip", "get_bills_for_customer",
    "get_customer_by_id", "get_customer_by_name", "get_customer_by_phone", "get_data_usage",
    "get_details_by_id", "get_flight_status", "get_item_details", "get_order_details",
    "get_product_details", "get_reservation_details", "get_user_details",
    "list_all_airports", "list_all_product_types", "run_speed_test",
    "search_direct_flight", "search_onestop_flight", "calculate",
})
# BFCL declares no tool types: the queries and pure computations by each tool's
# own description (casefolded names), checked against the BFCL source
# (bfcl_eval/.../func_source_code). cd stays generic (it changes what the file
# tools see next); so do get_current_speed and get_outside_temperature_from_google
# (each call draws a random value). get_current_time returns a fixed constant.
_BFCL_READ_TOOLS = frozenset({
    "cat", "check_tire_pressure", "compute_exchange_rate", "diff", "displaycarstatus",
    "display_log", "du", "filter_stocks_by_price", "find", "find_nearest_tire_shop",
    "get_account_info", "get_all_credit_cards", "get_available_stocks",
    "get_booking_history", "get_budget_fiscal_year", "get_credit_card_balance",
    "get_current_time", "get_flight_cost", "get_message_stats", "get_nearest_airport_by_city",
    "get_order_details", "get_order_history",
    "get_outside_temperature_from_weather_com", "get_stock_info", "get_symbol_by_name",
    "get_ticket", "get_transaction_history", "get_tweet", "get_tweet_comments", "get_user_id",
    "get_user_stats", "get_user_tickets", "get_user_tweets", "get_watchlist", "grep",
    "list_all_airports", "list_all_following", "list_users", "ls",
    "message_get_login_status", "posting_get_login_status", "pwd", "retrieve_invoice",
    "search_messages", "search_tweets", "tail", "ticket_get_login_status",
    "trading_get_login_status", "travel_get_login_status", "verify_traveler_information",
    "view_messages_sent", "wc", "sort", "get_zipcode_based_on_city", "estimate_distance",
    "estimate_drive_feasibility_by_mileage", "gallon_to_liter", "liter_to_gallon",
    "imperial_si_conversion", "si_unit_conversion", "absolute_value", "add", "subtract",
    "multiply", "divide", "power", "square_root", "logarithm", "mean", "standard_deviation",
    "max_value", "min_value", "sum_values", "percentage", "round_number",
})

_PATCH_PATH = re.compile(r"^\*\*\* (?:(?:Update|Add|Delete) File|Move to): (.+)$")
_PATCH_MARKERS = frozenset({"*** Begin Patch", "*** End Patch", "*** End of File"})


# SpecStory tool names (appendix A, plus the Codex tools and two Cursor
# aliases rendered the same way) -> (operation, action tool name).
_SPECSTORY_TOOLS = {
    "create_directory": ("file_write", "Write"),
    **dict.fromkeys(("read_file", "read_file_v2", "copilot_readFile", "Read"), ("file_read", "Read")),
    **dict.fromkeys(("search_replace", "edit_file", "edit_file_v2", "code_edit", "replace_string_in_file",
                     "copilot_replaceString", "copilot_multiReplaceString", "insert_edit_into_file",
                     "Edit"), ("file_edit", "Edit")),
    **dict.fromkeys(("write", "create_file", "copilot_createFile", "Write"), ("file_write", "Write")),
    "delete_file": ("file_delete", "Delete"),
    "edit_notebook": ("notebook_edit", "NotebookEdit"),
    "apply_patch": ("patch", "Edit"),
    **dict.fromkeys(("run_terminal_cmd", "run_terminal_command_v2", "run_in_terminal", "command",
                     "exec_command", "Bash"), ("shell_command", "Bash")),
    "write_stdin": ("process_io", "write_stdin"),
    **dict.fromkeys(("grep", "grep_search", "ripgrep_raw_search", "copilot_findTextInFiles",
                     "codebase_search", "copilot_searchCodebase", "Grep"), ("search", "Grep")),
    **dict.fromkeys(("glob_file_search", "file_search", "copilot_findFiles", "Glob"), ("search", "Glob")),
    # Cursor IDE's semantic code search renders under its own name.
    "semantic_search_full": ("search", "Grep"),
    **dict.fromkeys(("list_dir", "list_dir_v2", "copilot_listDirectory"), ("list_files", "LS")),
    **dict.fromkeys(("fetch_webpage", "web_fetch"), ("remote_fetch", None)),
    # Codex/Cursor render a web search as ``web_search``; the SpecStory
    # adapter keeps the rendered name, so map it to the same remote operation.
    "web_search": ("remote_search", None),
    # Codex's multi-agent dispatch tools.
    **dict.fromkeys(("spawn_agent", "spawn_subagent", "Agent"), ("subagent", None)),
    "read_lints": ("lint_check", None),
    **dict.fromkeys(("copilot_getErrors", "get_errors"), ("lint_check", None)),
    "ask_question": ("agent_meta", "AskUserQuestion"),
    "task_v2": ("subagent", "Task"),
    **dict.fromkeys(("todo_write", "manage_todo_list", "TodoWrite"), ("bookkeeping", None)),
    "Task": ("subagent", None),
}


# RQ1_A3_ACTION_MAP: the action roles a recorded call can have.  The table is
# keyed by the tool name a client renders and, only where a name is ambiguous,
# by the shape of its arguments.  An unrecognised name stays ``unknown`` and
# keeps the existing "effect unknown" treatment.
ACTION_READ = "read"
ACTION_SEARCH = "search"
ACTION_LIST = "list"
ACTION_READ_ONLY_COMMAND = "read_only_command"
ACTION_WRITE = "write"
ACTION_EXECUTE = "execute"
ACTION_EXTERNAL = "external"
ACTION_UNKNOWN = "unknown"

_READ_TOOL_NAMES = names_for("action_map.read")
_SEARCH_TOOL_NAMES = names_for("action_map.search")
_LIST_TOOL_NAMES = names_for("action_map.list")
_WRITE_TOOL_NAMES = names_for("action_map.write")
_SHELL_TOOL_NAMES = names_for("action_map.shell")
_EXTERNAL_TOOL_NAMES = names_for("action_map.external")
_SEARCH_ARGUMENT_KEYS = ("query", "query_list", "search_query", "q")
_LOCAL_SEARCH_ARGUMENT_KEYS = ("pattern", "regex", "glob", "path", "file_path", "paths")
_READ_PATH_KEYS = ("file_path", "file_paths", "notebook_path", "path", "paths", "directory", "dir", "dirPath")

_MCP_READ_VERBS = frozenset({"get", "list", "read", "search", "fetch", "view", "query", "describe"})


FILE_READ = "file_read"
SEARCH = "search"
READ_ONLY_COMMAND = "read_only_command"
CHECK_COMMAND = "check_command"
WEB = "web"

NO_CHANGE = "none"
FILES = "files"
UNKNOWN = "unknown"

_BOOKKEEPING = names_for("evidence.bookkeeping")
_COPILOT_CLI_BOOKKEEPING = names_for("evidence.copilot_cli_bookkeeping")


# V83: the agent's own team coordination and its questions to the user.
_META_TOOLS = names_for("e_scope.meta")


_SEPARATORS = frozenset({"&&", "||", ";", "|", "&", "\n"})
_REDIRECTS = frozenset({">", ">>", "&>", "&>>", ">|", ">&", "<>", "<<"})
E_KINDS_WRITE_TOOLS = names_for("e_kinds.write")
_DELETE_TOOL_WORDS = ("delete", "remove")
_OUTWARD_TOOL_WORDS = (
    "send", "post", "publish", "deploy", "comment", "create_pull_request", "merge",
)
_DELETE_PROGRAMS = frozenset({
    "rm", "rmdir", "del", "erase", "remove-item", "unlink", "kill", "pkill",
    "killall", "taskkill",
})
_CHANGE_PROGRAMS = frozenset({
    "mv", "cp", "mkdir", "touch", "ln", "chmod", "tee", "patch",
})
_NESTED_SHELLS = frozenset({
    "powershell", "powershell.exe", "pwsh", "pwsh.exe", "bash", "sh", "zsh", "cmd", "cmd.exe",
})
_ACL_PROGRAMS = frozenset({"icacls", "icacls.exe", "takeown", "set-acl", "chown", "chgrp", "attrib"})
_INSTALL_PROGRAMS = frozenset({"npm", "yarn", "pnpm", "pip", "pip3", "uv", "cargo", "go"})
_INSTALL_SUBCOMMANDS = frozenset({
    "install", "add", "remove", "uninstall", "rm", "ci", "update", "upgrade",
})
_DEPLOY_PROGRAMS = frozenset({"vercel", "netlify", "fly", "wrangler", "firebase"})


_ZERO_INFO_REPEAT_FILE_TOOLS = names_for("structural.zero_info_repeat")
_FILE_WRITE_TOOL_NAMES = names_for("structural.content_write")
STRUCTURAL_FACTS_WRITE_TOOLS = names_for("structural.write")
_READ_FILE_TOOLS = names_for("structural.read")
_SEARCH_TOOLS = names_for("structural.search")
_SHELL_TOOLS = names_for("structural.shell")
_REMOTE_TOOLS = names_for("structural.remote")
_WRITE_OPERATIONS = frozenset(
    {"file_write", "file_edit", "file_delete", "notebook_edit", "patch"}
)
_BOOKKEEPING_TOOL_NAMES = names_for("structural.bookkeeping")
_LISTING_COMMAND = re.compile(
    r"^\s*(?:cd\s+\S+\s*&&\s*)?(?:ls|dir|find|tree|get-childitem|gci)\b(?P<args>.*)$",
    re.IGNORECASE,
)
_REPEAT_ERROR_UNNAMED_TOOLS = names_for("structural.repeat_error_unnamed")
_SUBAGENT_TOOL_NAMES = names_for("structural.subagent")
_LISTING_COMMANDS = frozenset({"ls", "find", "dir", "tree", "get-childitem", "gci"})
_DELETE_COMMANDS = frozenset({"rm", "rmdir", "del", "erase"})


_FILE_READ_TOOLS = names_for("legacy_graph.read")
_FILE_WRITE_TOOLS = names_for("legacy_graph.write")

_IN_PROCESS_TOOLS: frozenset[str] = names_for("tool_identity.in_process")

# Built-in subagent types whose tools cannot write: Claude Code ``Agent``
# subagent_type, Copilot CLI ``task`` agent_type / ``runSubagent`` agentName and
# OpenCode ``task`` subagent_type all name it "Explore"/"explore". Only a
# declared type counts; a description that mentions exploring does not.
READ_ONLY_SUBAGENT_TYPES = frozenset({"explore"})
_SUBAGENT_TYPE_KEYS = ("subagent_type", "agent_type", "agentName")


def read_only_subagent(parameters: Mapping[str, object] | None) -> bool:
    """Whether a subagent request declares a built-in read-only agent type."""
    if not parameters:
        return False
    for key in _SUBAGENT_TYPE_KEYS:
        value = parameters.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().casefold() in READ_ONLY_SUBAGENT_TYPES
    return False
