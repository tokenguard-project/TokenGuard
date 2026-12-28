#!/usr/bin/env sh
# TokenGuard one-command local installer / uninstaller for macOS and Linux.
# Strict POSIX sh so it runs cleanly under sh, bash, dash, and zsh.

set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT="$SCRIPT_DIR"

HOSTS=""
ALL_HOSTS="claude,codex,dsh,antigravity,cursor"
LOCAL_ONLY=0
API_KEY_ENV=""
SEMANTIC_MODE=""
TRUST_CODEX_HOOKS=1
PYTHON_ARG=""
STATE_DIR=""
UNINSTALL=0
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: ./install.sh [OPTIONS]

TokenGuard supports Claude Code, Codex CLI / Codex Desktop, DSH, Antigravity, and Cursor.
Auto mode uses host-native semantic models when available. No DeepSeek key is required.

Options:
  --hosts <list>          claude,codex,dsh,antigravity,cursor, or "auto" / "all".
                          Default: auto-detect, falling back to all five for install.
  --local-only            Disable semantic model calls.
  --semantic-mode <mode>  Select auto, full, or local_only.
  --api-key-env <name>    Environment variable name for an optional API key.
  --trust-codex-hooks     Trust TokenGuard Codex hooks automatically (default).
  --no-trust-codex-hooks  Skip writing Codex hook trust entries.
  --python <exe>          Python 3.11+ executable to use.
  --state-dir <dir>       Custom TokenGuard state directory (default: ~/.tokenguard).
  --uninstall             Stop background daemon and cleanly remove host hooks.
  --dry-run               Print commands that would run without executing them.
  -h, --help              Show this help message and exit.

Examples:
  ./install.sh
  ./install.sh --hosts claude,codex --state-dir ~/.tokenguard
  ./install.sh --dry-run
  ./install.sh --uninstall
EOF
}

log_info() {
    printf '[tokenguard] %s\n' "$1"
}

log_warn() {
    printf '[tokenguard] WARNING: %s\n' "$1" >&2
}

log_err() {
    printf '[tokenguard] ERROR: %s\n' "$1" >&2
}

# Print a shell-safe single line for dry-run / logging.
print_cmd() {
    first=1
    for arg in "$@"; do
        if [ "$first" -eq 1 ]; then
            first=0
        else
            printf ' '
        fi
        case "$arg" in
            ""|*[!A-Za-z0-9_./:=+,-]*)
                escaped=$(printf '%s' "$arg" | sed "s/'/'\\\\''/g")
                printf "'%s'" "$escaped"
                ;;
            *)
                printf '%s' "$arg"
                ;;
        esac
    done
    printf '\n'
}

run_cmd() {
    if [ "$DRY_RUN" -eq 1 ]; then
        printf '[dry-run] '
        print_cmd "$@"
        return 0
    fi
    "$@"
}

# Parse CLI flags.
while [ "$#" -gt 0 ]; do
    case "$1" in
        --hosts)
            if [ "$#" -lt 2 ]; then
                log_err "--hosts requires a value (e.g. antigravity,cursor)"
                exit 2
            fi
            HOSTS="$2"
            shift 2
            ;;
        --hosts=*)
            HOSTS="${1#*=}"
            shift
            ;;
        --local-only)
            LOCAL_ONLY=1
            shift
            ;;
        --api-key-env|--semantic-mode)
            case "${2:-}" in
                ""|-*) log_err "$1 requires a value"; exit 2 ;;
            esac
            if [ "$1" = "--api-key-env" ]; then
                API_KEY_ENV="$2"
            else
                SEMANTIC_MODE="$2"
            fi
            shift 2
            ;;
        --api-key-env=*|--semantic-mode=*)
            if [ -z "${1#*=}" ]; then
                log_err "${1%%=*} requires a value"
                exit 2
            fi
            case "$1" in
                --api-key-env=*) API_KEY_ENV="${1#*=}" ;;
                --semantic-mode=*) SEMANTIC_MODE="${1#*=}" ;;
            esac
            shift
            ;;
        --trust-codex-hooks)
            TRUST_CODEX_HOOKS=1
            shift
            ;;
        --no-trust-codex-hooks)
            TRUST_CODEX_HOOKS=0
            shift
            ;;
        --python)
            if [ "$#" -lt 2 ]; then
                log_err "--python requires a path or executable name"
                exit 2
            fi
            PYTHON_ARG="$2"
            shift 2
            ;;
        --python=*)
            PYTHON_ARG="${1#*=}"
            shift
            ;;
        --state-dir)
            if [ "$#" -lt 2 ]; then
                log_err "--state-dir requires a directory path"
                exit 2
            fi
            STATE_DIR="$2"
            shift 2
            ;;
        --state-dir=*)
            STATE_DIR="${1#*=}"
            shift
            ;;
        --uninstall)
            UNINSTALL=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            log_err "Unknown option: $1"
            usage >&2
            exit 2
            ;;
    esac
done

# Normalize and validate --hosts.
detect_hosts() {
    detected=""
    if command -v claude >/dev/null 2>&1 || [ -d "${HOME:-}/.claude" ]; then
        detected="${detected:+${detected},}claude"
    fi
    codex_dir="${CODEX_HOME:-${HOME:-}/.codex}"
    if command -v codex >/dev/null 2>&1 \
        || [ -d "$codex_dir" ] \
        || [ -d "/Applications/Codex.app" ] \
        || [ -d "${HOME:-}/Applications/Codex.app" ]; then
        detected="${detected:+${detected},}codex"
    fi
    dsh_dir="${DSH_HOME:-${HOME:-}/.dsh}"
    if command -v dsh >/dev/null 2>&1 || [ -d "$dsh_dir" ]; then
        detected="${detected:+${detected},}dsh"
    fi
    if [ "$UNINSTALL" -eq 1 ] && [ -z "$HOSTS" ]; then
        detected="claude,codex,dsh"
    fi
    if command -v agy >/dev/null 2>&1 \
        || [ -d "${HOME:-}/.gemini/antigravity-cli" ] \
        || [ -d "${HOME:-}/.gemini/antigravity" ] \
        || [ -d "${HOME:-}/.gemini/antigravity-ide" ] \
        || [ -d "${HOME:-}/.gemini/config" ]; then
        detected="${detected:+${detected},}antigravity"
    fi
    if [ -d "${HOME:-}/.cursor" ] \
        || command -v cursor >/dev/null 2>&1 \
        || command -v agent >/dev/null 2>&1 \
        || command -v cursor-agent >/dev/null 2>&1; then
        detected="${detected:+${detected},}cursor"
    fi
    printf '%s' "${detected:-$ALL_HOSTS}"
}

validate_hosts() {
    raw="$1"
    case "$(printf '%s' "$raw" | tr -d '[:space:]' | tr '[:upper:]' '[:lower:]')" in
        all) printf '%s' "$ALL_HOSTS"; return 0 ;;
        auto) detect_hosts; return 0 ;;
    esac
    normalized=""
    old_ifs="$IFS"
    IFS=","
    for item in $raw; do
        # Strip whitespace and lowercase using tr.
        clean=$(printf '%s' "$item" | tr -d '[:space:]' | tr '[:upper:]' '[:lower:]')
        if [ -z "$clean" ]; then
            continue
        fi
        case "$clean" in
            claude|codex|dsh|antigravity|cursor)
                case ",$normalized," in
                    *",$clean,"*) ;;
                    *) normalized="${normalized:+${normalized},}${clean}" ;;
                esac
                ;;
            *)
                IFS="$old_ifs"
                log_err "Unsupported host '$clean'. Valid hosts: $ALL_HOSTS (or auto, all)."
                exit 2
                ;;
        esac
    done
    IFS="$old_ifs"
    if [ -z "$normalized" ]; then
        log_err "--hosts must specify at least one host ($ALL_HOSTS)."
        exit 2
    fi
    printf '%s' "$normalized"
}

if [ -n "$HOSTS" ]; then
    HOSTS=$(validate_hosts "$HOSTS")
else
    HOSTS=$(detect_hosts)
fi

has_host() {
    case ",$HOSTS," in
        *",$1,"*) return 0 ;;
        *) return 1 ;;
    esac
}

# Resolve Python 3.11+ executable.
python_is_311_plus() {
    "$1" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1
}

resolve_python_path() {
    candidate="$1"
    if [ -x "$candidate" ]; then
        printf '%s' "$candidate"
        return 0
    fi
    resolved=$(command -v "$candidate" 2>/dev/null || true)
    if [ -n "$resolved" ]; then
        printf '%s' "$resolved"
        return 0
    fi
    return 1
}

BUNDLED_BIN=""
if [ -f "$REPO_ROOT/bin/tokenguard" ] && [ -d "$REPO_ROOT/bin/_internal" ]; then
    BUNDLED_BIN="$REPO_ROOT/bin/tokenguard"
    if [ ! -x "$BUNDLED_BIN" ]; then
        if [ "$DRY_RUN" -eq 0 ]; then
            chmod +x "$BUNDLED_BIN" || {
                log_err "Bundled binary is not executable and chmod +x failed: $BUNDLED_BIN"
                exit 1
            }
        else
            log_warn "Bundled binary is not yet marked executable: $BUNDLED_BIN (real install will run chmod +x)."
        fi
    fi
    if [ "$DRY_RUN" -eq 0 ] && [ "$(uname -s 2>/dev/null || true)" = "Darwin" ] && command -v xattr >/dev/null 2>&1; then
        xattr -dr com.apple.quarantine "$REPO_ROOT/bin" 2>/dev/null || true
        if [ -d "$REPO_ROOT/dsh-plugin" ]; then
            xattr -dr com.apple.quarantine "$REPO_ROOT/dsh-plugin" 2>/dev/null || true
        fi
    fi
fi

PYTHON_EXE=""
if [ -n "$BUNDLED_BIN" ]; then
    PYTHON_EXE="$BUNDLED_BIN"
    if [ -n "$PYTHON_ARG" ]; then
        log_warn "Standalone binary package detected; ignoring --python '$PYTHON_ARG'."
    fi
elif [ -n "$PYTHON_ARG" ]; then
    if resolved=$(resolve_python_path "$PYTHON_ARG"); then
        PYTHON_EXE="$resolved"
    elif [ "$DRY_RUN" -eq 1 ]; then
        PYTHON_EXE="$PYTHON_ARG"
        log_warn "Python executable '$PYTHON_ARG' not found on PATH; continuing in --dry-run mode."
    else
        log_err "Python executable not found: $PYTHON_ARG"
        exit 1
    fi
    if [ -x "$PYTHON_EXE" ] && ! python_is_311_plus "$PYTHON_EXE"; then
        if [ "$DRY_RUN" -eq 1 ]; then
            log_warn "'$PYTHON_EXE' is older than Python 3.11; real install requires Python 3.11+."
        else
            log_err "TokenGuard requires Python 3.11+, but '$PYTHON_EXE' is older."
            exit 1
        fi
    fi
else
    for cand in python3.13 python3.12 python3.11 python3 python; do
        if resolved=$(resolve_python_path "$cand"); then
            if python_is_311_plus "$resolved"; then
                PYTHON_EXE="$resolved"
                break
            fi
        fi
    done
    if [ -z "$PYTHON_EXE" ]; then
        if [ "$DRY_RUN" -eq 1 ]; then
            if resolved=$(resolve_python_path python3); then
                PYTHON_EXE="$resolved"
            else
                PYTHON_EXE="python3"
            fi
            log_warn "No Python 3.11+ found on PATH; using '$PYTHON_EXE' for --dry-run preview (pass --python <exe> for real install)."
        else
            log_err "TokenGuard requires Python 3.11+. Install Python 3.11+ or pass --python /path/to/python3.11."
            exit 1
        fi
    fi
fi

# Run the TokenGuard CLI via bundled standalone binary when present, or via
# installed console script / `python -m src.harness.user_plugin.cli`.
run_tg_cli() {
    if [ -n "$BUNDLED_BIN" ]; then
        run_cmd "$BUNDLED_BIN" "$@"
        return $?
    fi
    py_dir=$(dirname -- "$PYTHON_EXE")
    if [ "$DRY_RUN" -eq 0 ] && [ -x "$py_dir/tokenguard" ]; then
        "$py_dir/tokenguard" "$@"
        return $?
    fi
    if [ "$DRY_RUN" -eq 1 ]; then
        run_cmd "$PYTHON_EXE" -m src.harness.user_plugin.cli "$@"
        return 0
    fi
    PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
        "$PYTHON_EXE" -m src.harness.user_plugin.cli "$@"
}

install_package() {
    if [ -n "$BUNDLED_BIN" ]; then
        log_info "Using bundled standalone TokenGuard binary: $BUNDLED_BIN"
        return 0
    fi
    if [ "$DRY_RUN" -eq 1 ]; then
        run_cmd "$PYTHON_EXE" -m pip install -e "$REPO_ROOT" --no-build-isolation
        return 0
    fi

    log_info "Installing TokenGuard package (editable)..."
    if "$PYTHON_EXE" -m pip install -e "$REPO_ROOT" --no-build-isolation; then
        return 0
    fi

    log_warn "Editable install with --no-build-isolation failed; retrying standard editable install..."
    if "$PYTHON_EXE" -m pip install -e "$REPO_ROOT"; then
        return 0
    fi

    req_file=""
    if [ -f "$REPO_ROOT/requirements.txt" ]; then
        req_file="$REPO_ROOT/requirements.txt"
    elif [ -f "$REPO_ROOT/src/app/backend/requirements.txt" ]; then
        req_file="$REPO_ROOT/src/app/backend/requirements.txt"
    fi

    if [ -n "$req_file" ]; then
        log_warn "Editable install failed; falling back to requirements install: $req_file"
        "$PYTHON_EXE" -m pip install -r "$req_file"
        return $?
    fi

    log_err "Failed to install TokenGuard dependencies."
    return 1
}

DISPLAY_STATE_DIR="${STATE_DIR:-~/.tokenguard}"
LOG_PATH_HINT="${DISPLAY_STATE_DIR%/}/savings.log"
CLI_HINT="tokenguard"
if [ -n "$BUNDLED_BIN" ]; then
    case "$BUNDLED_BIN" in
        *[!A-Za-z0-9_./:=+,-]*)
            CLI_HINT=$(printf '"%s"' "$BUNDLED_BIN")
            ;;
        *)
            CLI_HINT="$BUNDLED_BIN"
            ;;
    esac
fi

if [ "$UNINSTALL" -eq 1 ]; then
    if [ -n "$BUNDLED_BIN" ]; then
        log_info "Uninstalling TokenGuard (hosts: $HOSTS, binary: $BUNDLED_BIN)"
    else
        log_info "Uninstalling TokenGuard (hosts: $HOSTS, python: $PYTHON_EXE)"
    fi
    if [ -n "$STATE_DIR" ]; then
        run_tg_cli stop --state-dir "$STATE_DIR" || true
        run_tg_cli uninstall --hosts "$HOSTS" --state-dir "$STATE_DIR"
    else
        run_tg_cli stop || true
        run_tg_cli uninstall --hosts "$HOSTS"
    fi
    log_info "TokenGuard daemon stopped and host hooks removed cleanly."
    exit 0
fi

if [ -n "$BUNDLED_BIN" ]; then
    log_info "Installing TokenGuard (hosts: $HOSTS, binary: $BUNDLED_BIN)"
else
    log_info "Installing TokenGuard (hosts: $HOSTS, python: $PYTHON_EXE)"
fi

if [ "$LOCAL_ONLY" -eq 1 ] || [ "$SEMANTIC_MODE" = "local_only" ]; then
    log_info "Local-only mode disables semantic model calls."
else
    log_info "TokenGuard supports host-native semantic models without a built-in API key."
fi

# 1. Install package / dependencies.
install_package

# 2. Install host hooks and start silent background daemon.
set -- install --hosts "$HOSTS" --python-exe "$PYTHON_EXE" --start
if [ "$LOCAL_ONLY" -eq 1 ]; then
    set -- "$@" --local-only
fi
if [ -n "$API_KEY_ENV" ]; then
    set -- "$@" --api-key-env "$API_KEY_ENV"
fi
if [ -n "$SEMANTIC_MODE" ]; then
    set -- "$@" --semantic-mode "$SEMANTIC_MODE"
fi
if [ "$TRUST_CODEX_HOOKS" -eq 1 ] && has_host codex; then
    set -- "$@" --trust-codex-hooks
fi
if [ -n "$STATE_DIR" ]; then
    set -- "$@" --state-dir "$STATE_DIR"
fi
run_tg_cli "$@"

# 3. Verify installation end to end.
if [ -n "$STATE_DIR" ]; then
    run_tg_cli doctor --state-dir "$STATE_DIR"
else
    run_tg_cli doctor
fi

# 4. Print concise copy-paste next steps.
printf '\n'
log_info "TokenGuard is installed and running silently in the background."
if has_host codex; then
    log_info "Codex Desktop: restart Codex Desktop or start a new session to activate hooks."
fi
if [ -n "$BUNDLED_BIN" ]; then
    log_info "Optional: add \"$REPO_ROOT/bin\" to PATH to run 'tokenguard' directly."
fi
printf '\nNext steps:\n'
if [ -n "$STATE_DIR" ]; then
    printf '  1) Watch silent savings log : %s savings --watch --state-dir "%s"  (or: tail -f "%s")\n' "$CLI_HINT" "$STATE_DIR" "$LOG_PATH_HINT"
    printf '  2) Check compact status pill: %s status --pill --state-dir "%s"\n' "$CLI_HINT" "$STATE_DIR"
    printf '  3) Pause anytime (off mode) : %s set-mode off --state-dir "%s"\n' "$CLI_HINT" "$STATE_DIR"
    printf '\nTo uninstall cleanly anytime: ./install.sh --uninstall --state-dir "%s"\n' "$STATE_DIR"
else
    printf '  1) Watch silent savings log : %s savings --watch  (or: tail -f %s)\n' "$CLI_HINT" "$LOG_PATH_HINT"
    printf '  2) Check compact status pill: %s status --pill\n' "$CLI_HINT"
    printf '  3) Pause anytime (off mode) : %s set-mode off\n' "$CLI_HINT"
    printf '\nTo uninstall cleanly anytime: ./install.sh --uninstall\n'
fi
