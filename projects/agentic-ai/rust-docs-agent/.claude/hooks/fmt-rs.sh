#!/bin/sh
# PostToolUse hook: after Claude edits a .rs file, run `cargo fmt`.
# Claude Code sends a JSON object on stdin, for example:
#   {"tool_name": "Edit", "tool_input": {"file_path": "/path/to/src/lib.rs", ...}}
# This script fails soft: whatever goes wrong, it exits 0 so an edit is never blocked.

input=$(cat)

# Pull the file path out of the JSON without needing jq.
file=$(printf '%s' "$input" | sed -n 's/.*"file_path"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)

case "$file" in
  *.rs) ;;
  *) exit 0 ;;
esac

# Work from the project folder, wherever Claude was started.
cd "${CLAUDE_PROJECT_DIR:-.}" 2>/dev/null || exit 0
command -v cargo >/dev/null 2>&1 || exit 0

cargo fmt >/dev/null 2>&1 || true
exit 0
