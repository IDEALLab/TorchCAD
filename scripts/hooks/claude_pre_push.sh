#!/bin/bash
# Claude Code PreToolUse hook (Bash): block `git push` and `gh pr merge` of a HEAD without a gpu_check stamp.
# Reads the tool call as JSON on stdin; exit 2 blocks the call and shows the message to Claude.
cmd=$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("tool_input", {}).get("command", ""))' 2>/dev/null)
case "$cmd" in
  *"git push"*|*"gh pr merge"*) ;;
  *) exit 0 ;;
esac
case "$cmd" in *--no-verify*) exit 0 ;; esac
cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)" || exit 0
"$(git rev-parse --show-toplevel)/scripts/hooks/check_gpu_stamp.sh" "$(git rev-parse HEAD)" || exit 2
