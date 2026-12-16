#!/usr/bin/env bash
# Runs ON the VM. Removes what start_agent_container.sh made for one rollout:
# its container, its network guard, its logins to the sources, and its folder
# (which holds Terraform state with passwords in it).
#
#   remove_rollout.sh <run name>
#
# Safe to run twice, and safe to run for a rollout whose container never started.
set -euo pipefail

RUN="${1:?run name}"
if [[ ! "$RUN" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
  echo "not a plain run name: $RUN" >&2; exit 2
fi
docker rm -f "agent-$RUN" >/dev/null 2>&1 || true
PID_FILE="$HOME/rollouts/$RUN/guard/pid"
if [[ -f "$PID_FILE" ]]; then
  GUARD_PID="$(cat "$PID_FILE")"
  # Only stop it if that process really is this rollout's guard.
  if [[ "$GUARD_PID" =~ ^[0-9]+$ ]] && grep -q "rollout_guard.py" "/proc/$GUARD_PID/cmdline" 2>/dev/null; then
    kill "$GUARD_PID" 2>/dev/null || true
    # Wait until it is gone: it saves its records on the way out, and if the folder were
    # deleted first that last write would put part of it back.
    for _ in $(seq 40); do kill -0 "$GUARD_PID" 2>/dev/null || break; sleep 0.5; done
    kill -9 "$GUARD_PID" 2>/dev/null || true
  fi
fi
rm -rf "$HOME/rollouts/$RUN"
# Last, so that a source that does not answer keeps nothing else from being removed. Both are
# tried; if either fails, so does this script, and the caller reports it.
HERE="$(dirname "${BASH_SOURCE[0]}")"; FAILED=0
bash "$HERE/source_login.sh" drop "$RUN" || FAILED=1
bash "$HERE/mongo_login.sh" drop "$RUN" || FAILED=1
(( FAILED == 0 )) || { echo "a source login of $RUN could not be removed" >&2; exit 1; }
echo "removed container agent-$RUN, its network guard, source logins and folder ~/rollouts/$RUN"
