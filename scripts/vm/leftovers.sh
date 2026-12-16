#!/usr/bin/env bash
# Runs ON the VM. Lists what rollouts may have left behind, one kind per line:
# containers, network guards still running, rollout folders, and Airbyte
# workspaces other than the default one. After a clean run every line is empty.
#
#   leftovers.sh
#
# If Docker or Airbyte cannot be asked, this stops with an error instead of printing
# an empty line for it: an empty line means "none", and the caller reports it as such.
set -euo pipefail

CONTAINERS="$(docker ps -a --format '{{.Names}}')"       # stops here if Docker does not answer
WORKSPACES="$(bash "$(dirname "${BASH_SOURCE[0]}")/airbyte_jobs.sh" workspaces)"     # and here if Airbyte does not

echo "containers: $(grep '^agent-' <<<"$CONTAINERS" | tr '\n' ' ' || true)"
# The brackets keep pgrep from finding the shell that runs this very line.
echo "guards: $(pgrep -f '[r]ollout_guard.py' | tr '\n' ' ' || true)"
echo "folders: $(ls "$HOME/rollouts" 2>/dev/null | grep -v '^dryrun' | tr '\n' ' ' || true)"
echo "workspaces: $(grep -v 'Default Workspace' <<<"$WORKSPACES" | cut -f1 | tr '\n' ' ' || true)"
