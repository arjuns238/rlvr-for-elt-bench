#!/usr/bin/env bash
# Runs ON the VM. Lists what rollouts may have left behind, one kind per line:
# containers, network guards still running, rollout folders, and Airbyte
# workspaces other than the default one. After a clean run every line is empty.
#
#   leftovers.sh
set -euo pipefail

echo "containers: $(docker ps -a --format '{{.Names}}' | grep '^agent-' | tr '\n' ' ' || true)"
# The brackets keep pgrep from finding the shell that runs this very line.
echo "guards: $(pgrep -f '[r]ollout_guard.py' | tr '\n' ' ' || true)"
echo "folders: $(ls "$HOME/rollouts" 2>/dev/null | grep -v '^dryrun' | tr '\n' ' ' || true)"
echo "workspaces: $(bash "$(dirname "${BASH_SOURCE[0]}")/airbyte_jobs.sh" workspaces | grep -v 'Default Workspace' | cut -f1 | tr '\n' ' ' || true)"
