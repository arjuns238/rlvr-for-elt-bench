#!/usr/bin/env bash
# Runs ON the VM. Lists what rollouts may have left behind, one kind per line:
# containers, network guards still running, rollout folders, logins to the
# Postgres and MongoDB sources, and Airbyte workspaces other than the default one. After a clean run every
# line is empty.
#
#   leftovers.sh
#
# If Docker, Airbyte or either source cannot be asked, this stops with an error instead of printing
# an empty line for it: an empty line means "none", and the caller reports it as such.
set -euo pipefail

CONTAINERS="$(docker ps -a --format '{{.Names}}')"       # stops here if Docker does not answer
WORKSPACES="$(bash "$(dirname "${BASH_SOURCE[0]}")/airbyte_jobs.sh" workspaces)"     # and here if Airbyte does not
SOURCE_LOGINS="$(bash "$(dirname "${BASH_SOURCE[0]}")/source_login.sh" list)"        # or Postgres
MONGODB_LOGINS="$(bash "$(dirname "${BASH_SOURCE[0]}")/mongo_login.sh" list)"        # or MongoDB

echo "containers: $(grep '^agent-' <<<"$CONTAINERS" | tr '\n' ' ' || true)"
# The brackets keep pgrep from finding the shell that runs this very line.
echo "guards: $(pgrep -f '[r]ollout_guard.py' | tr '\n' ' ' || true)"
echo "folders: $(ls "$HOME/rollouts" 2>/dev/null | grep -v '^dryrun' | tr '\n' ' ' || true)"
echo "source_logins: $(printf '%s\n%s\n' "$SOURCE_LOGINS" "$MONGODB_LOGINS" | sort -u | tr '\n' ' ')"
echo "workspaces: $(grep -v 'Default Workspace' <<<"$WORKSPACES" | cut -f1 | tr '\n' ' ' || true)"
