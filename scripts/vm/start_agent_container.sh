#!/usr/bin/env bash
# Runs ON the VM. Prepares one rollout: the folder the agent sees as /workspace,
# and the container it works in. Mirrors what the benchmark's own runner does
# (agents/claude_agent/run.py: copy_initial_files, set_task_namespace, start_container).
#
#   start_agent_container.sh <run name> <task>      with one JSON object on standard input:
#
#       {"destination": "snowflake",
#        "config": { ...values to set in the task's config.yaml... },
#        "allowed_sources": [ ...the Airbyte sources this rollout may have... ]}
#
# The workspace is a copy of the benchmark's generated input folder for the task
# and for the warehouse named under "destination" (input_folder.py finds it),
# without the *_credential.json file. The values under "config" are then written
# into its config.yaml (nested, key by key). The environment sends them: this
# rollout's warehouse database and login, and its Airbyte workspace. They come
# on standard input because command-line arguments show up in process lists.
# This script knows nothing about any particular warehouse: it passes the name on.
#
# "allowed_sources" is saved next to the guard, outside the workspace, before the
# container exists. The rollout's Airbyte gateway reads it once and refuses to keep
# any other source (airbyte_gateway.py), so nothing the rollout later writes into
# its own config.yaml changes what Airbyte may read.
#
# The container is the benchmark's agent image on the sources' network, run as
# this VM user, with only the workspace mounted and no Linux capabilities.
# rollout_guard.py then decides what it can reach: the warehouse, an Airbyte
# gateway of its own, and the task's sources. Because downloads do not work,
# the image is `elt-swe:restricted`, the benchmark's variant with the Terraform
# provider and dbt-utils already inside (ELT-Bench agents/common/offline-deps.Dockerfile).
#
# Where the task has tables in Postgres or MongoDB, the rollout gets a login of its own there,
# which can only read them (source_login.sh, mongo_login.sh), and config.yaml names that login.
# And no rollout starts while the sources themselves are open (source_network.sh).
#
# For debugging by hand only: ELT_OPEN_NETWORK=1 skips the guard (and with it the
# Airbyte gateway) and that check, and uses the plain image.
set -euo pipefail

RUN="${1:?run name}"; TASK="${2:?task}"
REQUEST="$(cat)"
BENCH_DIR="$HOME/ELT-Bench"
VENV="$HOME/elt-venv"
RUN_DIR="$HOME/rollouts/$RUN"
WORKSPACE="$RUN_DIR/workspace"
GUARD_DIR="$RUN_DIR/guard"
CONTAINER="agent-$RUN"
NETWORK="elt-docker_elt_network"

HERE="$(dirname "${BASH_SOURCE[0]}")"

# 0. The sources must be closed to anything but reading, or no rollout starts: their own
#    way out of the VM's network, Postgres's admin login, and a MongoDB without logins.
#    start_sources.sh sees to all three.
if [[ "${ELT_OPEN_NETWORK:-}" != "1" ]]; then
  bash "$HERE/source_network.sh" check
  bash "$HERE/source_login.sh" check-closed
  bash "$HERE/mongo_login.sh" check-closed
fi

mkdir -p "$RUN_DIR/logs" "$GUARD_DIR"
rm -rf "$WORKSPACE"; mkdir -p "$WORKSPACE"

# 1. Copy the task's inputs for this rollout's warehouse, leaving out the credential file.
#    The benchmark writes one input folder per warehouse; input_folder.py finds the right one
#    and stops this script if it is not there.
DESTINATION="$(ROLLOUT_REQUEST="$REQUEST" "$VENV/bin/python" -c \
  'import json, os; print(json.loads(os.environ["ROLLOUT_REQUEST"])["destination"])')"
INPUTS="$("$VENV/bin/python" "$HERE/input_folder.py" "$BENCH_DIR" "$DESTINATION" "$TASK")"
for item in "$INPUTS"/*; do
  case "$item" in *_credential.json) continue ;; esac
  cp -r "$item" "$WORKSPACE/"
done

# 1b. Add this environment's own pages to the benchmark's documentation folder.
#     The benchmark's agent holds Airbyte's admin login and can look up anything on the
#     web; a rollout here can do neither, so what it is allowed to ask Airbyte beyond the
#     benchmark's own pages is written down for it (documentation/job_logs.md: why a sync failed).
mkdir -p "$WORKSPACE/documentation"
cp "$HERE"/documentation/*.md "$WORKSPACE/documentation/"

# 2. Write this rollout's values into config.yaml, and save the list of sources it may
#    have for the gateway.
ROLLOUT_REQUEST="$REQUEST" "$VENV/bin/python" - "$WORKSPACE/config.yaml" "$GUARD_DIR/allowed_sources.json" <<'EOF'
import json, os, sys, yaml

def merge(target, values):
    """Set every value in `values` in `target`, going into nested sections."""
    for key, value in values.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            merge(target[key], value)
        else:
            target[key] = value

request = json.loads(os.environ["ROLLOUT_REQUEST"])
config = yaml.safe_load(open(sys.argv[1]))
merge(config, request["config"])
yaml.safe_dump(config, open(sys.argv[1], "w"), sort_keys=False)
json.dump(request.get("allowed_sources", []), open(sys.argv[2], "w"), indent=1)
EOF
chmod 600 "$WORKSPACE/config.yaml"

# 2b. Logins of the rollout's own to Postgres and MongoDB, which can read the task's data and do
#     nothing else (source_login.sh, mongo_login.sh). They take the place of what the benchmark's
#     config.yaml holds: Postgres's admin, and a MongoDB address without any login.
database_of() {
  "$VENV/bin/python" -c '
import sys, yaml
print(yaml.safe_load(open(sys.argv[1])).get(sys.argv[2], {}).get("config", {}).get("database", ""))' "$WORKSPACE/config.yaml" "$1"
}
POSTGRES_DATABASE="$(database_of postgres)"; MONGODB_DATABASE="$(database_of mongodb)"
POSTGRES_LOGIN=""; MONGODB_LOGIN=""
[[ -z "$POSTGRES_DATABASE" ]] || POSTGRES_LOGIN="$(bash "$HERE/source_login.sh" create "$RUN" "$POSTGRES_DATABASE")"
[[ -z "$MONGODB_DATABASE" ]] || MONGODB_LOGIN="$(bash "$HERE/mongo_login.sh" create "$RUN" "$MONGODB_DATABASE")"
POSTGRES_LOGIN="$POSTGRES_LOGIN" MONGODB_LOGIN="$MONGODB_LOGIN" "$VENV/bin/python" - "$WORKSPACE/config.yaml" <<'EOF'
import os, sys, yaml
config = yaml.safe_load(open(sys.argv[1]))
if os.environ["POSTGRES_LOGIN"]:
    postgres = config["postgres"]["config"]
    postgres["user"], postgres["password"] = os.environ["POSTGRES_LOGIN"].split()
if os.environ["MONGODB_LOGIN"]:
    # In the address itself, so that whoever uses the address as it is written is signed in.
    mongodb = config["mongodb"]["config"]
    start, rest = "mongodb://", mongodb["connection_string"]
    assert rest.startswith(start) and "@" not in rest, "not an address a login can be put into"
    mongodb["connection_string"] = start + ":".join(os.environ["MONGODB_LOGIN"].split()) + "@" + rest[len(start):]
yaml.safe_dump(config, open(sys.argv[1], "w"), sort_keys=False)
EOF

# 3. Start the guard, which sets up this rollout's Airbyte gateway, works out
#    what the container may reach, and says how the container has to be started.
wait_for_guard() {    # wait_for_guard <file> <seconds>: until the guard has written the file
  local file="$1" limit="$2" waited=0
  while [[ ! -e "$file" ]]; do
    if [[ -e "$GUARD_DIR/failed" ]]; then
      echo "network guard failed: $(cat "$GUARD_DIR/failed")" >&2
      docker rm -f "$CONTAINER" >/dev/null 2>&1 || true; exit 1
    fi
    if (( waited >= limit * 2 )); then
      echo "network guard: $(basename "$file") did not appear within $limit s; see $GUARD_DIR/log" >&2
      docker rm -f "$CONTAINER" >/dev/null 2>&1 || true; exit 1
    fi
    sleep 0.5; waited=$((waited + 1))
  done
}
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
IMAGE="elt-swe"; GUARD_ARGUMENTS=()
if [[ "${ELT_OPEN_NETWORK:-}" != "1" ]]; then
  IMAGE="elt-swe:restricted"
  rm -f "$GUARD_DIR/ready.json" "$GUARD_DIR/enforced" "$GUARD_DIR/failed"
  nohup "$VENV/bin/python" "$HERE/rollout_guard.py" "$RUN" "$DESTINATION" \
    > "$GUARD_DIR/log" 2>&1 < /dev/null &
  wait_for_guard "$GUARD_DIR/ready.json" 120
  # The guard's settings for `docker run`: drop all capabilities, and send web traffic through its proxy.
  mapfile -t GUARD_ARGUMENTS < <("$VENV/bin/python" -c '
import json, sys
ready = json.load(open(sys.argv[1]))
for argument in ready["docker_arguments"]:
    print(argument)
for name, value in ready["environment"].items():
    print("-e")
    print(f"{name}={value}")
' "$GUARD_DIR/ready.json")
fi

# 4. Start the container.
# --init puts a small process in charge of the container that clears away finished
# processes. Without it, every command the sandbox has to stop leaves dead entries behind.
# The rollouts of a group share this VM, so none may take so much of it that the others stop. Terraform
# and dbt need well under 1 GB; a process that goes over the limit is stopped, not the container.
# There is no limit on disk space: Docker has none for a mounted folder (README, "Known limits").
LIMITS=(--memory 4g --memory-swap 4g --pids-limit 1024)
docker run -d --rm --init --name "$CONTAINER" --network "$NETWORK" \
  --user "$(id -u):$(id -g)" -e HOME=/tmp/home "${GUARD_ARGUMENTS[@]}" \
  -v "$WORKSPACE:/workspace" -w /workspace \
  "${LIMITS[@]}" "$IMAGE" sleep infinity >/dev/null
# The VM user has no entry in the image's user list; tools that look up the current user need one.
docker exec -u 0 "$CONTAINER" sh -c "echo 'agent:x:$(id -u):$(id -g)::/tmp/home:/bin/bash' >> /etc/passwd"
docker exec "$CONTAINER" mkdir -p /tmp/home

# 5. Wait until the guard has locked the container down. Nothing runs in it before that.
if [[ "${ELT_OPEN_NETWORK:-}" != "1" ]]; then
  wait_for_guard "$GUARD_DIR/enforced" 120
fi

echo "container $CONTAINER is running ($IMAGE); workspace: $(ls "$WORKSPACE" | tr '\n' ' ')"
