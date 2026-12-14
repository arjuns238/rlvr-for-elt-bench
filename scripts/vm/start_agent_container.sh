#!/usr/bin/env bash
# Runs ON the VM. Prepares one rollout: the folder the agent sees as /workspace,
# and the container it works in. Mirrors what the benchmark's own runner does
# (agents/claude_agent/run.py: copy_initial_files, set_task_namespace, start_container).
#
#   start_agent_container.sh <run name> <task>      with one JSON object on standard input:
#
#       {"destination": "snowflake",
#        "config": { ...values to set in the task's config.yaml... }}
#
# The workspace is a copy of the benchmark's generated input folder for the task,
# without the *_credential.json file. The values under "config" are then written
# into its config.yaml (nested, key by key). The environment sends them: this
# rollout's warehouse database and login, and its Airbyte workspace. They come
# on standard input because command-line arguments show up in process lists.
# This script knows nothing about any particular warehouse.
#
# The container is the benchmark's agent image on the sources' network, run as
# this VM user, with only the workspace mounted and no Linux capabilities.
# rollout_guard.py then decides what it can reach: the warehouse, an Airbyte
# gateway of its own, and the task's sources. Because downloads do not work,
# the image is `elt-swe:restricted`, the benchmark's variant with the Terraform
# provider and dbt-utils already inside (ELT-Bench agents/common/offline-deps.Dockerfile).
#
# For debugging by hand only: ELT_OPEN_NETWORK=1 skips the guard (and with it the
# Airbyte gateway) and uses the plain image.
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

mkdir -p "$RUN_DIR/logs"
rm -rf "$WORKSPACE"; mkdir -p "$WORKSPACE"

# 1. Copy the task's inputs, leaving out the credential file.
for item in "$BENCH_DIR/inputs/$TASK"/*; do
  case "$item" in *_credential.json) continue ;; esac
  cp -r "$item" "$WORKSPACE/"
done

# 2. Write this rollout's values into config.yaml, and note which warehouse it is.
DESTINATION="$(ROLLOUT_REQUEST="$REQUEST" "$VENV/bin/python" - "$WORKSPACE/config.yaml" <<'EOF'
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
print(request["destination"])
EOF
)"
chmod 600 "$WORKSPACE/config.yaml"

# 3. If the task has tables behind the benchmark's REST API, publish the benchmark's
#    API connector into this rollout's Airbyte workspace and give the rollout its id.
#    (A connector published this way belongs to one workspace: see publish_api_connector.py.)
API_CONNECTOR="$("$VENV/bin/python" - "$WORKSPACE/config.yaml" "$(dirname "${BASH_SOURCE[0]}")/publish_api_connector.py" <<'EOF'
import subprocess, sys, yaml
config_path, publisher = sys.argv[1:3]
config = yaml.safe_load(open(config_path))
if "custom_api" in config:
    airbyte = config["Airbyte"]["config"]
    definition = subprocess.run([sys.executable, publisher, airbyte["workspace_id"]],
                                check=True, capture_output=True, text=True).stdout.strip()
    airbyte["custom_api_definition_id"] = definition
    yaml.safe_dump(config, open(config_path, "w"), sort_keys=False)
    print(definition)
EOF
)"

# 4. Start the guard, which sets up this rollout's Airbyte gateway, works out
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
  mkdir -p "$GUARD_DIR"; rm -f "$GUARD_DIR/ready.json" "$GUARD_DIR/enforced" "$GUARD_DIR/failed"
  nohup "$VENV/bin/python" "$(dirname "${BASH_SOURCE[0]}")/rollout_guard.py" "$RUN" "$DESTINATION" \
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

# 5. Start the container.
# --init puts a small process in charge of the container that clears away finished
# processes. Without it, every command the sandbox has to stop leaves dead entries behind.
docker run -d --rm --init --name "$CONTAINER" --network "$NETWORK" \
  --user "$(id -u):$(id -g)" -e HOME=/tmp/home "${GUARD_ARGUMENTS[@]}" \
  -v "$WORKSPACE:/workspace" -w /workspace \
  "$IMAGE" sleep infinity >/dev/null
# The VM user has no entry in the image's user list; tools that look up the current user need one.
docker exec -u 0 "$CONTAINER" sh -c "echo 'agent:x:$(id -u):$(id -g)::/tmp/home:/bin/bash' >> /etc/passwd"
docker exec "$CONTAINER" mkdir -p /tmp/home

# 6. Wait until the guard has locked the container down. Nothing runs in it before that.
if [[ "${ELT_OPEN_NETWORK:-}" != "1" ]]; then
  wait_for_guard "$GUARD_DIR/enforced" 120
fi

echo "container $CONTAINER is running ($IMAGE); workspace: $(ls "$WORKSPACE" | tr '\n' ' ')"
# The last line is for the environment: what it needs to know about this rollout's set-up.
echo "{\"api_connector\": \"$API_CONNECTOR\"}"
