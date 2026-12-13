#!/usr/bin/env bash
# Runs ON the VM. Prepares one rollout: the folder the agent sees as /workspace,
# and the container it works in. Mirrors what the benchmark's own runner does
# (agents/claude_agent/run.py: copy_initial_files, set_task_namespace, start_container).
#
#   start_agent_container.sh <run name> <task> <snowflake database>
#
# The workspace is a copy of the benchmark's generated input folder for the task,
# without the *_credential.json file, and with three values set in config.yaml:
#   - snowflake database = this rollout's database
#   - snowflake schema   = the task name
#   - snowflake password = the real password of the agent's login
#     (the benchmark's template carries a fixed, published password instead)
#
# The container is the benchmark's `elt-swe` image on the sources' network, run
# as this VM user, with only the workspace mounted.
set -euo pipefail

RUN="${1:?run name}"; TASK="${2:?task}"; DATABASE="${3:?snowflake database}"
BENCH_DIR="$HOME/ELT-Bench"
VENV="$HOME/elt-venv"
RUN_DIR="$HOME/rollouts/$RUN"
WORKSPACE="$RUN_DIR/workspace"
CONTAINER="agent-$RUN"
NETWORK="elt-docker_elt_network"

mkdir -p "$RUN_DIR/logs"
rm -rf "$WORKSPACE"; mkdir -p "$WORKSPACE"

# 1. Copy the task's inputs, leaving out the credential file.
for item in "$BENCH_DIR/inputs/$TASK"/*; do
  case "$item" in *_credential.json) continue ;; esac
  cp -r "$item" "$WORKSPACE/"
done

# 2. Point config.yaml at this rollout's database and schema, with the real password.
"$VENV/bin/python" - "$WORKSPACE/config.yaml" "$DATABASE" "$TASK" \
    "$BENCH_DIR/setup/destination/snowflake_credential.json" <<'EOF'
import json, sys, yaml
config_path, database, task, credential_path = sys.argv[1:5]
config = yaml.safe_load(open(config_path))
snowflake = config["snowflake"]["config"]
snowflake["database"] = database
snowflake["schema"] = task
snowflake["password"] = json.load(open(credential_path))["password"]
yaml.safe_dump(config, open(config_path, "w"), sort_keys=False)
EOF
chmod 600 "$WORKSPACE/config.yaml"

# 3. Start the container.
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
docker run -d --rm --name "$CONTAINER" --network "$NETWORK" \
  --user "$(id -u):$(id -g)" -e HOME=/tmp/home \
  -v "$WORKSPACE:/workspace" -w /workspace \
  elt-swe sleep infinity >/dev/null
# The VM user has no entry in the image's user list; tools that look up the current user need one.
docker exec -u 0 "$CONTAINER" sh -c \
  "echo 'agent:x:$(id -u):$(id -g)::/tmp/home:/bin/bash' >> /etc/passwd; mkdir -p /tmp/home; chown $(id -u):$(id -g) /tmp/home"

echo "container $CONTAINER is running; workspace:"
ls "$WORKSPACE"
echo "--- destination block the agent sees (password masked)"
sed -n '/^snowflake:/,$p' "$WORKSPACE/config.yaml" | sed -E 's/^( *password: ).*/\1<masked>/'
