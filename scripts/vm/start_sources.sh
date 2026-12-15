#!/usr/bin/env bash
# Runs ON the VM, after install_airbyte.sh and download_benchmark.sh.
#
# Starts the benchmark's four source systems (Postgres, MongoDB, a local S3
# stand-in, and a small REST API) as Docker containers, lets Airbyte reach
# them, and loads the data of ONE task into them using the benchmark's own
# loader for that task.
#
# Only the chosen task's files are unpacked from the 18 GB source archive.
# Safe to run again: the task's database and bucket are recreated.
# Prints how long each step took.
#
# From the laptop, once scripts/vm/ has been copied to ~/elt-env/scripts/vm/ (README, "The real stack"):
#   ssh azureuser@<vm ip> 'elt-env/scripts/vm/start_sources.sh human_resources'
set -euo pipefail

TASK="${1:-human_resources}"
BENCH_DIR="$HOME/ELT-Bench"
SETUP_DIR="$BENCH_DIR/setup"
VENV="$HOME/elt-venv"
SOURCE_NETWORK="elt-docker_elt_network"        # created by the benchmark's docker-compose file
AIRBYTE_CONTAINER="airbyte-abctl-control-plane"

export PATH="$VENV/bin:$PATH"                   # the benchmark's loaders call `aws`, installed in the venv

step() {
  local label="$1"; shift
  local start=$SECONDS
  echo "=== $label"
  "$@"
  echo "=== $label: done in $((SECONDS - start)) s"
}

unpack_data() {
  # Files the REST API container serves (all tasks, 0.5 GB).
  unzip -q -n "$SETUP_DIR/data_api.zip" -d "$BENCH_DIR/elt-docker/rest_api"
  # This task's files for Postgres, MongoDB and S3.
  unzip -q -n "$SETUP_DIR/data_db.zip" "data/$TASK/*" -d "$SETUP_DIR"
  ls -l "$SETUP_DIR/data/$TASK"
}

start_containers() {
  (cd "$BENCH_DIR/elt-docker" && docker compose up -d)
}

connect_airbyte() {
  # Airbyte runs inside one container; joining the sources' network lets it reach them by name.
  if docker network inspect "$SOURCE_NETWORK" --format '{{range .Containers}}{{.Name}} {{end}}' \
      | grep -qw "$AIRBYTE_CONTAINER"; then
    echo "Airbyte is already on the source network"
  else
    docker network connect "$SOURCE_NETWORK" "$AIRBYTE_CONTAINER"
  fi
}

wait_until_ready() {
  local tries=0
  until PGPASSWORD=testelt psql -h localhost -p 5433 -U postgres -c 'select 1' >/dev/null 2>&1; do
    tries=$((tries + 1)); [ "$tries" -lt 60 ] || { echo "Postgres did not come up" >&2; return 1; }
    sleep 2
  done
  tries=0
  until curl -sf http://localhost:4566/_localstack/health >/dev/null; do
    tries=$((tries + 1)); [ "$tries" -lt 60 ] || { echo "LocalStack did not come up" >&2; return 1; }
    sleep 2
  done
  echo "Postgres and LocalStack answer"
}

load_task() {
  # The benchmark's own loader for this task (setup/sources/<task>/data.sh): Postgres and S3.
  (cd "$SETUP_DIR/sources/$TASK" && bash data.sh "$SETUP_DIR")
}

load_mongodb() {
  # MongoDB is not part of the per-task loader: the benchmark fills it for all 100 tasks at once
  # with setup/mongo.py, which reads the list of collections from a file named mongo.jsonl in the
  # folder it is started in. That script is run here unchanged, from a scratch folder whose
  # mongo.jsonl lists only this task, so only this task's data has to be unpacked.
  local scratch; scratch="$(mktemp -d)"
  "$VENV/bin/python" - "$SETUP_DIR/mongo.jsonl" "$TASK" "$scratch/mongo.jsonl" <<'EOF'
import json, sys
everything, task, target = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
json.dump({task: everything[task]} if task in everything else {}, open(target, "w"))
print(f"MongoDB collections for {task}: {everything.get(task, 'none')}")
EOF
  (cd "$scratch" && "$VENV/bin/python" "$SETUP_DIR/mongo.py" --path "$SETUP_DIR")
  rm -rf "$scratch"
}

report() {
  echo "--- containers"
  docker ps --format 'table {{.Names}}\t{{.Status}}' | grep -E 'NAMES|elt-|airbyte'
  echo "--- Postgres tables in database $TASK"
  PGPASSWORD=testelt psql -h localhost -p 5433 -U postgres -d "$TASK" -At \
    -c "select table_name from information_schema.tables where table_schema = 'public'" \
    | while read -r table; do
        echo "$table: $(PGPASSWORD=testelt psql -h localhost -p 5433 -U postgres -d "$TASK" -At -c "select count(*) from \"$table\"") rows"
      done
  echo "--- MongoDB collections in database $TASK"
  docker exec elt-mongodb mongosh --quiet --eval \
    "db.getSiblingDB('$TASK').getCollectionNames().forEach(c => print(c + ': ' + db.getSiblingDB('$TASK')[c].countDocuments() + ' documents'))" || true
  echo "--- S3 buckets"
  AWS_ACCESS_KEY_ID=test AWS_SECRET_ACCESS_KEY=test AWS_DEFAULT_REGION=us-west-2 \
    aws --endpoint-url=http://localhost:4566 s3 ls --recursive "s3://${TASK//_/-}-bucket" || true
  echo "--- memory"
  free -h | sed -n 1,2p
}

step "unpack data for $TASK" unpack_data
step "start source containers" start_containers
step "connect Airbyte to the source network" connect_airbyte
step "wait for the sources" wait_until_ready
step "load $TASK" load_task
step "load $TASK into MongoDB" load_mongodb
step "what is loaded" report
