#!/usr/bin/env bash
# Runs ON the VM, after install_airbyte.sh and download_benchmark.sh.
#
# Starts the benchmark's four source systems (Postgres, MongoDB, a local S3
# stand-in, and a small REST API) as Docker containers, lets Airbyte reach
# them, and loads the data of ONE task into them using the benchmark's own
# loader for that task.
#
# What it changes about the benchmark's set-up, because a rollout may talk to these
# containers and the rollout's own network guard does not cover them:
#   - rollouts get a read-only login each to Postgres and to MongoDB. Postgres's admin
#     cannot sign in over the network once the data is loaded, and MongoDB, which the
#     benchmark starts without logins, asks for one (source_login.sh, mongo_login.sh);
#   - the S3 stand-in offers S3 only, and is not given this VM's Docker (sources.override.yml);
#     a rollout's web proxy passes only reading requests on to it (read_only_proxy.py);
#   - the containers can open connections only to each other (source_network.sh).
# Both doors that loading needs open are closed again however this script ends. It does
# not run while a rollout exists, because the rollout could use them in the meantime.
# At the end it records what the sources hold (source_fingerprint.py --as-loaded); every
# group of rollouts is checked against that record.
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
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_NETWORK="elt-docker_elt_network"        # created by the benchmark's docker-compose file
AIRBYTE_CONTAINER="airbyte-abctl-control-plane"

export PATH="$VENV/bin:$PATH"                   # the benchmark's loaders call `aws`, installed in the venv

ROLLOUTS="$(docker ps --format '{{.Names}}' | grep '^agent-' || true)"
if [[ -n "$ROLLOUTS" ]]; then
  echo "rollouts are running: $(tr '\n' ' ' <<<"$ROLLOUTS")" >&2
  echo "wait for them, or remove them with remove_rollout.sh <name without agent->" >&2; exit 1
fi

close_doors() {    # runs however the script ends; a door that was never opened is closed all the same
  local failed=0
  bash "$HERE/source_login.sh" admin-close || failed=1
  bash "$HERE/source_network.sh" close || failed=1
  (( failed == 0 )) || { echo "NOT everything could be closed: no rollout will start until this script has run through" >&2; exit 1; }
}
trap close_doors EXIT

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

api_answers() {    # any answer will do, an error page too
  curl -s -o /dev/null --max-time 5 http://localhost:5005/
}

start_containers() {
  # The REST API's container installs its packages from the internet each time it starts.
  # If it is already up, nothing needs the network open.
  if docker network inspect "$SOURCE_NETWORK" >/dev/null 2>&1 && ! api_answers; then
    bash "$HERE/source_network.sh" open
  fi
  (cd "$BENCH_DIR/elt-docker" && docker compose -f docker-compose.yml -f "$HERE/sources.override.yml" up -d)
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
  # Asked over TCP inside the container: while it sets itself up, Postgres answers on its local socket only.
  until docker exec elt-postgres pg_isready -q -h 127.0.0.1 -U postgres; do
    tries=$((tries + 1)); [ "$tries" -lt 60 ] || { echo "Postgres did not come up" >&2; return 1; }
    sleep 2
  done
  tries=0
  until curl -sf http://localhost:4566/_localstack/health >/dev/null; do
    tries=$((tries + 1)); [ "$tries" -lt 60 ] || { echo "LocalStack did not come up" >&2; return 1; }
    sleep 2
  done
  tries=0
  until api_answers; do
    tries=$((tries + 1)); [ "$tries" -lt 60 ] || { echo "the REST API did not come up" >&2; return 1; }
    sleep 2
  done
  tries=0
  until docker exec elt-mongodb mongosh --quiet --eval 'quit(0)' >/dev/null 2>&1; do
    tries=$((tries + 1)); [ "$tries" -lt 60 ] || { echo "MongoDB did not come up" >&2; return 1; }
    sleep 2
  done
  bash "$HERE/mongo_login.sh" set-up
  bash "$HERE/mongo_login.sh" check-closed
  echo "Postgres, MongoDB, LocalStack and the REST API answer"
}

wait_for_airbyte() {
  # After a restart of the VM, Airbyte answers with an error page for a few minutes, and a rollout
  # started in that time fails. Every restart needs this script anyway, so it ends only when Airbyte answers.
  local tries=0
  until curl -sf -o /dev/null --max-time 5 http://localhost:8000/api/v1/health; do
    tries=$((tries + 1)); [ "$tries" -lt 120 ] || { echo "Airbyte did not answer within ten minutes" >&2; return 1; }
    sleep 5
  done
  echo "Airbyte answers"
}

load_task() {
  # The benchmark's own loader for this task (setup/sources/<task>/data.sh): Postgres and S3.
  # It signs in to Postgres as the admin, over the network, with the published password.
  bash "$HERE/source_login.sh" admin-open
  (cd "$SETUP_DIR/sources/$TASK" && bash data.sh "$SETUP_DIR")
  bash "$HERE/source_login.sh" admin-close
}

let_rollouts_read() {
  if postgres_ -d postgres -c "select 1 from pg_database where datname = '$TASK'" | grep -q 1; then
    bash "$HERE/source_login.sh" prepare "$TASK"
  else
    echo "$TASK has no tables in Postgres"
  fi
}

load_mongodb() {
  # MongoDB is not part of the per-task loader: the benchmark fills it for all 100 tasks at once
  # with setup/mongo.py, which reads the list of collections from a file named mongo.jsonl in the
  # folder it is started in. That script is run here unchanged, from a scratch folder whose
  # mongo.jsonl lists only this task, so only this task's data has to be unpacked. It does not
  # sign in, because the benchmark's MongoDB has no logins; load_mongodb.py does that for it.
  local scratch; scratch="$(mktemp -d)"
  "$VENV/bin/python" - "$SETUP_DIR/mongo.jsonl" "$TASK" "$scratch/mongo.jsonl" <<'EOF'
import json, sys
everything, task, target = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
json.dump({task: everything[task]} if task in everything else {}, open(target, "w"))
print(f"MongoDB collections for {task}: {everything.get(task, 'none')}")
EOF
  (cd "$scratch" && "$VENV/bin/python" "$HERE/load_mongodb.py" "$SETUP_DIR/mongo.py" --path "$SETUP_DIR")
  rm -rf "$scratch"
}

postgres_() {    # Postgres's own client inside the container, through its local socket
  docker exec elt-postgres psql -X -At -U postgres "$@"
}

report() {
  echo "--- containers"
  docker ps --format 'table {{.Names}}\t{{.Status}}' | grep -E 'NAMES|elt-|airbyte'
  echo "--- Postgres tables in database $TASK"
  local tables table
  tables="$(postgres_ -d "$TASK" -c "select table_name from information_schema.tables where table_schema = 'public'" || true)"
  for table in $tables; do
    echo "$table: $(postgres_ -d "$TASK" -c "select count(*) from \"$table\"") rows"
  done
  echo "--- MongoDB collections in database $TASK"
  bash "$HERE/mongo_login.sh" admin \
    "const task = admin.getSiblingDB('$TASK'); task.getCollectionNames().forEach(c => print(c + ': ' + task[c].countDocuments() + ' documents'));" || true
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
step "let rollouts read $TASK" let_rollouts_read
step "record what the sources hold" "$VENV/bin/python" "$HERE/source_fingerprint.py" "$TASK" --as-loaded
step "what is loaded" report
step "wait for Airbyte" wait_for_airbyte
