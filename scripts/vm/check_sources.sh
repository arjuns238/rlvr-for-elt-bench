#!/usr/bin/env bash
# Runs ON the VM, after start_sources.sh. Is what a rollout may talk to closed to
# everything but reading the task's data? Prints one line per check and fails if any is
# not so. Changes nothing: the login it makes for itself is removed again.
#
#   check_sources.sh [task]        default: human_resources (it must have tables in Postgres)
#
# The checks look at rights, mounts and connections, as they are now:
#   Postgres    a rollout's login reads the task's tables and has no other right;
#               the admin cannot sign in from the sources' network
#   MongoDB     the same, for tasks that use it, and nobody gets in without a login
#   as loaded   everything the rollouts share is what was loaded (source_fingerprint.py)
#   containers  none of the four has this VM's Docker, extra privileges or a folder of the
#               VM beyond the REST API's own; the S3 stand-in offers S3 and nothing else
#   network     none of the four can open a connection outside their own network,
#               they still reach each other, and Airbyte still reaches the internet
set -uo pipefail

TASK="${1:-human_resources}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NETWORK="elt-docker_elt_network"
SOURCES=(elt-postgres elt-mongodb elt-localstack elt-api)
PROBE="check-sources-$$"
OUTSIDE="1.1.1.1 443"                # an address that answers everybody; nothing is sent to it
failed=0

ok() {    # ok <what should be so> <command...>
  local what="$1"; shift
  if "$@" >/dev/null 2>&1; then echo "  ok    $what"; else echo "  FAIL  $what"; failed=$((failed + 1)); fi
}
not() { ! "$@"; }

trap 'bash "$HERE/source_login.sh" drop "$PROBE"; bash "$HERE/mongo_login.sh" drop "$PROBE"' EXIT

# ---- Postgres, from a container on the sources' network, as a rollout is
read -r LOGIN PASSWORD <<<"$(bash "$HERE/source_login.sh" create "$PROBE" "$TASK")"
as_rollout() {    # as_rollout <database> <sql>
  PGPASSWORD="$PASSWORD" docker run --rm --network "$NETWORK" -e PGPASSWORD postgres:16 \
    psql -X -At -v ON_ERROR_STOP=1 -h elt-postgres -U "$LOGIN" -d "$1" -c "$2"
}
says() { [[ "$(as_rollout "$TASK" "$1" 2>/dev/null)" == "$2" ]]; }
refused() {    # refused <sql>: the server has to say that the right is missing, so a typing mistake does not pass
  local answer; answer="$(as_rollout "$TASK" "$1" 2>&1)" && return 1
  grep -q "permission denied\|must be owner" <<<"$answer"
}
TABLE="$(docker exec elt-postgres psql -X -At -U postgres -d "$TASK" \
  -c "select min(table_name) from information_schema.tables where table_schema = 'public'")"

echo "Postgres ($TASK, table $TABLE):"
ok "a rollout's login can read the task's tables" as_rollout "$TASK" "select * from \"$TABLE\" limit 1"
ok "it is not an admin and cannot make logins or databases" says \
  "select rolsuper or rolcreaterole or rolcreatedb or rolreplication or rolbypassrls from pg_roles where rolname = current_user" f
ok "it belongs to the task's readers and to no other group" says \
  "select string_agg(rolname, ',') from pg_roles where rolname <> current_user and pg_has_role(current_user, oid, 'member')" "readers_of_$TASK"
ok "it cannot add rows" refused "insert into \"$TABLE\" select * from \"$TABLE\""
ok "it cannot delete rows" refused "delete from \"$TABLE\""
ok "it cannot empty a table" refused "truncate \"$TABLE\""
ok "it cannot drop a table" refused "drop table \"$TABLE\""
ok "it cannot make a table" refused "create table public.made_by_a_rollout (x integer)"
ok "it cannot make a temporary table" refused "create temporary table made_by_a_rollout (x integer)"
ok "it cannot store a large object" refused "select lo_create(0)"
ok "... nor one with something in it" refused "select lo_from_bytea(0, 'x')"
ok "it cannot connect to another database" not as_rollout postgres "select 1"
ok "the admin has no password, so no network sign-in" bash "$HERE/source_login.sh" check-closed
ok "the admin cannot sign in from the sources' network with the published password" not \
  docker run --rm --network "$NETWORK" -e PGPASSWORD=testelt postgres:16 psql -X -h elt-postgres -U postgres -c "select 1"

# ---- MongoDB, in the same way
COLLECTION="$(bash "$HERE/mongo_login.sh" admin "print(admin.getSiblingDB('$TASK').getCollectionNames()[0] ?? '')")"
mongo_as() {    # mongo_as <user:password@, or nothing> <javascript>; `task` is the task's database
  docker run --rm --network "$NETWORK" mongo:8.0 mongosh --nodb --quiet --eval \
    "const server = connect('mongodb://$1elt-mongodb:27017/admin?directConnection=true'), task = server.getSiblingDB('$TASK'); $2"
}
mongo_refuses() {    # mongo_refuses <login> <javascript>: it has to say that the right is missing
  local answer; answer="$(mongo_as "$1" "try { $2; print('it worked'); } catch (e) { print(e.codeName); }" 2>&1)"
  [[ "$answer" == "Unauthorized" ]]
}
echo "MongoDB ($TASK, collection ${COLLECTION:-none}):"
ok "nobody gets in without a login" mongo_refuses "" "server.adminCommand({listDatabases: 1})"
if [[ -n "$COLLECTION" ]]; then
  read -r LOGIN PASSWORD <<<"$(bash "$HERE/mongo_login.sh" create "$PROBE" "$TASK")"
  MINE="$LOGIN:$PASSWORD@"
  ok "a rollout's login can read the task's collections" mongo_as "$MINE" "quit(task['$COLLECTION'].findOne() ? 0 : 1)"
  ok "it cannot add to them" mongo_refuses "$MINE" "task['$COLLECTION'].insertOne({x: 1})"
  ok "it cannot change them" mongo_refuses "$MINE" "task['$COLLECTION'].updateOne({}, {\$set: {x: 1}})"
  ok "it cannot delete from them" mongo_refuses "$MINE" "task['$COLLECTION'].deleteOne({})"
  ok "it cannot make a collection" mongo_refuses "$MINE" "task.createCollection('made_by_a_rollout')"
  ok "it cannot write to another database" mongo_refuses "$MINE" "server.getSiblingDB('made_by_a_rollout').x.insertOne({x: 1})"
  ok "it cannot read another database" mongo_refuses "$MINE" "server.getSiblingDB('another_task').x.findOne()"
  ok "it cannot make logins" mongo_refuses "$MINE" "server.createUser({user: 'x', pwd: 'x', roles: []})"
fi

# ---- everything the rollouts share
echo "as loaded:"
ok "Postgres, MongoDB and S3 hold exactly what was loaded" "$HOME/elt-venv/bin/python" "$HERE/source_fingerprint.py" "$TASK"

# ---- the containers
echo "containers:"
for source in "${SOURCES[@]}"; do
  mounts="$(docker inspect "$source" --format '{{range .Mounts}}{{if eq .Type "bind"}}{{.Destination}} {{end}}{{end}}')"
  expected=""; [[ "$source" != "elt-api" ]] || expected="/app "
  ok "$source has no folder or socket of this VM${expected:+ but its own code}" test "$mounts" = "$expected"
  ok "$source has no extra privileges" test \
    "$(docker inspect "$source" --format '{{.HostConfig.Privileged}} {{len .HostConfig.CapAdd}} {{.HostConfig.PidMode}}{{.HostConfig.IpcMode}}')" = "false 0 private"
done
ok "the S3 stand-in offers S3 and nothing else" test \
  "$(curl -s http://localhost:4566/_localstack/health | jq -r '[.services | to_entries[] | select(.value != "disabled") | .key] | join(",")')" = "s3"

# ---- the network, each time from inside that container's own network
connects() {    # connects <container> <host> <port>
  docker run --rm --network "container:$1" python:3.11-slim python -c '
import socket, sys
socket.create_connection((sys.argv[1], int(sys.argv[2])), timeout=6).close()' "$2" "$3"
}
VM_ADDRESS="$(docker network inspect "$NETWORK" --format '{{(index .IPAM.Config 0).Gateway}}')"
echo "network:"
for source in "${SOURCES[@]}"; do
  # shellcheck disable=SC2086
  ok "$source cannot open a connection to the internet" not connects "$source" $OUTSIDE
  ok "$source cannot open one to this VM" not connects "$source" "$VM_ADDRESS" 22
  ok "$source still reaches another source" connects "$source" elt-postgres 5432
done
ok "this VM itself does reach the internet, so the refusals above mean something" \
  timeout 8 bash -c "exec 3<>/dev/tcp/${OUTSIDE/ //}"
ok "Airbyte's container still reaches the internet" \
  docker exec airbyte-abctl-control-plane timeout 8 bash -c "exec 3<>/dev/tcp/${OUTSIDE/ //}"

echo
if (( failed == 0 )); then echo "Every check passed."; else echo "$failed check(s) FAILED."; exit 1; fi
