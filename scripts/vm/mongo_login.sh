#!/usr/bin/env bash
# Runs ON the VM. Who may sign in to the benchmark's MongoDB source, and with what rights.
# The counterpart of source_login.sh, which does this for Postgres.
#
#   mongo_login.sh set-up                         after the container starts: replica set and admin (safe to repeat)
#   mongo_login.sh create <run name> <database>   make a rollout's own login; prints "<user> <password>"
#   mongo_login.sh drop <run name>                remove it (safe when there is none)
#   mongo_login.sh list                           the rollout logins that exist, one per line
#   mongo_login.sh admin <javascript>             run something as the admin
#   mongo_login.sh check-closed                   fails unless MongoDB refuses whoever does not sign in
#
# The benchmark starts MongoDB without logins: whoever reaches it can change everything
# in it. sources.override.yml turns logins on. A rollout's can read its task's database
# and do nothing else; it exists only as long as the rollout.
#
# The admin's password is made once and kept inside the container's own volume, where
# only this VM's user can read it, through Docker. No password is on a command line.
set -euo pipefail

CONTAINER="elt-mongodb"
# Sign in as the admin from inside the container. `admin` is then the admin database.
AS_ADMIN='const fs = require("fs"), FILE = "/data/configdb/admin-password";
const admin = connect("mongodb://localhost:27017/admin?directConnection=true");
if (admin.auth("admin", fs.readFileSync(FILE, "utf8")).ok !== 1) throw new Error("the admin cannot sign in");'

javascript() {    # javascript <code> [name=value ...]: the values reach the code as process.env.<name>
  local code="$1" pair names=(); shift
  for pair in "$@"; do export "${pair%%=*}=${pair#*=}"; names+=(-e "${pair%%=*}"); done
  docker exec ${names[@]+"${names[@]}"} "$CONTAINER" mongosh --nodb --quiet --eval "$code"
}

plain_name() {
  [[ "$1" =~ ^[A-Za-z0-9_][A-Za-z0-9_-]*$ ]] || { echo "not a plain name: $1" >&2; exit 2; }
}

login_of() { echo "rollout_$(tr 'A-Z-' 'a-z_' <<<"$1")"; }

case "${1:-}" in
  set-up)
    # MongoDB accepts the first user, and the start of its replica set, from inside the container without a login.
    javascript '
const fs = require("fs"), FILE = "/data/configdb/admin-password";
const admin = connect("mongodb://localhost:27017/admin?directConnection=true");
const wait = (what, so) => { for (let i = 0; i < 60; i++) { if (so()) return; sleep(1000); } throw new Error("waited a minute for " + what); };
const signIn = () => { try { return admin.auth("admin", fs.readFileSync(FILE, "utf8")).ok === 1; } catch (e) { return false; } };
const primary = () => admin.hello().isWritablePrimary;
if (!signIn()) {
  if (!primary()) {
    try { admin.adminCommand({replSetInitiate: {_id: "rs0", members: [{_id: 0, host: "host.docker.internal:27017"}]}}); }
    catch (e) { if (e.codeName !== "AlreadyInitialized") throw e; }
  }
  wait("the replica set", primary);
  if (!fs.existsSync(FILE)) fs.writeFileSync(FILE, require("crypto").randomBytes(24).toString("hex"), {mode: 0o600});
  admin.createUser({user: "admin", pwd: fs.readFileSync(FILE, "utf8"), roles: ["root"]});
  if (!signIn()) throw new Error("the new admin cannot sign in");
}
wait("the replica set", primary);' >/dev/null
    ;;
  create)
    RUN="${2:?run name}"; DATABASE="${3:?database}"; plain_name "$RUN"; plain_name "$DATABASE"
    LOGIN="$(login_of "$RUN")"
    PASSWORD="$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n')"
    javascript "$AS_ADMIN"'
admin.createUser({user: process.env.LOGIN, pwd: process.env.PASSWORD, roles: [{role: "read", db: process.env.DATABASE}]});' \
      "LOGIN=$LOGIN" "PASSWORD=$PASSWORD" "DATABASE=$DATABASE" >/dev/null
    echo "$LOGIN $PASSWORD"
    ;;
  drop)
    RUN="${2:?run name}"; plain_name "$RUN"
    javascript "$AS_ADMIN"'
if (admin.getUser(process.env.LOGIN)) admin.dropUser(process.env.LOGIN);' "LOGIN=$(login_of "$RUN")" >/dev/null
    ;;
  list)
    javascript "$AS_ADMIN"'
admin.getUsers({filter: {user: /^rollout_/}}).users.forEach(user => print(user.user));'
    ;;
  admin)
    javascript "$AS_ADMIN$(printf '\n%s' "${2:?javascript}")"
    ;;
  check-closed)
    ANSWER="$(javascript '
try { connect("mongodb://localhost:27017/admin?directConnection=true").adminCommand({listDatabases: 1}); print("open"); }
catch (e) { print(e.codeName === "Unauthorized" ? "closed" : "no answer: " + e.message); }')"
    if [[ "$ANSWER" != "closed" ]]; then
      echo "MongoDB does not ask for a login ($ANSWER); run start_sources.sh <task>, which turns that on" >&2; exit 1
    fi
    ;;
  *)
    sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
