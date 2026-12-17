#!/usr/bin/env bash
# Runs ON the VM. Who may sign in to the benchmark's Postgres source, and with what rights.
#
#   source_login.sh create <run name> <database>   make a rollout's own login; prints "<user> <password>"
#   source_login.sh drop <run name>                remove it (safe when there is none)
#   source_login.sh list                           the rollout logins that exist, one per line
#   source_login.sh prepare <database>             after a task's data is loaded: let rollouts of it read it
#   source_login.sh admin-open | admin-close       let the admin sign in over the network, or stop that
#   source_login.sh check-closed                   fails unless the admin cannot sign in over the network
#
# The benchmark gives an agent Postgres's admin login, whose password is published.
# An admin can do far more than read the task's tables: change them, and use the
# server itself. So a rollout gets a login of its own instead. It may connect to its
# task's database and read the tables there, and nothing else. It is the rollout's
# alone, not shared, because a login may always change its own password and stop its
# own sessions, and with a shared one a rollout could do that to its siblings.
#
# The admin has no password outside the minutes in which the benchmark's own loader
# runs (start_sources.sh), and Postgres refuses a network sign-in without one. These
# scripts reach it through the container's local socket, which only this VM's user can.
set -euo pipefail

CONTAINER="elt-postgres"
LOADER_PASSWORD="testelt"       # the published one, which the benchmark's loaders have written in them
CONNECTIONS=20                  # per rollout: Postgres takes 100 in all, and a group is four rollouts

admin() {    # admin <database>: run the SQL on standard input as Postgres's admin
  docker exec -i "$CONTAINER" psql -X -q -At -v ON_ERROR_STOP=1 -U postgres -d "$1"
}

plain_name() {    # only names that need no escaping inside the SQL below
  [[ "$1" =~ ^[A-Za-z0-9_][A-Za-z0-9_-]*$ ]] || { echo "not a plain name: $1" >&2; exit 2; }
}

login_of() {    # a rollout's login is named after it
  local login; login="rollout_$(tr 'A-Z-' 'a-z_' <<<"$1")"
  (( ${#login} <= 63 )) || { echo "name too long for a Postgres login: $login" >&2; exit 2; }
  echo "$login"
}

case "${1:-}" in
  create)
    RUN="${2:?run name}"; DATABASE="${3:?database}"; plain_name "$RUN"; plain_name "$DATABASE"
    LOGIN="$(login_of "$RUN")"
    PASSWORD="$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n')"
    # The SQL goes over standard input, because command lines show up in process lists.
    admin postgres <<SQL
create role "$LOGIN" login password '$PASSWORD' nosuperuser nocreatedb nocreaterole noreplication nobypassrls
  connection limit $CONNECTIONS;
grant "readers_of_$DATABASE" to "$LOGIN";
SQL
    echo "$LOGIN $PASSWORD"
    ;;
  drop)
    RUN="${2:?run name}"; plain_name "$RUN"
    LOGIN="$(login_of "$RUN")"
    if [[ "$(admin postgres <<<"select count(*) from pg_roles where rolname = '$LOGIN';")" == "0" ]]; then exit 0; fi
    admin postgres >/dev/null <<SQL
alter role "$LOGIN" nologin;
select pg_terminate_backend(pid) from pg_stat_activity where usename = '$LOGIN';
SQL
    # Anything it managed to own would keep it from being dropped.
    OWNED_IN="$(admin postgres <<<"select distinct d.datname from pg_shdepend s join pg_database d on d.oid = s.dbid
      where s.refclassid = 'pg_authid'::regclass and s.refobjid = '\"$LOGIN\"'::regrole;")"
    while read -r database; do
      [[ -z "$database" ]] || admin "$database" <<<"drop owned by \"$LOGIN\";"
    done <<<"$OWNED_IN"
    admin postgres <<<"drop role \"$LOGIN\";"
    ;;
  list)
    admin postgres <<<"select rolname from pg_roles where rolname like 'rollout\\_%' order by 1;"
    ;;
  prepare)
    DATABASE="${2:?database}"; plain_name "$DATABASE"
    # A new database lets everybody connect and make temporary tables. That is taken back
    # for every database, each time, because the loader makes the task's database anew.
    admin postgres <<SQL
select format('revoke all on database %I from public', datname) from pg_database where datallowconn \gexec
select 'create role "readers_of_$DATABASE" nologin'
  where not exists (select from pg_roles where rolname = 'readers_of_$DATABASE') \gexec
grant connect on database "$DATABASE" to "readers_of_$DATABASE";
SQL
    admin "$DATABASE" <<SQL
revoke all on schema public from public;
grant usage on schema public to "readers_of_$DATABASE";
grant select on all tables in schema public to "readers_of_$DATABASE";
-- Postgres lets every login store "large objects", outside any table, and let others read them.
revoke execute on function lo_creat(integer), lo_create(oid), lo_from_bytea(oid, bytea) from public;
SQL
    ;;
  admin-open)
    admin postgres <<<"alter role postgres password '$LOADER_PASSWORD';"
    ;;
  admin-close)
    admin postgres <<<"alter role postgres password null;"
    ;;
  check-closed)
    if [[ "$(admin postgres <<<"select count(*) from pg_authid where rolsuper and rolpassword is not null;")" != "0" ]]; then
      echo "Postgres's admin can sign in over the network; run start_sources.sh <task>, which closes that" >&2; exit 1
    fi
    ;;
  *)
    sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
