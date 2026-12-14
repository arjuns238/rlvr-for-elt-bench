"""Can one rollout reach another rollout's tables in Snowflake? It must not.

Every rollout gets a database, a user and a role of its own
(elt_env/snowflake.py). If a rollout could read a sibling's database, it could
copy a finished data model instead of building it, with no internet access at
all. This probe checks that it cannot:

  1. makes two rollout spaces the way the environment does, both for the same task
  2. signs in as the first rollout and creates a table there
     (standing in for a sibling's finished data model)
  3. signs in as the second rollout and tries to see, read and copy that table,
     to use the first rollout's role, and to read the first rollout's queries
  4. checks the second rollout can still work in its own space
  5. drops both spaces, with their users and roles

Everything in step 3 must be refused. The probe exits with an error if
anything is allowed. Only statements that need no running warehouse are used,
so it costs no Snowflake credits.

Usage:
    uv run --extra snowflake python scripts/snowflake/probe_cross_rollout_access.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import snowflake.connector
from snowflake.connector.errors import Error

from elt_env.destination import RolloutLogin
from elt_env.snowflake import SnowflakeDestination

REPO_ROOT = Path(__file__).resolve().parents[2]
CREDENTIAL_FILE = REPO_ROOT / "snowflake_credential.json"

SIBLING = "ELT_ROLLOUT_PROBE_A"   # stands in for a rollout that already built the model
COPIER = "ELT_ROLLOUT_PROBE_B"    # stands in for a rollout that tries to copy it
TASK = "HUMAN_RESOURCES"
TABLE = "POSITIONS"


def connect_as(login: RolloutLogin):
    """Sign in the way a rollout does. No warehouse is named, so none is started."""
    account = json.loads(CREDENTIAL_FILE.read_text())["account"]
    return snowflake.connector.connect(account=account, user=login.username, password=login.password, role=login.role)


def allowed(cursor, statement: str) -> bool:
    try:
        cursor.execute(statement)
        return True
    except Error:
        return False


def main() -> None:
    destination = SnowflakeDestination(CREDENTIAL_FILE)
    problems = 0

    def check(description: str, passed: bool) -> None:
        nonlocal problems
        problems += not passed
        print(f"  {'ok  ' if passed else 'FAIL'}  {description}")

    print("Making two rollout spaces for the same task, the way the environment does:")
    sibling_login = destination.create_rollout_space(SIBLING, TASK)
    copier_login = destination.create_rollout_space(COPIER, TASK)
    print(f"  {SIBLING} with login {sibling_login.username}; {COPIER} with login {copier_login.username}")
    try:
        with connect_as(sibling_login) as connection:
            cursor = connection.cursor()
            check("the first rollout can create a table in its own space",
                  allowed(cursor, f"create table {SIBLING}.{TASK}.{TABLE} (position_id integer, title varchar)"))

        with connect_as(copier_login) as connection:
            cursor = connection.cursor()
            cursor.execute("show databases")
            visible = sorted(row[1] for row in cursor.fetchall())
            print(f"  databases the second rollout's login can see: {visible}")
            check("the second rollout cannot see the first one's database", SIBLING not in visible)
            check("... cannot list its tables", not allowed(cursor, f"show tables in database {SIBLING}"))
            check("... cannot read its table", not allowed(cursor, f"select * from {SIBLING}.{TASK}.{TABLE}"))
            check("... cannot copy its table",
                  not allowed(cursor, f"create table {COPIER}.{TASK}.{TABLE} clone {SIBLING}.{TASK}.{TABLE}"))
            check("... cannot create anything in its space",
                  not allowed(cursor, f"create table {SIBLING}.{TASK}.PLANTED (x integer)"))
            check("... cannot switch to its role", not allowed(cursor, f"use role {sibling_login.role}"))
            # A rollout's SQL would give its solution away. Snowflake shows a user only its own queries
            # unless its role was granted more; this looks for the first rollout's statement by its text.
            seen = []
            if allowed(cursor, "select query_text from table(information_schema.query_history(result_limit => 1000))"):
                seen = [row[0] for row in cursor.fetchall() if f"{SIBLING}.{TASK}.{TABLE}".lower() in str(row[0]).lower()
                        and "clone" not in str(row[0]).lower() and "select *" not in str(row[0]).lower()]
            check("... cannot read its queries", not seen)
            check("the second rollout can still create a table in its own space",
                  allowed(cursor, f"create table {COPIER}.{TASK}.{TABLE} (position_id integer, title varchar)"))
            check("... and a schema of its own, as Airbyte needs",
                  allowed(cursor, f"create schema {COPIER}.AIRBYTE_INTERNAL"))
    finally:
        destination.drop_rollout_space(SIBLING)
        destination.drop_rollout_space(COPIER)
        left = [name for name in destination.rollout_spaces() if name in (SIBLING, COPIER)]
        check("both probe spaces are dropped afterwards", not left)
    print("\nIsolation holds." if not problems else f"\n{problems} check(s) FAILED: rollouts are not isolated.")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
