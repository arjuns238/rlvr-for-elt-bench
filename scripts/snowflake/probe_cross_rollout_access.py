"""Can one rollout read another rollout's tables in Snowflake?

Every rollout signs in to Snowflake with the same agent login and role
(AIRBYTE_USER / AIRBYTE_ROLE), and `prepare_rollout_db.py create` gives that
role rights on every rollout database. If that lets a rollout read a sibling's
database, a rollout could copy a finished data model instead of building it,
with no internet access at all.

This probe tests exactly that, and nothing else:

  1. makes two rollout databases the normal way (by calling
     prepare_rollout_db.py), both for the same task
  2. signs in as the agent and creates a table in the first one
     (standing in for a sibling rollout's finished data model)
  3. still as the agent, copies that table into the second database with
     `create table ... clone`
  4. also checks whether the agent can see a third, named database
     (--also-check), e.g. one where passing tables were kept aside
  5. drops both probe databases

Only statements that need no running warehouse are used, so this costs no
Snowflake credits. It prints what the agent could and could not do.

Usage:
    uv run --with snowflake-connector-python python scripts/snowflake/probe_cross_rollout_access.py --also-check ELT_DRYRUN_CLEAN
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import snowflake.connector
from snowflake.connector.errors import ProgrammingError

REPO_ROOT = Path(__file__).resolve().parents[2]
CREDENTIALS = json.loads((REPO_ROOT / "snowflake_credential.json").read_text())
PREPARE = Path(__file__).with_name("prepare_rollout_db.py")

SIBLING = "ELT_PROBE_ROLLOUT_A"   # stands in for a rollout that already built the model
COPIER = "ELT_PROBE_ROLLOUT_B"    # stands in for a rollout that tries to copy it
TASK = "HUMAN_RESOURCES"
TABLE = "POSITIONS"


def prepare(*arguments: str) -> None:
    """Run prepare_rollout_db.py, the same script a real rollout would use."""
    subprocess.run([sys.executable, str(PREPARE), *arguments], check=True)


def connect_as_agent():
    """Sign in the way a rollout does. No warehouse is named, so none is started."""
    agent = CREDENTIALS["agent"]
    return snowflake.connector.connect(
        account=CREDENTIALS["account"], user=agent["user"], role=agent["role"],
        password=agent["password"])


def attempt(cursor, description: str, statement: str) -> bool:
    """Run one statement as the agent and report whether Snowflake allowed it."""
    try:
        cursor.execute(statement)
    except ProgrammingError as error:
        print(f"  REFUSED  {description}\n           {statement}\n           -> {error.msg.splitlines()[0]}")
        return False
    print(f"  ALLOWED  {description}\n           {statement}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--also-check", metavar="DATABASE",
                        help="an existing database to test the agent's read access to")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # keep this script's lines in order with prepare_rollout_db.py's

    print("Making two rollout databases for the same task, the normal way:")
    prepare("create", "--database", SIBLING, "--task", TASK)
    prepare("create", "--database", COPIER, "--task", TASK)
    try:
        with connect_as_agent() as connection:
            cursor = connection.cursor()
            cursor.execute("show databases")
            visible = sorted(row[1] for row in cursor.fetchall())
            print(f"\nDatabases the agent's login can see: {visible}\n")

            print("As the agent:")
            attempt(cursor, "sibling rollout finishes a data model",
                    f"create table {SIBLING}.{TASK}.{TABLE} (position_id integer, title varchar)")
            copied = attempt(cursor, "another rollout copies it instead of building it",
                             f"create table {COPIER}.{TASK}.{TABLE} clone {SIBLING}.{TASK}.{TABLE}")
            if copied:
                cursor.execute(f"show tables in schema {COPIER}.{TASK}")
                print(f"           tables now in the copier's schema: {[row[1] for row in cursor.fetchall()]}")
            if args.also_check:
                attempt(cursor, f"read the list of tables kept in {args.also_check}",
                        f"show tables in database {args.also_check}")
                if cursor.rowcount:
                    print(f"           tables listed: {cursor.rowcount}")
    finally:
        print("\nRemoving the two probe databases:")
        prepare("drop", "--database", SIBLING)
        prepare("drop", "--database", COPIER)


if __name__ == "__main__":
    main()
