"""Create (or drop) the Snowflake database one rollout works in.

Run as the service login ELT_HARNESS. This does what the benchmark's own runner
does before each task (`_prepare_snowflake` in agents/common/warehouse.py), with
one database per rollout:

  create   a fresh database and, inside it, an empty schema named after the task;
           the agent's role may use the database and create schemas in it
           (Airbyte needs that for its AIRBYTE_INTERNAL schema) and owns the
           task schema
  drop     remove the database and everything in it
  clone    copy an existing database under a new name (Snowflake copies no data
           for this, so it is quick); used to keep a clean load aside, and what a
           transform-only start would use

The agent's role gets no rights on any other database.

Usage:
    uv run --with snowflake-connector-python python scripts/snowflake/prepare_rollout_db.py create --database ELT_DRYRUN --task human_resources
    uv run --with snowflake-connector-python python scripts/snowflake/prepare_rollout_db.py drop   --database ELT_DRYRUN
    uv run --with snowflake-connector-python python scripts/snowflake/prepare_rollout_db.py clone  --database ELT_DRYRUN_CLEAN --source ELT_DRYRUN
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import snowflake.connector

REPO_ROOT = Path(__file__).resolve().parents[2]
CREDENTIALS = json.loads((REPO_ROOT / "snowflake_credential.json").read_text())


def identifier(name: str) -> str:
    """Upper-case and validate a database or schema name.

    Airbyte's Snowflake destination and the benchmark's evaluator use unquoted
    names, which Snowflake stores in upper case, so the same is done here.
    """
    name = name.upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9_]*", name):
        raise SystemExit(f"not a plain identifier: {name!r}")
    return name


def connect():
    harness = CREDENTIALS["harness"]
    return snowflake.connector.connect(
        account=CREDENTIALS["account"], user=harness["user"], role=harness["role"],
        warehouse=CREDENTIALS["warehouse"],
        private_key_file=str(REPO_ROOT / harness["private_key_file"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("action", choices=["create", "drop", "clone"])
    parser.add_argument("--database", required=True, help="database for this rollout")
    parser.add_argument("--task", help="task name; becomes the schema (needed for create)")
    parser.add_argument("--source", help="database to copy (needed for clone)")
    args = parser.parse_args()

    database = identifier(args.database)
    agent_role = CREDENTIALS["agent"]["role"]
    start = time.monotonic()
    with connect() as connection:
        cursor = connection.cursor()
        if args.action == "drop":
            cursor.execute(f"drop database if exists {database}")
            print(f"dropped database {database}")
        elif args.action == "clone":
            if not args.source:
                raise SystemExit("--source is required for clone")
            # The harness role inherits the agent's role, so it can read and copy what the agent built.
            cursor.execute(f"create or replace database {database} clone {identifier(args.source)}")
            print(f"cloned {identifier(args.source)} into {database}")
        else:
            if not args.task:
                raise SystemExit("--task is required for create")
            schema = identifier(args.task)
            cursor.execute(f"create or replace database {database}")
            cursor.execute(f"create schema {database}.{schema}")
            cursor.execute(f"grant usage, create schema on database {database} to role {agent_role}")
            cursor.execute(f"grant ownership on schema {database}.{schema} to role {agent_role}")
            print(f"created database {database} with empty schema {schema}, usable by {agent_role}")
    print(f"took {time.monotonic() - start:.1f} s")


if __name__ == "__main__":
    main()
