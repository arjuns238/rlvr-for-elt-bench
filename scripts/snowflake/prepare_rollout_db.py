"""Create (or drop, or copy) the Snowflake database one rollout works in, by hand.

The environment does this itself for every rollout; this script is for doing
it from the command line. The SQL lives in elt_env/snowflake.py:

  create   a fresh database with an empty schema named after the task, and a
           user and role of its own that can reach only that database
  drop     remove the database, everything in it, and its user and role
  clone    copy an existing database under a new name (Snowflake copies no data
           for this, so it is quick); used to keep a clean load aside, and what a
           transform-only start would use

Runs as the service login ELT_HARNESS, from snowflake_credential.json.

Usage:
    uv run --extra snowflake python scripts/snowflake/prepare_rollout_db.py create --database ELT_DRYRUN --task human_resources
    uv run --extra snowflake python scripts/snowflake/prepare_rollout_db.py drop   --database ELT_DRYRUN
    uv run --extra snowflake python scripts/snowflake/prepare_rollout_db.py clone  --database ELT_DRYRUN_CLEAN --source ELT_DRYRUN
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from elt_env.snowflake import SnowflakeDestination, identifier

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("action", choices=["create", "drop", "clone"])
    parser.add_argument("--database", required=True, help="database for this rollout")
    parser.add_argument("--task", help="task name; becomes the schema (needed for create)")
    parser.add_argument("--source", help="database to copy (needed for clone)")
    args = parser.parse_args()

    destination = SnowflakeDestination(REPO_ROOT / "snowflake_credential.json")
    database = identifier(args.database)
    start = time.monotonic()
    if args.action == "drop":
        destination.drop_rollout_space(database)
        print(f"dropped database {database}")
    elif args.action == "clone":
        if not args.source:
            parser.error("--source is required for clone")
        destination.clone_rollout_space(database, args.source)
        print(f"cloned {identifier(args.source)} into {database}")
    else:
        if not args.task:
            parser.error("--task is required for create")
        login = destination.create_rollout_space(database, args.task)
        print(f"created database {database} with empty schema {identifier(args.task)}, "
              f"and the login {login.username} / role {login.role} that can reach only it (password not shown)")
    print(f"took {time.monotonic() - start:.1f} s")


if __name__ == "__main__":
    main()
