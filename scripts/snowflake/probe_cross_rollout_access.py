"""Can one rollout reach another rollout's tables in Snowflake? It must not.

This used to be a check of its own. It is now the Snowflake run of the checks
every destination has to pass (elt_env/conformance.py), which cover what it
covered and more: two rollout spaces are made the way the environment makes
them, and one rollout tries to see, read, copy, create in, change and drop the
other's table, to take on its role and to read its queries. Every statement is
first run by the owner, so a refusal is a refusal and not a typing mistake.

Usage:
    uv run --extra snowflake python scripts/snowflake/probe_cross_rollout_access.py

which is the same as
    uv run --extra snowflake python scripts/check_destination.py --destination snowflake
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import check_destination  # noqa: E402  (scripts/check_destination.py)

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--destination", "snowflake"]
    check_destination.main()
