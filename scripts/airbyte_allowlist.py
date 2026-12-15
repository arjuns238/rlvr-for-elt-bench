"""Write the list of names Airbyte's cluster may look up (for scripts/vm/airbyte_dns.sh).

    uv run --extra snowflake python scripts/airbyte_allowlist.py human_resources airline > runs/airbyte_allowed_names.txt

Airbyte's connectors run in their own cluster with their own way out to the
internet. scripts/vm/airbyte_dns.sh limits which outside names that cluster can
look up to the ones printed here, so that a rollout cannot have Airbyte fetch a
file from somewhere else. The list is built for the tasks you name:

  - the warehouse's own addresses, asked from the warehouse account
  - the hosts of those tasks' flat files, and for Google Drive the one host it
    sends a download on to
  - the benchmark's source containers, which Airbyte reaches by name

Give every task you are going to run: a task whose flat-file host is missing
could not be loaded. Needs the warehouse credentials (snowflake_credential.json).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.parse import urlsplit

from elt_env import official
from elt_env.destination import DESTINATIONS, make_destination

REPO_ROOT = Path(__file__).resolve().parents[1]
# A Google Drive download link answers with a redirect to this host.
REDIRECTS = {"drive.google.com": ["drive.usercontent.google.com"]}
# The benchmark's source containers (ELT-Bench elt-docker/docker-compose.yml); host.docker.internal
# is the name its MongoDB uses for itself.
SOURCE_CONTAINERS = ["elt-postgres", "elt-mongodb", "elt-localstack", "elt-api", "host.docker.internal"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tasks", nargs="+", metavar="task")
    parser.add_argument("--destination", default="snowflake", choices=DESTINATIONS, help="the warehouse rollouts load into")
    args = parser.parse_args()
    tasks = args.tasks
    destination = make_destination(args.destination, REPO_ROOT)
    names = set(SOURCE_CONTAINERS) | set(destination.allowed_hosts())
    for task in tasks:
        for flat_file in official.task_config(task, destination.name).get("flat_files", []):
            host = urlsplit(str(flat_file["path"])).hostname
            if host:
                names.add(host.lower())
                names.update(REDIRECTS.get(host.lower(), []))
    print("\n".join(sorted(names)))


if __name__ == "__main__":
    main()
