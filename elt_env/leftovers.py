"""After a run: is anything a rollout owned still there?

A rollout owns a container, a network guard and a folder on the machine that
runs Docker, an Airbyte workspace, and a database with its own login in the
warehouse. Cleanup removes all of them; this looks afterwards, so that a
cleanup that failed quietly is noticed.
"""

from __future__ import annotations

import asyncio

from elt_env.destination import Destination


async def find_leftovers(host, destination: Destination, host_scripts: str = "elt-env/scripts/vm") -> dict[str, list[str]]:
    """What is left, by kind. Every list is empty after a clean run."""
    left: dict[str, list[str]] = {}
    listed = await host.run(["bash", f"{host_scripts}/leftovers.sh"], timeout=120)
    for line in listed.stdout.splitlines():
        kind, _, names = line.partition(":")
        left[kind.strip()] = names.split()
    left["warehouse"] = await asyncio.to_thread(destination.rollout_spaces)
    return left


def describe(left: dict[str, list[str]]) -> str:
    """One line a person can read."""
    remaining = {kind: names for kind, names in left.items() if names}
    return "nothing left behind" if not remaining else "LEFT BEHIND: " + "; ".join(
        f"{kind}: {' '.join(names)}" for kind, names in remaining.items())
