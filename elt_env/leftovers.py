"""After a run: is anything a rollout owned still there?

A rollout owns a container, a network guard, a folder and a login to the
Postgres source on the machine that runs Docker, an Airbyte workspace, and a
database with its own login in the warehouse. Cleanup removes all of them; this looks afterwards, so that a
cleanup that failed quietly is noticed.

No answer is not "nothing there". If the machine that runs Docker cannot be
asked, the report says so instead of saying nothing was left: the same lost
connection that stops the question is what stops the cleanup. (A run on
2026-12-15 lost its connection while the laptop slept, could remove nothing on
the VM, and then reported "nothing left behind" with four containers there.)
"""

from __future__ import annotations

import asyncio

from elt_env.destination import Destination


# What scripts/vm/leftovers.sh lists, one kind per line.
ON_THE_HOST = ("containers", "guards", "folders", "source_logins", "workspaces")
NOT_CHECKED = "not checked"     # the key under which `find_leftovers` says why the host could not be asked


async def find_leftovers(host, destination: Destination, host_scripts: str = "elt-env/scripts/vm") -> dict[str, list[str]]:
    """What is left, by kind. Every list is empty after a clean run.

    If the machine that runs Docker did not answer, or answered without one of
    its kinds, the result has a `NOT_CHECKED` entry with the reason.
    """
    left: dict[str, list[str]] = {}
    try:
        listed = await host.run(["bash", f"{host_scripts}/leftovers.sh"], timeout=120)
        exit_code, output, problem = listed.exit_code, listed.stdout, listed.stderr.strip().splitlines()[-1:] or [""]
    except Exception as error:      # no connection at all
        exit_code, output, problem = -1, "", [f"{type(error).__name__}: {error}"]
    for line in output.splitlines():
        kind, _, names = line.partition(":")
        left[kind.strip()] = names.split()
    missing = [kind for kind in ON_THE_HOST if kind not in left]
    if exit_code != 0 or missing:
        why = f"exit {exit_code}" + (f", {problem[0][:200]}" if problem[0] else "") + (
            f"; no answer about: {', '.join(missing)}" if missing else "")
        left[NOT_CHECKED] = [why]
    left["warehouse"] = await asyncio.to_thread(destination.rollout_spaces)
    return left


def describe(left: dict[str, list[str]]) -> str:
    """One line a person can read."""
    remaining = {kind: names for kind, names in left.items() if names and kind != NOT_CHECKED}
    found = "LEFT BEHIND: " + "; ".join(f"{kind}: {' '.join(names)}" for kind, names in remaining.items()) if remaining else ""
    if left.get(NOT_CHECKED):
        unchecked = ("COULD NOT CHECK the machine that runs Docker (" + " ".join(left[NOT_CHECKED]) + "): containers, "
                     "network guards, folders, source logins and Airbyte workspaces may be left there. Look with scripts/vm/leftovers.sh "
                     "on that machine and remove them with remove_rollout.sh and `airbyte_jobs.sh delete-workspace`")
        return unchecked + (". " + found if found else ". Nothing is left in the warehouse")
    return found or "nothing left behind"
