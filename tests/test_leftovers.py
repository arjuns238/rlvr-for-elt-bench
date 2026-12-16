"""After a run: the report on what was left behind (elt_env/leftovers.py, scripts/vm/leftovers.sh).

The report is what a person reads to know that nothing is still running or billing. So the one
thing it must never do is say "nothing left behind" when it could not look. That happened once:
a run lost its connection to the VM while the laptop slept, could remove nothing there, and then
reported nothing left behind with four containers still on the VM.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from elt_env.leftovers import NOT_CHECKED, describe, find_leftovers
from elt_env.sandbox import HostResult

REPO_ROOT = Path(__file__).resolve().parents[1]
CLEAN = "containers: \nguards: \nfolders: \nsource_logins: \nworkspaces: \n"


class Host:
    def __init__(self, answer):
        self.answer = answer

    async def run(self, command, stdin=None, timeout=None):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class Warehouse:
    def __init__(self, spaces=()):
        self.spaces = list(spaces)

    def rollout_spaces(self):
        return self.spaces


def report(answer, spaces=()) -> str:
    return describe(asyncio.run(find_leftovers(Host(answer), Warehouse(spaces))))


def test_a_clean_answer_from_both_sides_is_nothing_left_behind():
    assert report(HostResult(0, CLEAN, "")) == "nothing left behind"


def test_what_is_left_is_named_by_kind():
    answer = HostResult(0, "containers: agent-a agent-b \nguards: 41 \nfolders: a \nsource_logins: rollout_a \nworkspaces: \n", "")
    assert report(answer, ["ELT_ROLLOUT_AB12"]) == (
        "LEFT BEHIND: containers: agent-a agent-b; guards: 41; folders: a; source_logins: rollout_a; warehouse: ELT_ROLLOUT_AB12")


NO_ANSWER = {
    "the connection timed out": HostResult(255, "", "ssh: connect to host 203.0.113.7 port 22: Operation timed out"),
    "no answer within the time limit": HostResult(124, "", "no answer from the host after 120 s"),
    "the listing script failed": HostResult(1, "", "Cannot connect to the Docker daemon"),
    "the connection could not even be tried": OSError("ssh not found"),
    "an empty answer": HostResult(0, "", ""),
    "an answer that stops half way": HostResult(0, "containers: \nguards: \n", ""),
}


@pytest.mark.parametrize("answer", NO_ANSWER.values(), ids=NO_ANSWER.keys())
def test_no_answer_from_the_machine_is_never_reported_as_nothing_left(answer):
    left = asyncio.run(find_leftovers(Host(answer), Warehouse()))
    said = describe(left)
    assert left[NOT_CHECKED] and "nothing left behind" not in said
    assert said.startswith("COULD NOT CHECK the machine that runs Docker") and "may be left there" in said
    assert "Nothing is left in the warehouse" in said               # what could be checked is still reported


def test_what_the_warehouse_still_holds_is_reported_next_to_a_machine_that_did_not_answer():
    said = report(HostResult(255, "", "ssh: connect to host: Operation timed out"), ["ELT_ROLLOUT_AB12"])
    assert "COULD NOT CHECK" in said and "Operation timed out" in said and "LEFT BEHIND: warehouse: ELT_ROLLOUT_AB12" in said


def test_what_a_half_answer_did_list_is_still_reported():
    said = report(HostResult(1, "containers: agent-a \n", "airbyte did not answer"))
    assert "COULD NOT CHECK" in said and "no answer about: guards, folders, source_logins, workspaces" in said
    assert "LEFT BEHIND: containers: agent-a" in said


# ---------------------------------------------------------------------------
# The listing script itself, with a made-up `docker` and a made-up Airbyte helper beside it
# ---------------------------------------------------------------------------

def run_listing(tmp_path, docker: str, airbyte: str, postgres: str = "true", mongodb: str = "true") -> subprocess.CompletedProcess:
    scripts = tmp_path / "vm"
    scripts.mkdir()
    shutil.copy(REPO_ROOT / "scripts" / "vm" / "leftovers.sh", scripts / "leftovers.sh")
    (scripts / "airbyte_jobs.sh").write_text("#!/bin/sh\n" + airbyte + "\n")
    (scripts / "source_login.sh").write_text("#!/bin/sh\n" + postgres + "\n")
    (scripts / "mongo_login.sh").write_text("#!/bin/sh\n" + mongodb + "\n")
    programs = tmp_path / "bin"
    programs.mkdir()
    (programs / "docker").write_text("#!/bin/sh\n" + docker + "\n")
    (programs / "docker").chmod(0o755)
    environment = {**os.environ, "HOME": str(tmp_path), "PATH": f"{programs}:{os.environ['PATH']}"}
    return subprocess.run(["bash", str(scripts / "leftovers.sh")], capture_output=True, text=True, env=environment, timeout=60)


TWO_WORKSPACES = r"printf 'w-default\tDefault Workspace\nw-rollout\thuman_resources-ab12cd34\n'"


def test_the_listing_names_containers_and_workspaces_and_leaves_the_default_workspace_out(tmp_path):
    (tmp_path / "rollouts" / "human_resources-ab12cd34").mkdir(parents=True)
    (tmp_path / "rollouts" / "dryrun1").mkdir()
    done = run_listing(tmp_path, docker="echo agent-human_resources-ab12cd34; echo some-other-container", airbyte=TWO_WORKSPACES,
                       postgres="echo rollout_human_resources_ab12cd34", mongodb="echo rollout_human_resources_ab12cd34")
    assert done.returncode == 0, done.stderr
    listed = dict(line.split(":", 1) for line in done.stdout.splitlines())
    assert listed["containers"].split() == ["agent-human_resources-ab12cd34"]
    assert listed["folders"].split() == ["human_resources-ab12cd34"] and listed["workspaces"].split() == ["w-rollout"]
    assert listed["source_logins"].split() == ["rollout_human_resources_ab12cd34"]


def test_the_listing_of_a_clean_machine_has_every_kind_and_nothing_in_it(tmp_path):
    done = run_listing(tmp_path, docker="true", airbyte=r"printf 'w-default\tDefault Workspace\n'")
    assert done.returncode == 0, done.stderr
    assert [line.split(":")[0] for line in done.stdout.splitlines()] == ["containers", "guards", "folders", "source_logins", "workspaces"]
    assert all(not line.split(":", 1)[1].strip() for line in done.stdout.splitlines() if not line.startswith("guards"))


@pytest.mark.parametrize("docker, airbyte, postgres, mongodb", [
    ("echo 'Cannot connect to the Docker daemon' >&2; exit 1", TWO_WORKSPACES, "true", "true"),
    ("true", "echo 'curl: (7) Failed to connect' >&2; exit 7", "true", "true"),
    ("true", TWO_WORKSPACES, "echo 'No such container: elt-postgres' >&2; exit 1", "true"),
    ("true", TWO_WORKSPACES, "true", "echo 'No such container: elt-mongodb' >&2; exit 1")],
    ids=["Docker does not answer", "Airbyte does not answer", "Postgres does not answer", "MongoDB does not answer"])
def test_the_listing_fails_instead_of_printing_an_empty_line_for_what_it_could_not_ask(tmp_path, docker, airbyte, postgres, mongodb):
    """An empty line means "none". Before this was fixed, an Airbyte that did not answer was listed as no workspaces."""
    done = run_listing(tmp_path, docker=docker, airbyte=airbyte, postgres=postgres, mongodb=mongodb)
    assert done.returncode != 0 and "workspaces:" not in done.stdout
