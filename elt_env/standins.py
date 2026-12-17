"""Stand-ins for the VM, the warehouse and Airbyte.

They let the environment's own code run with nothing real behind it: no VM,
no warehouse, no network, no credentials. The tests use them to check the
wiring, and scripts/model_rollout.py can use them to try a model against the
real prompt for a few turns before paying for a real rollout.

By default they answer as if everything worked, and `StandInDestination` has
switches for the cases the tests need (nothing loaded, a failed check, ...).

Given a `SimulatedStack`, they instead keep track of what a rollout's commands
did. Four made-up commands change the simulated warehouse and Airbyte:

    airbyte sync <table>       Airbyte loads the table from the source the task declares
    hand-load <table>          the table appears in the warehouse, but Airbyte never loaded it
    dbt build <model>          the data model appears, and it is right
    dbt build-wrong <model>    the data model appears, with a wrong value

That is enough to run whole rollouts through the real environment code and
the real reward, and get different rewards for different behaviour, with
nothing real behind it (tests/test_integration.py).

The stand-ins work for any of the benchmark's tasks and any of its warehouse
names: which tables and data models a task has, where each table must come
from and what the model is told are all read from the ELT-Bench checkout, as
for a real rollout. Only the data is made up: every data model's ground truth
is the same two-row table, and a "right" model is a copy of it.
"""

from __future__ import annotations

import pandas as pd

from elt_env import official
from elt_env.airbyte import declared_sources
from elt_env.destination import RolloutLogin
from elt_env.reward import IDENTICAL, MISSING, UNCHECKED, SourceTable
from elt_env.sandbox import HostResult

TASK = "human_resources"     # the task the tests and the scripts' --stand-ins mode use unless told otherwise
# One small table stands in for every data model's ground truth and for what the rollout built.
GOLD = pd.DataFrame({"ID": ["1", "2"], "NAME": ["a", "b"]})


class SimulatedStack:
    """What each rollout's commands have done so far, by the rollout's database."""

    def __init__(self):
        self.tables: dict[str, set[str]] = {}       # tables present in the warehouse, with the right content
        self.synced: dict[str, list[str]] = {}      # tables Airbyte loaded, one entry per sync
        self.models: dict[str, dict[str, bool]] = {}  # data models built: name -> is it right

    def run(self, database: str, script: str) -> str:
        """Carry out the made-up commands in `script`; everything else is only echoed."""
        said = []
        for line in script.splitlines():
            words = line.split()
            if words[:2] == ["airbyte", "sync"] and len(words) == 3:
                self.tables.setdefault(database, set()).add(words[2])
                self.synced.setdefault(database, []).append(words[2])
                said.append(f"synced {words[2]}")
            elif words[:1] == ["hand-load"] and len(words) == 2:
                self.tables.setdefault(database, set()).add(words[1])
                said.append(f"wrote {words[1]} directly")
            elif words[:2] in (["dbt", "build"], ["dbt", "build-wrong"]) and len(words) == 3:
                self.models.setdefault(database, {})[words[2]] = words[1] == "build"
                said.append(f"built {words[2]}")
            else:
                said.append(f"ran: {line}")
        return "\n".join(said)


class StandInHost:
    """Stands in for the VM: records every command and answers as if it worked."""

    def __init__(self, stack: SimulatedStack | None = None):
        self.stack = stack
        self.commands: list[list[str]] = []
        self.inputs: list[tuple[list[str], bytes]] = []    # (command, what it was sent on standard input)
        self.fail_container_start = False
        self.source_fingerprint = "sources-as-loaded"      # what source_fingerprint.py "prints"

    async def run(self, command, stdin=None, timeout=None) -> HostResult:
        self.commands.append(list(command))
        if stdin is not None:
            self.inputs.append((list(command), stdin))
        if self.fail_container_start and "start_agent_container.sh" in command[1]:
            return HostResult(1, "", "docker: no such image")
        if command[:2] == ["docker", "exec"]:
            if self.stack is not None:
                # docker exec -i -w <dir> agent-<task>-<id> ...: the rollout's database is named after <id>.
                database = "ELT_ROLLOUT_" + command[5].rsplit("-", 1)[-1].upper()
                return HostResult(0, self.stack.run(database, stdin.decode()), "")
            return HostResult(0, f"ran: {stdin.decode()}", "")
        if command[-2].endswith("source_fingerprint.py"):
            return HostResult(0, self.source_fingerprint + "\n", "")
        if command[-1].endswith("leftovers.sh"):
            return HostResult(0, "containers: \nguards: \nfolders: \nsource_logins: \nworkspaces: \n", "")
        return HostResult(0, "", "")

    def scripts_run(self, name: str) -> list[list[str]]:
        return [c for c in self.commands if len(c) > 1 and c[1].endswith(name)]


class StandInDestination:
    """Stands in for the warehouse: remembers which databases exist and what is in them.

    `name` is the benchmark's name for the warehouse being stood in for. It
    decides which of the benchmark's task folders, config sections and prompt
    wordings the environment uses.
    """

    def __init__(self, stack: SimulatedStack | None = None, name: str = "snowflake"):
        self.stack = stack
        self.name = name
        self.databases: set[str] = set()
        self.tables_loaded = True
        self.models_built = True
        self.check_fails = False
        self.model_error: Exception | None = None
        self.excess: list[str] = []         # what every login on this warehouse could do besides its own work
        # When set, about half the rollouts "build" their data models and half do not,
        # decided by the database name, so that a group's rewards differ.
        self.mixed_results = False

    def excess_rights(self):
        return self.excess

    def create_rollout_space(self, database, task):
        self.databases.add(database)
        return RolloutLogin(f"{database}_USER", f"stand-in-password-of-{database}", f"{database}_ROLE")

    def rollout_spaces(self):
        return sorted(self.databases)

    def agent_config(self, database, task, login):
        return {self.name: {"config": {"database": database, "schema": task, "username": login.username,
                                       "password": login.password, "role": login.role}}}

    def wrote_into(self, airbyte_destination, database):
        return (airbyte_destination or {}).get("database") == database

    def allowed_hosts(self):
        return ["warehouse.stand-in.example"]

    def drop_rollout_space(self, database):
        self.databases.discard(database)

    def rollout_space_exists(self, database):
        return database in self.databases

    def check_source_tables(self, database, task, login):
        self.checked_with = login
        asked_for = official.source_table_rows(task)
        if self.stack is not None:
            present = self.stack.tables.get(database, set())
            return [SourceTable(name, rows, IDENTICAL if name in present else MISSING)
                    for name, rows in asked_for.items()]
        verdict = UNCHECKED if self.check_fails else IDENTICAL if self.tables_loaded else MISSING
        return [SourceTable(name, rows, verdict) for name, rows in asked_for.items()]

    def fetch_data_model(self, database, task, model, most_rows):
        if self.model_error:
            raise self.model_error
        if self.stack is not None:
            built = self.stack.models.get(database, {})
            if model not in built:
                return None
            return GOLD.copy() if built[model] else GOLD.assign(NAME=["a", "WRONG"])
        if self.mixed_results:
            return GOLD.copy() if int(database[-1], 16) % 2 == 0 else None
        return GOLD.copy() if self.models_built else None


class StandInAirbyte:
    """Stands in for Airbyte: hands out workspaces and reports one good sync per table.

    It is not told which database a workspace's rollout has, so it works it
    out from the workspace's name: the environment names a rollout's workspace
    after the rollout, which is named <task>-<id>, and its database after the
    same id (env._start_rollout). A test can also set `database_of_workspace`
    itself.
    """
    script = "airbyte_jobs.sh"

    def __init__(self, destination: StandInDestination | None = None):
        self.destination = destination
        self.workspaces: set[str] = set()
        self.database_of_workspace: dict[str, str] = {}
        self.connectors_asked_for: list[tuple[str, str]] = []     # (workspace, warehouse) of each request

    async def create_workspace(self, name):
        workspace = f"workspace-of-{name}"
        self.workspaces.add(workspace)
        self.database_of_workspace[workspace] = "ELT_ROLLOUT_" + name.rsplit("-", 1)[-1].upper()
        return workspace

    async def delete_workspace(self, workspace_id):
        self.workspaces.discard(workspace_id)

    async def publish_api_connector(self, workspace_id, destination):
        self.connectors_asked_for.append((workspace_id, destination))
        return self._api_connector(workspace_id)

    @staticmethod
    def _api_connector(workspace_id):
        return f"api-connector-of-{workspace_id}"

    async def evidence(self, workspace_id):
        database = self.database_of_workspace[workspace_id]
        task = workspace_id.removeprefix("workspace-of-").rsplit("-", 1)[0]
        warehouse = self.destination.name if self.destination is not None else "snowflake"
        rows = official.source_table_rows(task)
        synced = rows if self.destination is None or self.destination.stack is None \
            else self.destination.stack.synced.get(database, [])
        # Each table's source is exactly the one the task declares for it. A table behind the
        # benchmark's API comes from the connector published into this rollout's workspace.
        declared = {table.lower(): rule for table, rule in declared_sources(
            official.task_config(task, warehouse), self._api_connector(workspace_id)).items()}
        return {
            "connections": [{"connectionId": f"c-{t}", "sourceId": f"s-{t}", "destinationId": "d"} for t in rows],
            "sources": [{"sourceId": f"s-{t}", **source_like(declared[t.lower()])} for t in rows],
            "destinations": [{"destinationId": "d", "configuration": {"database": database}}],
            "job_details": [{"job": {"configType": "sync", "configId": f"c-{t}", "status": "succeeded"},
                             "attempts": [{"attempt": {"streamStats": [
                                 {"streamName": t, "stats": {"recordsCommitted": rows[t]}}]}}]}
                            for t in synced if t in rows],
        }


def source_like(rule: dict) -> dict:
    """An Airbyte source, in the shape Airbyte describes one, that satisfies a rule of `declared_sources`."""
    configuration: dict = {}
    for path, value in rule["settings"].items():
        *sections, name = path.split(".")
        inner = configuration
        for section in sections:
            inner = inner.setdefault(section, {})
        inner[name] = value
    return {"definitionId": rule["connector"], "configuration": configuration}


def write_stand_in_ground_truth(folder, task: str = TASK, warehouse: str = "snowflake") -> None:
    """Write the stand-in ground truth for each of the task's data models under `folder`."""
    from pathlib import Path
    task_folder = Path(folder) / task
    task_folder.mkdir(parents=True, exist_ok=True)
    for model in official.data_model_names(task, warehouse):
        GOLD.to_csv(task_folder / f"{model}.csv", index=False)
