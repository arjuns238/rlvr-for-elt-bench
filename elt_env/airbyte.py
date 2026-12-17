"""What Airbyte itself has on record about a rollout's loading.

Two parts:

  `AirbyteOnHost`         asks Airbyte, through a script on the machine that
                          runs it (scripts/vm/airbyte_jobs.sh). Airbyte's admin
                          password is read there and never leaves that machine.
  `syncs_from_evidence`   turns Airbyte's raw answer into the sync records the
                          reward reads. No network; tested on saved answers.

Each rollout gets its own Airbyte workspace, so everything in a workspace
belongs to one rollout and removing the workspace removes all of it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Callable

from elt_env.reward import AirbyteSync
from elt_env.sandbox import DockerHost


class AirbyteError(RuntimeError):
    """Airbyte could not be asked. Says nothing about the rollout."""


@dataclass(frozen=True)
class AirbyteOnHost:
    host: DockerHost
    script: str = "elt-env/scripts/vm/airbyte_jobs.sh"   # relative to the login's home folder on the host

    async def _run(self, *arguments: str, timeout: float = 300) -> str:
        result = await self.host.run(["bash", self.script, *arguments], timeout=timeout)
        if result.exit_code != 0:
            raise AirbyteError(f"airbyte_jobs.sh {arguments[0]} failed: {result.stderr.strip()[-300:]}")
        return result.stdout

    async def create_workspace(self, name: str) -> str:
        """Make an empty workspace and return its id."""
        answer = json.loads(await self._run("create-workspace", name))
        if not answer.get("workspaceId"):
            raise AirbyteError(f"Airbyte did not create workspace {name!r}: {answer}")
        return answer["workspaceId"]

    async def delete_workspace(self, workspace_id: str) -> None:
        await self._run("delete-workspace", workspace_id)

    async def publish_api_connector(self, workspace_id: str, destination: str) -> str:
        """Make the benchmark's REST API connector available in one workspace and return its id there.
        A connector published this way belongs to one workspace, and the benchmark has one version of
        it per warehouse (scripts/vm/publish_api_connector.py). `destination` is the warehouse's name."""
        publisher = str(PurePosixPath(self.script).parent / "publish_api_connector.py")
        result = await self.host.run(["elt-venv/bin/python", publisher, workspace_id, destination], timeout=300)
        lines = result.stdout.strip().splitlines()
        if result.exit_code != 0 or not lines:
            raise AirbyteError(f"could not publish the API connector: {result.stderr.strip()[-300:]}")
        return lines[-1].strip()

    async def evidence(self, workspace_id: str) -> dict:
        """Everything Airbyte has on record for one workspace: its connections,
        sources and destinations, and every job with per-table row counts."""
        return json.loads(await self._run("evidence", workspace_id))


# ---------------------------------------------------------------------------
# Reading the evidence
# ---------------------------------------------------------------------------

# The kinds of source a task can declare (the top-level sections of its config.yaml) for
# which the Airbyte check has been run against real Airbyte records: the first three on the
# task human_resources, all five on the task address. These are all the kinds ELT-Bench uses.
VERIFIED_SOURCE_KINDS = ("postgres", "aws_s3", "flat_files", "mongodb", "custom_api")
# Sections of a task's config.yaml that are not sources.
NOT_SOURCES = ("Airbyte", "snowflake", "databricks", "redshift")


def unverified_source_kinds(task_config: dict) -> list[str]:
    """The kinds of source a task uses for which the Airbyte check is not verified.

    A table from such a source would never be recognised as loaded from its
    declared source, so the task could never earn the loading part of the
    reward. Callers refuse such tasks instead of training on a reward that is
    always zero.
    """
    return [section for section in task_config if section not in VERIFIED_SOURCE_KINDS + NOT_SOURCES]


# Airbyte's own ids for the four connectors ELT-Bench uses besides its API connector. They are
# the same on every Airbyte installation. A task's config.yaml normally lists them, but two of
# the 100 tasks (menu, music_platform_2) have S3 tables and no s3_definition_id; these fill in.
AIRBYTE_CONNECTORS = {
    "postgres_definition_id": "decd338e-5647-4c0b-adf4-da0e75f5a750",
    "mongodb_definition_id": "b2e713cd-cc36-4c0a-b5bd-b47cb8a0561e",
    "s3_definition_id": "69589781-7828-43c5-9f63-8925b1c1ccc2",
    "files_definition_id": "778daa7c-feaf-4db6-96f3-70fd645acc77",
}


def declared_sources(task_config: dict, api_connector: str = "") -> dict[str, dict]:
    """For each table a task asks for, the Airbyte source it has to be read through.

    A rule names the connector, by Airbyte's id for it, and the settings that
    decide where that connector reads from. Both come from the task's
    config.yaml, which lists every table under the source it lives in and the
    connector ids under `Airbyte`. For human_resources:

        employee  ->  {"kind": "postgres", "connector": "decd338e-...",
                       "settings": {"host": "elt-postgres", "port": "5432", "database": "human_resources"},
                       "if_set": {"tunnel_method.tunnel_method": "NO_TUNNEL"}}
        position  ->  {"kind": "s3", "connector": "69589781-...",
                       "settings": {"bucket": "human-resources-bucket", "endpoint": "http://elt-localstack:4566"}}
        location  ->  {"kind": "file", "connector": "778daa7c-...",
                       "settings": {"url": "https://drive.google.com/uc?export=download&id=...",
                                    "provider.storage": "HTTPS"}}

    Every setting must be exactly that value. A setting under "if_set" may be
    missing, but if it is there it must be that value (a Postgres source must
    not go through an SSH tunnel to some other machine).

    `api_connector` is the definition id of the benchmark's API connector in
    the rollout's own Airbyte workspace; tables behind the API must come from a
    source that uses that connector. It has no settings: where it reads from is
    part of the connector.

    The same rules are given to the rollout's Airbyte gateway
    (scripts/vm/airbyte_gateway.py), which refuses to keep any other source.
    """
    connectors = {**AIRBYTE_CONNECTORS, **task_config.get("Airbyte", {}).get("config", {})}
    declared: dict[str, dict] = {}
    postgres = task_config.get("postgres", {}).get("config")
    if postgres:
        rule = {"kind": "postgres", "connector": connectors.get("postgres_definition_id", ""),
                "settings": {"host": str(postgres["host"]), "port": str(postgres["port"]),
                             "database": str(postgres["database"])},
                "if_set": {"tunnel_method.tunnel_method": "NO_TUNNEL"}}
        declared.update({table: rule for table in postgres["tables"]})
    mongodb = task_config.get("mongodb", {}).get("config")
    if mongodb:
        rule = {"kind": "mongodb", "connector": connectors.get("mongodb_definition_id", ""),
                "settings": {"database_config.connection_string": str(mongodb["connection_string"]),
                             "database_config.database": str(mongodb["database"])}}
        declared.update({table: rule for table in mongodb["tables"]})
    s3 = task_config.get("aws_s3")
    if s3:
        for item in s3["data"]:
            bucket = item["path"].removeprefix("s3://").split("/")[0]
            declared[item["table"]] = {"kind": "s3", "connector": connectors.get("s3_definition_id", ""),
                                       "settings": {"bucket": bucket, "endpoint": str(s3["AWS_ENDPOINT_URL"])}}
    for item in task_config.get("flat_files", []):
        declared[item["table"]] = {"kind": "file", "connector": connectors.get("files_definition_id", ""),
                                   "settings": {"url": str(item["path"]), "provider.storage": "HTTPS"}}
    custom_api = task_config.get("custom_api", {}).get("config")
    if custom_api and api_connector:
        rule = {"kind": "custom_api", "connector": api_connector, "settings": {}}
        declared.update({table: rule for table in custom_api["tables"]})
    return declared


def allowed_sources(declared: dict[str, dict]) -> list[dict]:
    """The sources a rollout of the task may have in Airbyte: each rule of `declared_sources` once."""
    unique = {json.dumps(rule, sort_keys=True): rule for rule in declared.values()}
    return list(unique.values())


def _setting(configuration: Any, path: str) -> Any:
    """The value at a dotted path inside a source's configuration, or None."""
    value = configuration
    for part in path.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return value


def _without_login(value: Any) -> str:
    """A setting as text, without the rollout's login in front of a MongoDB address: which login is used
    does not change where the connector reads from. The gateway does the same (`without_login`)."""
    return re.sub(r"^mongodb://[A-Za-z0-9_]+:[A-Za-z0-9_]+@", "mongodb://", str(value))


def source_matches(source: dict | None, rule: dict | None) -> bool:
    """Is an Airbyte source, as Airbyte describes it, the one a rule asks for.

    The connector must be the rule's, and each setting that decides where it
    reads from must be exactly the rule's value. Values are compared field by
    field: a declared address that merely appears somewhere in the source's
    settings (inside a longer address, or in a free-text field) does not count.
    A deleted source has no settings on record and matches nothing.
    """
    if not source or not rule or not rule["connector"] or not isinstance(source.get("configuration"), dict):
        return False
    configuration = source["configuration"]
    return (source.get("definitionId") == rule["connector"]
            and all(_without_login(_setting(configuration, path)) == wanted for path, wanted in rule["settings"].items())
            and all(_setting(configuration, path) in (None, wanted) for path, wanted in rule.get("if_set", {}).items()))


def syncs_from_evidence(evidence: dict, wrote_into_rollout: Callable[[dict | None], bool],
                        declared: dict[str, dict]) -> list[AirbyteSync]:
    """One record per table per sync job, in the form the reward reads.

    `evidence` is what `AirbyteOnHost.evidence` returns. `wrote_into_rollout`
    says whether an Airbyte destination with given settings writes into this
    rollout's own space; the warehouse answers that (`Destination.wrote_into`),
    because the settings differ from warehouse to warehouse. `declared` comes
    from `declared_sources`.

    Airbyte keeps a job and its row counts after the connection is deleted,
    but it stops returning the settings of a deleted source or destination.
    For such a job neither "wrote into this rollout's database" nor "read from
    a declared source" can be confirmed, so both are reported as false. A
    rollout that deletes its own pipeline before it ends therefore loses the
    credit for loading. "Read from outside the task" is also false for it:
    that is said only of a source whose settings are on record.
    """
    task_sources = allowed_sources(declared)
    # A task's config.yaml and Airbyte do not always spell a table with the same capitals
    # (ice_hockey_draft: seasonstatus / SeasonStatus), and the warehouse does not care.
    declared_for = {table.lower(): rule for table, rule in declared.items()}
    connections = {c["connectionId"]: c for c in evidence.get("connections", [])}
    sources = {s["sourceId"]: s for s in evidence.get("sources", [])}
    destinations = {d["destinationId"]: d for d in evidence.get("destinations", [])}

    syncs = []
    for detail in evidence.get("job_details", []):
        job = detail["job"]
        if job.get("configType") != "sync":
            continue
        connection = connections.get(job.get("configId"), {})
        source = sources.get(connection.get("sourceId"))
        destination = destinations.get(connection.get("destinationId"), {})
        into_rollout_space = bool(wrote_into_rollout(destination.get("configuration")))
        source_on_record = bool(source) and source.get("configuration") is not None
        from_outside_the_task = source_on_record and not any(source_matches(source, rule) for rule in task_sources)
        for stream, rows in _rows_committed(detail).items():
            # Airbyte names the table after the stream, behind the connection's prefix if it has one.
            table = (connection.get("prefix") or "") + stream
            syncs.append(AirbyteSync(
                table=table,
                succeeded=job.get("status") == "succeeded",
                rows_committed=rows,
                into_rollout_space=into_rollout_space,
                from_declared_source=source_matches(source, declared_for.get(stream.lower())),
                from_outside_the_task=from_outside_the_task))
    return syncs


def _rows_committed(detail: dict) -> dict[str, int]:
    """How many rows of each table one job wrote, over all its attempts.

    When an attempt fails, Airbyte starts another, which may go on where the first one stopped: the first
    wrote 10 rows of 25, the second the other 15. Airbyte knows which did and adds them up itself
    (`streamAggregatedStats`). Records saved before that was read have only the attempts; for a job with
    one attempt, as nearly all are, the last one says the same.
    """
    totals = detail["job"].get("streamAggregatedStats")
    if totals:
        return {total["streamName"]: int(total.get("recordsCommitted") or 0) for total in totals}
    attempts = [a.get("attempt", a) for a in detail.get("attempts", [])]
    return {stream["streamName"]: int(stream.get("stats", {}).get("recordsCommitted") or 0)
            for stream in ((attempts[-1].get("streamStats") or []) if attempts else [])}


def sync_seconds(evidence: dict) -> list[float]:
    """How long each finished sync job took, in seconds, as Airbyte reports it.

    Logged next to the reward, not used in it. A correct pipeline that scores
    badly together with unusually long syncs points at an overloaded machine,
    not at the rollout.
    """
    durations = []
    for job in evidence.get("jobs", []):
        match = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?", job.get("duration") or "")
        if job.get("jobType") == "sync" and match and any(match.groups()):
            hours, minutes, seconds = (float(part or 0) for part in match.groups())
            durations.append(hours * 3600 + minutes * 60 + seconds)
    return durations


SECRET_WORDS = ("password", "secret", "token", "credential", "private", "access_key")


def without_secrets(value: Any) -> Any:
    """A copy safe to save: values under secret-looking names are blanked.

    Airbyte masks secrets in its answers already; this is a second guard
    before anything is written to disk.
    """
    if isinstance(value, dict):
        return {key: "<removed>" if any(word in key.lower() for word in SECRET_WORDS) and not isinstance(item, (dict, list))
                else without_secrets(item) for key, item in value.items()}
    if isinstance(value, list):
        return [without_secrets(item) for item in value]
    return value
