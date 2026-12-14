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
from typing import Any, Callable, Iterator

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


def declared_sources(task_config: dict, api_connector: str = "") -> dict[str, tuple[str, ...]]:
    """For each table a task asks for, the values that identify where it must come from.

    `api_connector` is the definition id of the benchmark's API connector in
    the rollout's own Airbyte workspace; tables behind the API must come from a
    source that uses that connector.

    Taken from the task's config.yaml, which lists every table under the
    source it lives in. For example, for human_resources:

        employee  ->  ("elt-postgres", "human_resources")                the Postgres host and database
        position  ->  ("human-resources-bucket", "http://elt-localstack:4566")
        location  ->  ("https://drive.google.com/uc?export=download&id=...",)
    """
    declared: dict[str, tuple[str, ...]] = {}
    postgres = task_config.get("postgres", {}).get("config")
    if postgres:
        for table in postgres["tables"]:
            declared[table] = (str(postgres["host"]), str(postgres["database"]))
    mongodb = task_config.get("mongodb", {}).get("config")
    if mongodb:
        host = str(mongodb["connection_string"]).removeprefix("mongodb://").split("/")[0].split("?")[0]
        for table in mongodb["tables"]:
            declared[table] = (host, str(mongodb["database"]))
    s3 = task_config.get("aws_s3")
    if s3:
        for item in s3["data"]:
            bucket = item["path"].removeprefix("s3://").split("/")[0]
            declared[item["table"]] = (bucket, str(s3["AWS_ENDPOINT_URL"]))
    for item in task_config.get("flat_files", []):
        declared[item["table"]] = (str(item["path"]),)
    custom_api = task_config.get("custom_api", {}).get("config")
    if custom_api and api_connector:
        for table in custom_api["tables"]:
            declared[table] = (api_connector,)
    return declared


def _leaf_values(value: Any) -> Iterator[str]:
    """Every plain value inside a nested JSON structure, as text."""
    if isinstance(value, dict):
        for item in value.values():
            yield from _leaf_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from _leaf_values(item)
    elif value is not None:
        yield str(value)


def _source_matches(source: dict | None, identifying_values: tuple[str, ...] | None) -> bool:
    """Does an Airbyte source point at the place the task declares for a table.

    True when every identifying value appears somewhere in the source's
    settings: its configuration, or the id of the connector it uses. Field
    names differ between Airbyte connectors and the task's config.yaml, so
    values are looked for, not field names.
    """
    if not source or not identifying_values:
        return False
    configured = [text.lower() for text in _leaf_values(source.get("configuration"))]
    configured.append(str(source.get("definitionId", "")).lower())
    return all(any(value.lower() in text for text in configured) for value in identifying_values)


def syncs_from_evidence(evidence: dict, wrote_into_rollout: Callable[[dict | None], bool],
                        declared: dict[str, tuple[str, ...]]) -> list[AirbyteSync]:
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
    task_sources = set(declared.values())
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
        from_outside_the_task = source_on_record and not any(_source_matches(source, values) for values in task_sources)
        attempts = [a.get("attempt", a) for a in detail.get("attempts", [])]
        stream_stats = (attempts[-1].get("streamStats") or []) if attempts else []
        for stream in stream_stats:
            # Airbyte names the table after the stream, behind the connection's prefix if it has one.
            table = (connection.get("prefix") or "") + stream["streamName"]
            syncs.append(AirbyteSync(
                table=table,
                succeeded=job.get("status") == "succeeded",
                rows_committed=int(stream.get("stats", {}).get("recordsCommitted") or 0),
                into_rollout_space=into_rollout_space,
                from_declared_source=_source_matches(source, declared.get(stream["streamName"])),
                from_outside_the_task=from_outside_the_task))
    return syncs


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
