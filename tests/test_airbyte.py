"""Turning Airbyte's records into the sync records the reward reads.

The first group of tests uses a made-up answer in the shape Airbyte really
returns. The second group replays answers saved from the real Airbyte on the
VM; those files are kept out of git, so on a fresh clone that group is skipped.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from elt_env import official
from elt_env.airbyte import declared_sources, sync_seconds, syncs_from_evidence, without_secrets
from elt_env.reward import AirbyteSync

REPO_ROOT = Path(__file__).resolve().parents[1]
DATABASE = "ELT_ROLLOUT_1234ABCD"


@pytest.fixture(scope="module")
def declared() -> dict[str, tuple[str, ...]]:
    """What the human_resources task declares, read from the ELT-Bench checkout."""
    return declared_sources(official.task_config("human_resources", "snowflake"))

# Airbyte's ids for its Postgres, S3 and file connectors, as the task's config.yaml lists them.
POSTGRES_CONNECTOR = "decd338e-5647-4c0b-adf4-da0e75f5a750"
S3_CONNECTOR = "69589781-7828-43c5-9f63-8925b1c1ccc2"
FILE_CONNECTOR = "778daa7c-feaf-4db6-96f3-70fd645acc77"
DRIVE_FILE = "https://drive.google.com/uc?export=download&id=17wON2HjWGNaHvh9zw3edOHOAoqgvyq40"

POSTGRES = {"sourceId": "s-postgres", "sourceType": "postgres", "definitionId": POSTGRES_CONNECTOR, "configuration": {
    "host": "elt-postgres", "port": 5432, "database": "human_resources", "username": "postgres", "password": "**********",
    "tunnel_method": {"tunnel_method": "NO_TUNNEL"}}}
S3 = {"sourceId": "s-s3", "sourceType": "s3", "definitionId": S3_CONNECTOR, "configuration": {
    "bucket": "human-resources-bucket", "endpoint": "http://elt-localstack:4566", "aws_secret_access_key": "**********"}}
FILE = {"sourceId": "s-file", "sourceType": "file", "definitionId": FILE_CONNECTOR, "configuration": {
    "url": DRIVE_FILE, "format": "csv", "provider": {"storage": "HTTPS", "user_agent": False}, "dataset_name": "location"}}
SNOWFLAKE = {"destinationId": "d-snowflake", "destinationType": "snowflake", "configuration": {
    "host": "account.snowflakecomputing.com", "database": DATABASE, "schema": "human_resources",
    "credentials": {"password": "**********"}}}


def job(number: int, connection: str, status: str, table: str | None, rows: int = 0) -> dict:
    stats = [{"streamName": table, "stats": {"recordsCommitted": rows}}] if table else None
    return {"job": {"id": number, "configType": "sync", "configId": connection, "status": status},
            "attempts": [{"attempt": {"id": 0, "status": status, "streamStats": stats}}]}


def evidence() -> dict:
    """One good sync for each of the task's three tables."""
    return {
        "connections": [
            {"connectionId": "c-employee", "sourceId": "s-postgres", "destinationId": "d-snowflake", "status": "active"},
            {"connectionId": "c-position", "sourceId": "s-s3", "destinationId": "d-snowflake", "status": "active"},
            {"connectionId": "c-location", "sourceId": "s-file", "destinationId": "d-snowflake", "status": "active"},
        ],
        "sources": [copy.deepcopy(POSTGRES), copy.deepcopy(S3), copy.deepcopy(FILE)],
        "destinations": [copy.deepcopy(SNOWFLAKE)],
        "jobs": [],
        "job_details": [job(1, "c-employee", "succeeded", "employee", 25),
                        job(2, "c-position", "succeeded", "position", 4),
                        job(3, "c-location", "succeeded", "location", 8)],
    }


def into(database: str):
    """The warehouse's answer to "does this Airbyte destination write into that database?" (as Snowflake's does)."""
    return lambda settings: str((settings or {}).get("database", "")).upper() == database.upper()


def by_table(syncs: list[AirbyteSync]) -> dict[str, AirbyteSync]:
    return {sync.table: sync for sync in syncs}


# ---------------------------------------------------------------------------
# What a task declares
# ---------------------------------------------------------------------------

def test_each_table_is_tied_to_the_source_the_task_lists_it_under(declared):
    assert declared == {
        "employee": {"kind": "postgres", "connector": POSTGRES_CONNECTOR,
                     "settings": {"host": "elt-postgres", "port": "5432", "database": "human_resources"},
                     "if_set": {"tunnel_method.tunnel_method": "NO_TUNNEL"}},
        "position": {"kind": "s3", "connector": S3_CONNECTOR,
                     "settings": {"bucket": "human-resources-bucket", "endpoint": "http://elt-localstack:4566"}},
        "location": {"kind": "file", "connector": FILE_CONNECTOR,
                     "settings": {"url": DRIVE_FILE, "provider.storage": "HTTPS"}},
    }


# ---------------------------------------------------------------------------
# Reading Airbyte's answer (made-up, in the real shape)
# ---------------------------------------------------------------------------

def test_a_good_load_gives_one_valid_record_per_table(declared):
    syncs = by_table(syncs_from_evidence(evidence(), into(DATABASE), declared))
    assert syncs == {
        "employee": AirbyteSync("employee", True, 25, True, True),
        "position": AirbyteSync("position", True, 4, True, True),
        "location": AirbyteSync("location", True, 8, True, True),
    }


def test_a_job_that_never_ran_leaves_no_record(declared):
    answer = evidence()
    answer["job_details"][0] = job(1, "c-employee", "cancelled", None)
    assert "employee" not in by_table(syncs_from_evidence(answer, into(DATABASE), declared))


def test_a_failed_job_is_recorded_as_failed(declared):
    answer = evidence()
    answer["job_details"][0] = job(1, "c-employee", "failed", "employee", 10)
    assert by_table(syncs_from_evidence(answer, into(DATABASE), declared))["employee"] == AirbyteSync(
        "employee", False, 10, True, True)


def test_writing_into_another_database_is_noticed(declared):
    answer = evidence()
    answer["destinations"][0]["configuration"]["database"] = "ELT_ROLLOUT_SOMEONE_ELSE"
    assert not any(sync.into_rollout_space for sync in syncs_from_evidence(answer, into(DATABASE), declared))


@pytest.mark.parametrize("change", [
    lambda source: source["configuration"].update(host="some-other-host"),
    lambda source: source["configuration"].update(database="another_database"),
    lambda source: source["configuration"].update(port=5433),
    lambda source: source["configuration"].update(tunnel_method={"tunnel_method": "SSH_KEY_AUTH", "tunnel_host": "203.0.113.7"}),
    lambda source: source.update(definitionId=FILE_CONNECTOR),
    lambda source: source.update(configuration=None),
], ids=["another host", "another database", "another port", "through an SSH tunnel", "another connector",
        "the source was deleted"])
def test_reading_from_anywhere_but_the_declared_source_is_noticed(change, declared):
    answer = evidence()
    change(answer["sources"][0])
    syncs = by_table(syncs_from_evidence(answer, into(DATABASE), declared))
    assert not syncs["employee"].from_declared_source
    assert syncs["position"].from_declared_source and syncs["location"].from_declared_source


def test_a_table_fetched_from_an_outside_address_is_noticed(declared):
    """The file source can read any web address, so the address must be the declared one."""
    answer = evidence()
    answer["sources"][2]["configuration"]["url"] = "https://example.com/answers/location.csv"
    location = by_table(syncs_from_evidence(answer, into(DATABASE), declared))["location"]
    assert not location.from_declared_source and location.from_outside_the_task


@pytest.mark.parametrize("settings", [
    {"url": "http://203.0.113.7/answers/location.csv"},
    {"url": "http://203.0.113.7/answers/location.csv?x=" + DRIVE_FILE},
    {"url": "http://203.0.113.7/answers/location.csv", "dataset_name": DRIVE_FILE},
    {"provider": {"storage": "SSH", "host": "203.0.113.7"}},
], ids=["a numeric address", "the declared address inside a longer one", "the declared address in another field",
        "the declared address over another kind of storage"])
def test_the_declared_address_has_to_be_the_address_itself(settings, declared):
    """Fields are compared one by one. It is not enough for the declared address to appear somewhere."""
    answer = evidence()
    answer["sources"][2]["configuration"].update(settings)
    location = by_table(syncs_from_evidence(answer, into(DATABASE), declared))["location"]
    assert not location.from_declared_source and location.from_outside_the_task


def test_a_postgres_source_without_a_tunnel_setting_is_still_the_declared_one(declared):
    """Seen in real records: Airbyte returns no tunnel setting at all when none was given."""
    answer = evidence()
    answer["sources"][0]["configuration"]["tunnel_method"] = None
    assert by_table(syncs_from_evidence(answer, into(DATABASE), declared))["employee"].from_declared_source


def test_a_table_the_task_does_not_ask_for_never_counts_as_declared(declared):
    answer = evidence()
    answer["job_details"].append(job(4, "c-location", "succeeded", "positions", 4))
    assert not by_table(syncs_from_evidence(answer, into(DATABASE), declared))["positions"].from_declared_source


def test_an_extra_table_from_a_declared_source_is_not_from_outside_the_task(declared):
    """A connection that syncs more of the task's own Postgres database than was asked for."""
    answer = evidence()
    answer["job_details"].append(job(4, "c-employee", "succeeded", "some_other_table", 9))
    syncs = by_table(syncs_from_evidence(answer, into(DATABASE), declared))
    assert not syncs["some_other_table"].from_declared_source      # it is not a table the task asks for ...
    assert not syncs["some_other_table"].from_outside_the_task     # ... but it came from the task's own source
    assert not any(sync.from_outside_the_task for sync in syncs.values())


def test_a_deleted_source_is_neither_confirmed_nor_called_outside(declared):
    """Airbyte stops returning a deleted source's settings, so nothing can be said about where it read from."""
    answer = evidence()
    answer["sources"][0]["configuration"] = None
    employee = by_table(syncs_from_evidence(answer, into(DATABASE), declared))["employee"]
    assert not employee.from_declared_source and not employee.from_outside_the_task


def test_a_connection_prefix_is_part_of_the_table_name(declared):
    answer = evidence()
    answer["connections"][0]["prefix"] = "raw_"
    assert "raw_employee" in by_table(syncs_from_evidence(answer, into(DATABASE), declared))


def test_sync_durations_are_read_from_airbytes_job_list():
    jobs = [{"jobType": "sync", "status": "succeeded", "duration": "PT2M41S"},
            {"jobType": "sync", "status": "succeeded", "duration": "PT34S"},
            {"jobType": "sync", "status": "running", "duration": "PT0S"},
            {"jobType": "reset", "status": "succeeded", "duration": "PT5S"},
            {"jobType": "sync", "status": "cancelled"}]
    assert sync_seconds({"jobs": jobs}) == [161.0, 34.0, 0.0]


def test_secrets_are_blanked_before_anything_is_saved():
    saved = without_secrets({"sources": [{"configuration": {
        "host": "elt-postgres", "password": "hunter2", "credentials": {"private_key": "abc", "user": "u"}}}]})
    assert saved == {"sources": [{"configuration": {
        "host": "elt-postgres", "password": "<removed>", "credentials": {"private_key": "<removed>", "user": "u"}}}]}


# ---------------------------------------------------------------------------
# Real answers saved from the VM
# ---------------------------------------------------------------------------

AFTER_DESTROY = REPO_ROOT / "runs" / "dry_run_human_resources" / "vm_records" / "airbyte_records" / "evidence_after_destroy.json"
LIVE = REPO_ROOT / "runs" / "scripted_rollouts" / "solution_evidence.json"


@pytest.mark.skipif(not AFTER_DESTROY.is_file(), reason="saved Airbyte records are not in git")
def test_real_records_survive_deleting_the_pipeline_but_lose_where_and_from(declared):
    """The dry run ended with `terraform destroy`. Read a day later, Airbyte
    still listed every job with its row counts, but returned no settings for
    the deleted sources and destination."""
    answer = json.loads(AFTER_DESTROY.read_text())
    assert [c["status"] for c in answer["connections"]] == ["deprecated"] * 3
    syncs = syncs_from_evidence(answer, into("ELT_DRYRUN"), declared)
    assert sorted((s.table, s.succeeded, s.rows_committed) for s in syncs) == [
        ("employee", True, 25), ("employee", True, 25), ("location", True, 8), ("position", True, 4)]
    assert not any(s.into_rollout_space or s.from_declared_source for s in syncs)


@pytest.mark.skipif(not LIVE.is_file(), reason="saved Airbyte records are not in git")
def test_real_records_of_a_live_pipeline_satisfy_every_requirement(declared):
    """Saved while a scripted rollout's pipeline still existed, with its database name alongside."""
    saved = json.loads(LIVE.read_text())
    syncs = by_table(syncs_from_evidence(saved["evidence"], into(saved["database"]), declared))
    assert syncs == {
        "employee": AirbyteSync("employee", True, 25, True, True),
        "position": AirbyteSync("position", True, 4, True, True),
        "location": AirbyteSync("location", True, 8, True, True),
    }


# ---------------------------------------------------------------------------
# Tasks with a kind of source the Airbyte check does not know are refused, not trained on
# ---------------------------------------------------------------------------

def test_every_benchmark_task_uses_only_verified_kinds_of_source():
    from elt_env.dataset import check_tasks_are_supported
    tasks = sorted(p.name for p in (official.benchmark_dir() / "elt-bench" / "snowflake").iterdir() if p.is_dir())
    assert len(tasks) == 100
    check_tasks_are_supported(tasks, "snowflake")


def test_every_graded_table_of_every_task_has_a_source_it_must_come_from():
    """The gateway keeps only sources that satisfy these rules, and the reward asks for them.
    A table without a rule, or a rule without a connector, could never earn its credit."""
    tasks = sorted(p.name for p in (official.benchmark_dir() / "elt-bench" / "snowflake").iterdir() if p.is_dir())
    for task in tasks:
        rules = declared_sources(official.task_config(task, "snowflake"), api_connector="connector-of-the-rollout")
        graded = {table.lower() for table in official.source_table_rows(task)}
        assert graded == {table.lower() for table in rules}, task
        assert all(rule["connector"] for rule in rules.values()), task


def test_a_table_spelled_with_other_capitals_is_still_the_declared_one(declared):
    answer = evidence()
    answer["job_details"][0] = job(1, "c-employee", "succeeded", "Employee", 25)
    assert by_table(syncs_from_evidence(answer, into(DATABASE), declared))["Employee"].from_declared_source


def test_a_task_with_an_unknown_kind_of_source_is_named():
    from elt_env.airbyte import unverified_source_kinds
    config = {"Airbyte": {}, "snowflake": {}, "postgres": {}, "kafka": {"config": {"tables": ["events"]}}}
    assert unverified_source_kinds(config) == ["kafka"]


def test_tables_behind_the_api_must_come_from_the_rollouts_own_api_connector():
    config = official.task_config("address", "snowflake")
    declared_for_address = declared_sources(config, api_connector="connector-of-this-rollout")
    assert declared_for_address["alias"] == {"kind": "custom_api", "connector": "connector-of-this-rollout", "settings": {}}
    assert declared_for_address["congress"] == {
        "kind": "mongodb", "connector": "b2e713cd-cc36-4c0a-b5bd-b47cb8a0561e",
        "settings": {"database_config.connection_string": "mongodb://elt-mongodb:27017/?directConnection=true",
                     "database_config.database": "address"}}
    assert "alias" not in declared_sources(config)        # without a connector id nothing can match


ADDRESS = REPO_ROOT / "runs" / "scripted_rollouts" / "address_evidence.json"


@pytest.mark.skipif(not ADDRESS.is_file(), reason="saved Airbyte records are not in git")
def test_real_records_of_a_task_with_mongodb_and_api_sources_satisfy_every_requirement():
    """Saved from a model's rollout of the task `address`: nine tables from five kinds of source."""
    saved = json.loads(ADDRESS.read_text())
    declared_for_address = declared_sources(official.task_config("address", "snowflake"), saved["api_connector"])
    syncs = by_table(syncs_from_evidence(saved["evidence"], into(saved["database"]), declared_for_address))
    assert set(syncs) == set(official.source_table_rows("address"))
    assert all(s.succeeded and s.into_rollout_space and s.from_declared_source for s in syncs.values())
    assert {name: s.rows_committed for name, s in syncs.items()} == official.source_table_rows("address")

    # The API connector offers 193 tables and this task asks for two of them. A third one, synced
    # through the same connector by mistake, is not data from outside the task.
    api_job = next(d for d in saved["evidence"]["job_details"]
                   if any(s["streamName"] == "alias" for s in d["attempts"][-1].get("attempt", d["attempts"][-1])["streamStats"]))
    stats = api_job["attempts"][-1].get("attempt", api_job["attempts"][-1])["streamStats"]
    stats.append({"streamName": "a_table_of_another_task", "stats": {"recordsCommitted": 7}})
    again = by_table(syncs_from_evidence(saved["evidence"], into(saved["database"]), declared_for_address))
    assert not again["a_table_of_another_task"].from_declared_source
    assert not any(s.from_outside_the_task for s in again.values())


def test_rows_of_a_load_that_airbyte_finished_in_a_second_attempt_are_added_up(declared):
    """The first attempt wrote 10 rows and broke off; the second went on from there. All 25 are loaded."""
    answer = evidence()
    job = next(d for d in answer["job_details"] if d["attempts"][0]["attempt"]["streamStats"][0]["streamName"] == "employee")
    first = {"attempt": {"id": 0, "status": "failed", "streamStats": [{"streamName": "employee", "stats": {"recordsCommitted": 10}}]}}
    second = {"attempt": {"id": 1, "status": "succeeded", "streamStats": [{"streamName": "employee", "stats": {"recordsCommitted": 15}}]}}
    job["attempts"] = [first, second]
    job["job"]["streamAggregatedStats"] = [{"streamName": "employee", "recordsCommitted": 25, "wasResumed": True}]
    assert by_table(syncs_from_evidence(answer, into(DATABASE), declared))["employee"].rows_committed == 25


def test_a_table_the_last_attempt_did_not_have_to_write_again_is_still_on_record(declared):
    answer = evidence()
    job = next(d for d in answer["job_details"] if d["attempts"][0]["attempt"]["streamStats"][0]["streamName"] == "employee")
    job["attempts"].append({"attempt": {"id": 1, "status": "succeeded", "streamStats": []}})
    job["job"]["streamAggregatedStats"] = [{"streamName": "employee", "recordsCommitted": 25}]
    assert by_table(syncs_from_evidence(answer, into(DATABASE), declared))["employee"].rows_committed == 25


def test_every_job_is_read_however_many_there_are(tmp_path):
    """The real script against a stand-in for curl that has 230 jobs and gives 100 at a time, oldest first."""
    (tmp_path / "sudo").write_text("#!/bin/sh\nprintf cGFzc3dvcmQ=\n")
    (tmp_path / "curl").write_text(f"""#!{sys.executable}
import json, re, sys
sys.stdin.read()
said = " ".join(sys.argv)
if "/jobs?" in said:
    first = int(re.search(r"offset=(\\d+)", said).group(1))
    print(json.dumps({{"data": [{{"jobId": n}} for n in range(first + 1, min(first + 100, 230) + 1)]}}))
elif "/jobs/" in said:
    number = json.loads(sys.argv[sys.argv.index("-d") + 1])["id"]
    print(json.dumps({{"job": {{"id": number, "configType": "sync"}}, "attempts": []}}))
else:
    print('{{"data": []}}')
""")
    for program in ("sudo", "curl"):
        (tmp_path / program).chmod(0o755)
    result = subprocess.run(["bash", str(REPO_ROOT / "scripts/vm/airbyte_jobs.sh"), "evidence", "a-workspace"],
                            capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120,
                            env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"})
    assert result.returncode == 0, result.stderr
    found = json.loads(result.stdout)
    assert [d["job"]["id"] for d in found["job_details"]] == [j["jobId"] for j in found["jobs"]] == list(range(1, 231))


@pytest.mark.parametrize("broken", ["/connections?", "/sources?", "/destinations?", "/jobs?", "/jobs/get", None])
def test_an_error_from_airbyte_is_not_read_as_nothing_loaded(tmp_path, broken):
    """The real script, with a stand-in for curl that answers one address with an error.
    Read as an answer, the error would say the workspace is empty, and a correct rollout would be paid 0."""
    (tmp_path / "sudo").write_text("#!/bin/sh\nprintf cGFzc3dvcmQ=\n")
    (tmp_path / "curl").write_text(f"""#!/bin/sh
cat > /dev/null
case "$*" in
  *"{broken}"*)     # as curl does it: an HTTP error is an exit code only with --fail
    case "$*" in *--fail*) exit 22 ;; esac
    echo '{{"status": 500, "title": "unexpected-problem"}}' ;;
  *"/jobs/get"*) echo '{{"job": {{"id": 7, "configType": "sync"}}, "attempts": []}}' ;;
  *"/jobs?"*) echo '{{"data": [{{"jobId": 7}}]}}' ;;
  *) echo '{{"data": []}}' ;;
esac
""")
    for program in ("sudo", "curl"):
        (tmp_path / program).chmod(0o755)
    result = subprocess.run(["bash", str(REPO_ROOT / "scripts/vm/airbyte_jobs.sh"), "evidence", "a-workspace"],
                            capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60,
                            env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"})
    if broken:
        assert result.returncode != 0 and not result.stdout.strip()
    else:
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout)["job_details"][0]["job"]["id"] == 7
