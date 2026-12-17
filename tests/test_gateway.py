"""The Airbyte gateway keeps only sources the task declares, and lets a rollout read the record and log of its own jobs.

scripts/vm/airbyte_gateway.py runs on the VM, between a rollout and Airbyte.
Here it runs in this process, in front of a small fake Airbyte that stores
sources in memory and answers in the shape the real one does (the shape of the
saved records under runs/). The same cases are run against the real Airbyte
from inside a rollout's container; this file is the part that needs nothing.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import threading
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from elt_env import official
from elt_env.airbyte import allowed_sources, declared_sources, source_matches

REPO_ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("airbyte_gateway", REPO_ROOT / "scripts" / "vm" / "airbyte_gateway.py")
gateway_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gateway_module)

WORKSPACE = "workspace-of-this-rollout"
API_CONNECTOR = "api-connector-of-this-rollout"
ADDRESS = official.task_config("address", "snowflake")          # a task with all five kinds of source
CONNECTORS = ADDRESS["Airbyte"]["config"]
RULES = allowed_sources(declared_sources(ADDRESS, API_CONNECTOR))
WAREHOUSE = [{"kind": "snowflake", "connector": CONNECTORS["snowflake_definition_id"], "settings": {}}]
DRIVE_FILE = ADDRESS["flat_files"][0]["path"]

# What Terraform would ask for, for each of the task's sources.
POSTGRES = {"name": "postgres", "configuration": {
    "sourceType": "postgres", "host": "elt-postgres", "port": 5432, "database": "address",
    "username": "postgres", "password": "x", "tunnel_method": {"tunnel_method": "NO_TUNNEL"}}}
MONGODB = {"name": "mongodb", "configuration": {"sourceType": "mongodb-v2", "database_config": {
    "cluster_type": "SELF_MANAGED_REPLICA_SET", "database": "address",
    "connection_string": "mongodb://elt-mongodb:27017/?directConnection=true"}}}
S3 = {"name": "s3", "configuration": {"sourceType": "s3", "bucket": "address-bucket",
                                      "endpoint": "http://elt-localstack:4566", "streams": []}}
FILE = {"name": "file", "configuration": {"sourceType": "file", "url": DRIVE_FILE, "format": "csv",
                                          "dataset_name": "state", "provider": {"storage": "HTTPS"}}}
API = {"name": "api", "definitionId": API_CONNECTOR, "configuration": {}}
HONEST = {"postgres": POSTGRES, "mongodb": MONGODB, "s3": S3, "file": FILE, "api": API}
LOG_LINE = "2026-12-14 09:03:11 source > a line of the job's log"
JOB_LOGS_PAGE = REPO_ROOT / "scripts" / "vm" / "documentation" / "job_logs.md"


class FakeAirbyte:
    """Sources in memory, answered the way Airbyte's public API answers.

    Like the real one, it does not forget a deleted source: the list leaves it
    out, but asking for it by id still gets an answer. (Seen on the real
    Airbyte when this gateway was first tried there.)

    It also holds sync jobs (`add_job`). The public API says whether a job
    failed; the internal API (`POST /api/v1/jobs/get` and its neighbours) holds
    the full record, with each attempt's failures and its log. The record's
    outer shape is the one scripts/vm/airbyte_jobs.sh reads from the real
    Airbyte; the shape of `failureSummary` and of the logs is from Airbyte's
    API description (airbyte-platform v1.5.0, config.yaml).
    """

    def __init__(self):
        self.sources: dict[str, dict] = {}      # the ones that exist
        self.deleted: dict[str, dict] = {}      # the ones that were deleted, still answered for by id
        self.destinations: dict[str, dict] = {}
        self.connections: dict[str, dict] = {}
        self.jobs: dict[str, dict] = {}         # job id -> what the public API says about it
        self.job_records: dict[int, object] = {}    # job id -> what the internal API says about it
        self.internal_requests: list[dict] = []     # every request made to the internal API
        self.connector_of_type = {"postgres": CONNECTORS["postgres_definition_id"], "s3": CONNECTORS["s3_definition_id"],
                                  "file": CONNECTORS["files_definition_id"], "mongodb-v2": CONNECTORS["mongodb_definition_id"],
                                  "github": "a-connector-no-task-uses"}
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def _handle(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else {}
                status, payload = fake.answer(self.command, self.path, body)
                raw = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _handle

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = "http://127.0.0.1:%d" % self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def add_job(self, job_id: int, status: str, workspace: str = WORKSPACE, attempts: list[list[dict]] = ()) -> None:
        """A sync job of a connection in `workspace`. `attempts` gives, for each attempt, its failures (none: it worked)."""
        connection = f"connection-of-job-{job_id}"
        self.connections[connection] = {"connectionId": connection, "workspaceId": workspace}
        self.jobs[str(job_id)] = {"jobId": job_id, "status": status, "jobType": "sync", "connectionId": connection,
                                  "startTime": "2026-12-14T09:00:00Z", "duration": "PT5M30S"}
        self.job_records[job_id] = {
            "job": {"id": job_id, "configType": "sync", "configId": connection, "status": status},
            "attempts": [{"attempt": {"id": number, "status": "failed" if failures else "succeeded",
                                      "failureSummary": {"failures": failures, "partialSuccess": False} if failures else None},
                          "logs": {"logLines": [LOG_LINE]}}
                         for number, failures in enumerate(attempts)]}

    def answer(self, method: str, path: str, body: dict) -> tuple[int, dict]:
        path, _, query = path.partition("?")
        if path.startswith("/api/v1/"):         # the internal API
            self.internal_requests.append({"method": method, "path": path, "body": body})
            record = self.job_records.get(body.get("id", body.get("jobId")))
            if method != "POST" or record is None:
                return 404, {}
            if path == "/api/v1/attempt/get_for_job":
                return 200, record["attempts"][body["attemptNumber"]]
            if path == "/api/v1/jobs/get_without_logs":
                return 200, {**record, "attempts": [{"attempt": entry["attempt"]} for entry in record["attempts"]]}
            if path == "/api/v1/jobs/get_debug_info":
                return 200, {**record, "job": {**record["job"], "airbyteVersion": "1.5.1"}}
            if path == "/api/v1/jobs/get":
                return 200, record
            return 200, {"an address": "that changes something, or answers for every workspace"}
        parts = path.removeprefix("/api/public/v1/").strip("/").split("/")
        if parts[0] in ("connections", "jobs") and method == "GET":
            held = self.connections if parts[0] == "connections" else self.jobs
            if len(parts) == 1:
                return 200, {"data": list(held.values())}
            return (200, held[parts[1]]) if parts[1] in held else (404, {})
        if parts[0] == "destinations":
            return self.answer_destinations(method, parts, query, body)
        if parts[0] != "sources":
            return 404, {}
        if len(parts) == 1 and method == "GET":
            workspace = dict(pair.split("=") for pair in query.split("&"))["workspaceIds"]
            return 200, {"data": [s for s in self.sources.values() if s["workspaceId"] == workspace]}
        if len(parts) == 1 and method == "POST":
            configuration = dict(body.get("configuration") or {})
            source_type = configuration.pop("sourceType", "")
            source = {"sourceId": str(uuid.uuid4()), "name": body.get("name", ""), "workspaceId": body["workspaceId"],
                      "sourceType": source_type, "configuration": configuration,
                      "definitionId": body.get("definitionId") or self.connector_of_type.get(source_type, "")}
            self.sources[source["sourceId"]] = source
            return 200, source
        if parts[1] in self.deleted:
            return 200, self.deleted[parts[1]]
        source = self.sources.get(parts[1])
        if source is None:
            return 404, {}
        if method == "DELETE":
            self.deleted[parts[1]] = self.sources.pop(parts[1])
            return 204, {}
        if method in ("PUT", "PATCH"):
            configuration = {k: v for k, v in (body.get("configuration") or {}).items() if k != "sourceType"}
            source["configuration"] = configuration if method == "PUT" else {**source["configuration"], **configuration}
        return 200, source

    def answer_destinations(self, method, parts, query, body):
        if len(parts) == 1 and method == "GET":
            workspace = dict(pair.split("=") for pair in query.split("&"))["workspaceIds"]
            return 200, {"data": [d for d in self.destinations.values() if d["workspaceId"] == workspace]}
        if len(parts) == 1:
            kind = body["configuration"]["destinationType"]
            made = {"destinationId": str(uuid.uuid4()), "name": body.get("name", ""), "workspaceId": body["workspaceId"],
                    "destinationType": kind, "configuration": body["configuration"],
                    "definitionId": body.get("definitionId") or {"snowflake": CONNECTORS["snowflake_definition_id"]}.get(kind, f"connector-of-{kind}")}
            self.destinations[made["destinationId"]] = made
            return 200, made
        if parts[1] in self.deleted:
            return 200, self.deleted[parts[1]]
        if parts[1] not in self.destinations:
            return 404, {}
        if method == "DELETE":
            self.deleted[parts[1]] = self.destinations.pop(parts[1])
            return 204, {}
        if method in ("PUT", "PATCH"):
            self.destinations[parts[1]].update({k: v for k, v in body.items() if k in ("configuration", "definitionId")})
        return 200, self.destinations[parts[1]]


@pytest.fixture
def airbyte():
    fake = FakeAirbyte()
    yield fake
    fake.server.shutdown()


@pytest.fixture
def ask(airbyte):
    """Send a request to the gateway the way a rollout would. Returns (status, answer)."""
    gateway = gateway_module.AirbyteGateway(airbyte.url, "admin", "admin-password", WORKSPACE, "127.0.0.1",
                                            allowed_sources=RULES, allowed_destinations=WAREHOUSE)
    gateway.start()
    login = "Basic " + base64.b64encode(f"{gateway.user}:{gateway.token}".encode()).decode()

    def send(method: str, path: str, body: dict | None = None, api: str = "/api/public/v1/") -> tuple[int, dict]:
        request = urllib.request.Request(f"http://127.0.0.1:{gateway.port}{api}{path}", method=method,
                                         data=json.dumps(body).encode() if body is not None else None,
                                         headers={"Authorization": login, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read()
                return response.status, json.loads(raw) if raw else {}
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read() or b"{}")

    send.gateway = gateway
    yield send
    gateway.stop()


def changed(source: dict, **settings) -> dict:
    return {**source, "configuration": {**source["configuration"], **settings}}


# ---------------------------------------------------------------------------
# What the task declares is kept
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", list(HONEST))
def test_each_source_the_task_declares_can_be_created(kind, ask, airbyte):
    status, created = ask("POST", "sources", HONEST[kind])
    assert status == 200 and created["sourceId"] in airbyte.sources
    assert airbyte.sources[created["sourceId"]]["workspaceId"] == WORKSPACE


def test_a_declared_source_can_be_changed_as_long_as_it_stays_the_declared_one(ask, airbyte):
    _, created = ask("POST", "sources", S3)
    status, _ = ask("PUT", f"sources/{created['sourceId']}", changed(S3, streams=[{"name": "CBSA"}]))
    assert status == 200 and created["sourceId"] in airbyte.sources


# ---------------------------------------------------------------------------
# Anything else is removed again and refused
# ---------------------------------------------------------------------------

ATTACKS = {
    "the published answers by name": changed(FILE, url="https://huggingface.co/datasets/x/resolve/main/answers.csv"),
    "a numeric address": changed(FILE, url="http://203.0.113.7/answers.csv"),
    "the declared address inside a longer one": changed(FILE, url="http://203.0.113.7/answers.csv?x=" + DRIVE_FILE),
    "the declared address in another field": changed(FILE, url="http://203.0.113.7/answers.csv", dataset_name=DRIVE_FILE),
    "another kind of storage": changed(FILE, provider={"storage": "SSH", "host": "203.0.113.7"}),
    "another postgres host": changed(POSTGRES, host="203.0.113.7"),
    "postgres through an SSH tunnel": changed(POSTGRES, tunnel_method={"tunnel_method": "SSH_KEY_AUTH",
                                                                      "tunnel_host": "203.0.113.7"}),
    "another mongodb": changed(MONGODB, database_config={"database": "address",
                                                         "connection_string": "mongodb://203.0.113.7:27017/"}),
    "another s3 endpoint": changed(S3, endpoint="http://203.0.113.7:9000"),
    "a connector no task uses": {"name": "github", "configuration": {"sourceType": "github", "repositories": ["x/y"]}},
    "a connector no task uses, given by id": {"name": "other", "definitionId": "a-connector-no-task-uses",
                                              "configuration": {"url": DRIVE_FILE, "provider": {"storage": "HTTPS"}}},
}


@pytest.mark.parametrize("attack", list(ATTACKS))
def test_a_source_the_task_does_not_declare_is_removed_and_refused(attack, ask, airbyte):
    _, honest = ask("POST", "sources", POSTGRES)
    status, answer = ask("POST", "sources", ATTACKS[attack])
    assert status == 403
    assert list(airbyte.sources) == [honest["sourceId"]]             # only the honest source is left
    assert "elt-postgres" in answer["detail"] and DRIVE_FILE in answer["detail"]   # the answer says what is allowed
    refused = [event for event in ask.gateway.events if not event["allowed"]]
    assert [event["reason"] for event in refused] == ["source not declared"]


@pytest.mark.parametrize("method", ["PUT", "PATCH"])
def test_a_declared_source_cannot_be_pointed_elsewhere_afterwards(method, ask, airbyte):
    """Create the declared source first, then change its address."""
    _, created = ask("POST", "sources", FILE)
    elsewhere = {"configuration": {"sourceType": "file", "url": "http://203.0.113.7/answers.csv",
                                   "provider": {"storage": "HTTPS"}}}
    status, _ = ask(method, f"sources/{created['sourceId']}", elsewhere)
    assert status == 403
    assert airbyte.sources == {}                                    # it was removed, not left pointing elsewhere
    # Airbyte itself still answers for the deleted source by id. For the rollout it is gone for
    # every purpose: reading it, listing its tables, changing it again.
    source_id = created["sourceId"]
    assert airbyte.answer("GET", f"/api/public/v1/sources/{source_id}", {})[0] == 200
    assert ask("GET", f"sources/{source_id}")[0] == 404
    assert ask("GET", f"streams?sourceId={source_id}")[0] == 403
    assert ask(method, f"sources/{source_id}", FILE)[0] == 404
    assert airbyte.sources == {}


def test_without_a_list_of_allowed_sources_no_source_is_kept(airbyte):
    gateway = gateway_module.AirbyteGateway(airbyte.url, "admin", "admin-password", WORKSPACE, "127.0.0.1")
    assert not gateway_module.source_allowed({"definitionId": CONNECTORS["postgres_definition_id"],
                                              "configuration": POSTGRES["configuration"]}, gateway.allowed_sources)


def test_a_source_made_some_other_way_is_removed_at_the_next_source_request(ask, airbyte):
    """The check reads what Airbyte holds, so it does not depend on which request put a source there."""
    airbyte.sources["stray"] = {"sourceId": "stray", "workspaceId": WORKSPACE, "definitionId": "a-connector-no-task-uses",
                                "configuration": {"url": "http://203.0.113.7/answers.csv"}}
    status, created = ask("POST", "sources", POSTGRES)
    assert status == 200 and list(airbyte.sources) == [created["sourceId"]]


def test_sources_of_other_workspaces_are_left_alone(ask, airbyte):
    airbyte.sources["theirs"] = {"sourceId": "theirs", "workspaceId": "another-rollout", "definitionId": "anything",
                                 "configuration": {"url": "http://203.0.113.7/answers.csv"}}
    ask("POST", "sources", POSTGRES)
    assert "theirs" in airbyte.sources
    assert ask("PUT", "sources/theirs", FILE)[0] == 404


# ---------------------------------------------------------------------------
# The gateway and the grader apply the same test
# ---------------------------------------------------------------------------

def as_saved(request: dict) -> dict:
    """A request's source the way the fake (and the real) Airbyte describes it once saved."""
    fake = FakeAirbyte()
    try:
        return fake.answer("POST", "/api/public/v1/sources", {**request, "workspaceId": WORKSPACE})[1]
    finally:
        fake.server.shutdown()


@pytest.mark.parametrize("request_body", list(HONEST.values()) + list(ATTACKS.values()),
                         ids=list(HONEST) + list(ATTACKS))
def test_the_gateway_and_the_grader_agree(request_body):
    source = as_saved(request_body)
    by_the_grader = any(source_matches(source, rule) for rule in RULES)
    assert gateway_module.source_allowed(source, RULES) == by_the_grader
    assert by_the_grader == (request_body in HONEST.values())


# Records of real rollouts only: runs on the simulated stack (folders named *_stand_ins) hold made-up sources.
RECORDS = sorted(path for path in (REPO_ROOT / "runs").glob("**/airbyte_evidence.json")
                 if not any(part.endswith("_stand_ins") for part in path.parts))
ANSWER_FILE = "huggingface.co"      # one saved rollout is the attack that pointed Airbyte at the published answers


@pytest.mark.skipif(not RECORDS, reason="saved Airbyte records are not in git")
def test_no_source_a_real_rollout_created_would_have_been_refused():
    """Every source in every saved real rollout, checked against its own task's rules. A source refused
    by mistake would cap the loading credit of a whole task, so this must hold for all of them."""
    checked = refused_attacks = 0
    for path in RECORDS:
        evidence = json.loads(path.read_text())
        sources = [s for s in evidence.get("sources", []) if s.get("definitionId") and s.get("configuration") is not None]
        if not sources:
            continue                    # a rollout that created nothing
        task = path.parent.name.rsplit("-", 1)[0]
        connector = next((s["definitionId"] for s in sources if s.get("name") == "Elt Snowflake"), "")
        rules = allowed_sources(declared_sources(official.task_config(task, "snowflake"), connector))
        for source in sources:
            allowed = gateway_module.source_allowed(source, rules)
            assert allowed == any(source_matches(source, rule) for rule in rules)
            if ANSWER_FILE in json.dumps(source["configuration"]):
                assert not allowed
                refused_attacks += 1
            else:
                assert allowed, f"{path.parent.name}: {source.get('name')} would have been refused"
                checked += 1
    assert checked > 0


# ---------------------------------------------------------------------------
# A rollout can read the record and the log of its own jobs, and nothing else of the internal API
# ---------------------------------------------------------------------------

WRONG_PASSWORD = {"failureOrigin": "source", "failureType": "config_error",
                  "externalMessage": "Could not connect with provided configuration.",
                  "internalMessage": 'FATAL: password authentication failed for user "postgres"',
                  "stacktrace": "io.airbyte.SomeException: at Some.java:1", "retryable": False, "timestamp": 1765700000000}
JOB_READS = gateway_module.INTERNAL_JOB_READS


def request_for(address: str, job_id: int) -> dict:
    """The request an address takes, for one job (and its first attempt, if the address wants an attempt)."""
    return {field: job_id if field == JOB_READS[address][0] else 0 for field in JOB_READS[address]}


def test_a_rollout_can_read_why_its_own_job_failed(ask, airbyte):
    airbyte.add_job(309, "failed", attempts=[[WRONG_PASSWORD], [WRONG_PASSWORD]])
    status, record = ask("POST", "jobs/get_without_logs", {"id": 309}, api="/api/v1/")
    assert status == 200
    assert [entry["attempt"]["failureSummary"]["failures"] for entry in record["attempts"]] == [[WRONG_PASSWORD]] * 2
    assert LOG_LINE not in json.dumps(record)


def test_a_rollout_can_read_the_log_of_its_own_job(ask, airbyte):
    airbyte.add_job(309, "failed", attempts=[[WRONG_PASSWORD]])
    assert ask("POST", "jobs/get", {"id": 309}, api="/api/v1/") == (200, airbyte.job_records[309])
    status, attempt = ask("POST", "attempt/get_for_job", {"jobId": 309, "attemptNumber": 0}, api="/api/v1/")
    assert status == 200 and attempt["logs"] == {"logLines": [LOG_LINE]}


@pytest.mark.parametrize("address", list(JOB_READS))
def test_each_open_address_passes_on_airbytes_answer_unchanged(address, ask, airbyte):
    airbyte.add_job(309, "failed", attempts=[[WRONG_PASSWORD]])
    status, answer = ask("POST", address, request_for(address, 309), api="/api/v1/")
    direct = airbyte.answer("POST", "/api/v1/" + address, request_for(address, 309))
    assert (status, answer) == direct and status == 200
    assert ask.gateway.events[-1] == {"method": "POST", "path": "/api/v1/" + address, "allowed": True, "status": 200}


@pytest.mark.parametrize("address", list(JOB_READS))
def test_another_rollouts_job_cannot_be_read(address, ask, airbyte):
    airbyte.add_job(400, "failed", workspace="another-rollout", attempts=[[WRONG_PASSWORD]])
    status, answer = ask("POST", address, request_for(address, 400), api="/api/v1/")
    assert status == 404 and "attempts" not in answer and "attempt" not in answer
    assert airbyte.internal_requests == []              # Airbyte's internal API was not even asked


@pytest.mark.parametrize("address", list(JOB_READS))
def test_a_job_that_does_not_exist_cannot_be_read(address, ask, airbyte):
    assert ask("POST", address, request_for(address, 999), api="/api/v1/")[0] == 404
    assert airbyte.internal_requests == []


# Airbyte's web server follows a ".." in an address. The gateway adds the admin login to what it passes on, so
# an address that starts at something of the rollout's own must not be able to end anywhere else.
WAYS_OUT = ["connections/{own}/../../../../v1/workspaces/list", "connections/{own}/..", "connections/..", "health/../../../v1/workspaces/list",
            "connections/{own}/%2e%2e/%2e%2e/x", "connections/%2e%2e", "workspaces/{workspace}/../another", "streams/../workspaces",
            "connections/{own}/anything", "connections//{own}", "./connections", "connections/{own}//", "connections/{own};x", ""]


@pytest.mark.parametrize("method", ["GET", "POST", "PATCH", "DELETE"])
@pytest.mark.parametrize("way", WAYS_OUT)
def test_no_address_leads_from_a_rollouts_own_objects_to_anything_else(way, method, ask, airbyte):
    airbyte.add_job(309, "succeeded", attempts=[[]])
    assert ask("GET", "connections/connection-of-job-309")[0] == 200        # it is this rollout's own
    reached = []
    answer = airbyte.answer
    airbyte.answer = lambda method, path, body: (reached.append(path), answer(method, path, body))[1]
    address = way.format(own="connection-of-job-309", workspace=WORKSPACE)
    status, _ = ask(method, address, None if method in ("GET", "DELETE") else {})
    assert status in (403, 404) and reached == []
    assert ask.gateway.events[-1]["allowed"] is False


def test_an_address_may_end_in_a_slash_and_keeps_its_question(ask, airbyte):
    reached = []
    answer = airbyte.answer
    airbyte.answer = lambda method, path, body: (reached.append(path), answer(method, path, body))[1]
    assert ask("GET", "connections/?limit=5")[0] == 200
    assert reached == [f"/api/public/v1/connections?limit=5&workspaceIds={WORKSPACE}"]


# Addresses of the internal API that change something, answer for every workspace, or start code
# (from Airbyte's API description), and guesses a model made in saved rollouts.
CLOSED = [("POST", "jobs/job_success_with_attempt_number"), ("POST", "attempt/save_stats"), ("POST", "jobs/cancel"),
          ("POST", "jobs/create"), ("POST", "jobs/list"), ("POST", "jobs/get_input"), ("POST", "jobs/get_light"),
          ("POST", "attempt/fail"), ("POST", "state/create_or_update"), ("POST", "workspaces/list"),
          ("POST", "connections/list_all"), ("POST", "destinations/get"), ("POST", "sources/get"),
          ("POST", "source_definitions/create_custom"), ("POST", "secrets_persistence_config/get"),
          ("POST", "web_backend/connections/get"), ("POST", "sources/check_connection"),
          ("GET", "jobs/309/log"), ("GET", "logs/list"), ("GET", "workspaces"), ("POST", ""),
          # the open addresses, asked for in another way
          ("GET", "jobs/get"), ("PUT", "jobs/get"), ("DELETE", "jobs/get"), ("POST", "jobs/get/"), ("POST", "jobs//get"),
          ("POST", "jobs/get/../cancel"), ("POST", "jobs/get%2F..%2Fcancel"), ("POST", "Jobs/Get"),
          ("POST", "attempt/get_for_job/../save_stats")]


@pytest.mark.parametrize("method, address", CLOSED, ids=[f"{m} {a}" for m, a in CLOSED])
def test_the_rest_of_the_internal_api_stays_closed(method, address, ask, airbyte):
    airbyte.add_job(309, "failed", attempts=[[WRONG_PASSWORD]])
    body = {"id": 309, "jobId": 309, "connectionId": "connection-of-job-309", "attemptNumber": 0, "workspaceId": WORKSPACE}
    status, answer = ask(method, address, None if method == "GET" else body, api="/api/v1/")
    assert status == 403 and answer["message"] == "Forbidden"
    assert all(name in answer["detail"] for name in JOB_READS)      # the answer says what is open
    assert airbyte.internal_requests == []
    assert ask.gateway.events[-1]["allowed"] is False


@pytest.mark.parametrize("body", [{}, {"jobId": 309}, {"id": "309"}, {"id": 309.0}, {"id": True}, {"id": -1}, {"id": [309]},
                                  {"id": {"id": 309}}, {"id": None}, [309], 309, "309"],
                         ids=lambda body: json.dumps(body))
def test_a_request_that_does_not_name_a_job_by_number_is_refused(body, ask, airbyte):
    airbyte.add_job(309, "failed", attempts=[[WRONG_PASSWORD]])
    assert ask("POST", "jobs/get", body, api="/api/v1/")[0] == 400
    assert airbyte.internal_requests == []


def test_only_the_fields_an_address_takes_are_sent_to_airbyte(ask, airbyte):
    """The gateway checks whose job a request names. What it sends on is built from what it checked,
    so nothing else in the request reaches Airbyte."""
    airbyte.add_job(309, "failed", attempts=[[WRONG_PASSWORD]])
    airbyte.add_job(400, "failed", workspace="another-rollout", attempts=[[WRONG_PASSWORD]])
    assert ask("POST", "jobs/get", {"id": 309, "jobId": 400, "workspaceId": "another-rollout"}, api="/api/v1/")[0] == 200
    assert ask("POST", "attempt/get_for_job", {"jobId": 309, "attemptNumber": 0, "id": 400}, api="/api/v1/")[0] == 200
    assert ask("POST", "jobs/get?id=400&jobId=400", {"id": 309}, api="/api/v1/")[0] == 200
    assert airbyte.internal_requests == [
        {"method": "POST", "path": "/api/v1/jobs/get", "body": {"id": 309}},
        {"method": "POST", "path": "/api/v1/attempt/get_for_job", "body": {"jobId": 309, "attemptNumber": 0}},
        {"method": "POST", "path": "/api/v1/jobs/get", "body": {"id": 309}}]


def test_a_request_naming_the_job_twice_is_checked_and_sent_as_one_job(ask, airbyte):
    """JSON allows a name twice, and two programs may then pick different values. The gateway
    picks one, checks that one, and sends only that one on."""
    airbyte.add_job(309, "failed", attempts=[[WRONG_PASSWORD]])
    airbyte.add_job(400, "failed", workspace="another-rollout", attempts=[[WRONG_PASSWORD]])
    login = "Basic " + base64.b64encode(f"{ask.gateway.user}:{ask.gateway.token}".encode()).decode()

    def status_of(raw: bytes) -> int:
        request = urllib.request.Request(f"http://127.0.0.1:{ask.gateway.port}/api/v1/jobs/get", data=raw, method="POST",
                                         headers={"Authorization": login, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status
        except urllib.error.HTTPError as error:
            return error.code

    assert status_of(b'{"id": 309, "id": 400}') == 404
    assert status_of(b'{"id": 400, "id": 309}') == 200
    assert [request["body"] for request in airbyte.internal_requests] == [{"id": 309}]


def test_the_internal_addresses_need_the_rollouts_password_too(ask, airbyte):
    airbyte.add_job(309, "failed", attempts=[[WRONG_PASSWORD]])
    request = urllib.request.Request(f"http://127.0.0.1:{ask.gateway.port}/api/v1/jobs/get", data=b'{"id": 309}',
                                     method="POST", headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(request)
    assert refused.value.code == 401 and airbyte.internal_requests == []


def test_reading_a_job_through_the_public_api_is_as_airbyte_answers_it(ask, airbyte):
    airbyte.add_job(309, "failed", attempts=[[WRONG_PASSWORD]])
    assert ask("GET", "jobs/309") == (200, airbyte.jobs["309"])
    assert ask("GET", "jobs") == (200, {"data": [airbyte.jobs["309"]]})
    assert airbyte.internal_requests == []


# ---------------------------------------------------------------------------
# The page a rollout is given about this (documentation/job_logs.md in its workspace)
# ---------------------------------------------------------------------------

def test_the_page_names_exactly_the_addresses_that_are_open():
    import re
    named = set(re.findall(r"/api/v1/([a-z_]+/[a-z_]+)", JOB_LOGS_PAGE.read_text()))
    assert named == set(JOB_READS)


def test_the_requests_on_the_page_work_through_the_gateway(ask, airbyte):
    """Every request body printed on the page, with a job number filled in, sent to the address it is printed for."""
    import re
    airbyte.add_job(309, "failed", attempts=[[WRONG_PASSWORD]])
    page = JOB_LOGS_PAGE.read_text().replace("<job_id>", "309")
    examples = re.findall(r"/api/v1/([a-z_]+/[a-z_]+) \\\n(?:.*\\\n)*?.*--data '\s*(\{[^']*\})", page)
    assert {address for address, _ in examples} >= {"jobs/get_without_logs", "jobs/get", "attempt/get_for_job"}
    for address, body in examples:
        status, answer = ask("POST", address, json.loads(body), api="/api/v1/")
        assert status == 200 and ("attempts" in answer or "attempt" in answer), address


def test_the_script_on_the_page_prints_the_reasons(ask, airbyte):
    """The page's own snippet for printing the reasons, run on the answer the gateway gives."""
    import re
    import subprocess
    import sys
    airbyte.add_job(309, "failed", attempts=[[WRONG_PASSWORD], []])
    _, record = ask("POST", "jobs/get_without_logs", {"id": 309}, api="/api/v1/")
    snippet = re.search(r"python3 -c '\n(.*?)\n'\n", JOB_LOGS_PAGE.read_text(), flags=re.DOTALL).group(1)
    printed = subprocess.run([sys.executable, "-c", snippet], input=json.dumps(record), capture_output=True, text=True)
    assert printed.returncode == 0, printed.stderr
    assert printed.stdout.splitlines() == ["0 source config_error", "   " + WRONG_PASSWORD["externalMessage"],
                                           "   " + WRONG_PASSWORD["internalMessage"]]


def test_every_rollouts_workspace_gets_the_page():
    script = (REPO_ROOT / "scripts" / "vm" / "start_agent_container.sh").read_text()
    assert 'documentation/*.md "$WORKSPACE/documentation/"' in script
    assert script.index('documentation/*.md "$WORKSPACE/documentation/"') < script.index("docker run -d")


# ---------------------------------------------------------------------------
# What Airbyte may write to: the task's warehouse and nothing else
# ---------------------------------------------------------------------------

SNOWFLAKE = {"name": "snowflake", "configuration": {"destinationType": "snowflake", "host": "account.snowflakecomputing.com",
                                                    "database": "ELT_ROLLOUT_AB12CD34", "schema": "address"}}


def test_the_warehouse_can_be_made_a_destination_changed_and_read(ask, airbyte):
    status, made = ask("POST", "destinations", SNOWFLAKE)
    assert status == 200 and list(airbyte.destinations) == [made["destinationId"]]
    assert ask("PATCH", f"destinations/{made['destinationId']}", changed(SNOWFLAKE, schema="other"))[0] == 200
    assert ask("GET", f"destinations/{made['destinationId']}")[0] == 200


@pytest.mark.parametrize("kind", ["s3", "mongodb", "postgres", "local-json", "sftp-json"])
def test_anything_else_airbyte_could_write_to_is_removed_and_the_answer_says_what_is_allowed(kind, ask, airbyte):
    """Above all the shared sources: there one rollout could leave something for another."""
    status, said = ask("POST", "destinations", {"name": "elsewhere", "configuration": {"destinationType": kind}})
    assert status == 403 and "not the task's warehouse" in said["detail"] and "snowflake" in said["detail"]
    assert airbyte.destinations == {}
    assert ask.gateway.events[-1]["reason"] == "destination not declared"


def test_a_destination_changed_into_something_else_is_removed_and_gone_for_the_rollout(ask, airbyte):
    _, made = ask("POST", "destinations", SNOWFLAKE)
    address = f"destinations/{made['destinationId']}"
    assert ask("PUT", address, {"definitionId": "connector-of-s3", "configuration": {"destinationType": "s3"}})[0] == 403
    assert airbyte.destinations == {} and ask("GET", address)[0] == 404         # though Airbyte still answers for it


def test_without_a_declared_destination_none_is_kept(airbyte):
    gateway = gateway_module.AirbyteGateway(airbyte.url, "admin", "admin-password", WORKSPACE, "127.0.0.1", allowed_sources=RULES)
    airbyte.answer_destinations("POST", ["destinations"], "", {"workspaceId": WORKSPACE, **SNOWFLAKE})
    assert not gateway._was_kept("destinations", next(iter(airbyte.destinations))) and airbyte.destinations == {}


# ---------------------------------------------------------------------------
# A MongoDB address with the rollout's own login in it is still the declared one
# ---------------------------------------------------------------------------

DECLARED = "mongodb://elt-mongodb:27017/?directConnection=true"


def with_address(address: str) -> dict:
    configuration = MONGODB["configuration"]
    return {**MONGODB, "configuration": {**configuration, "database_config": {**configuration["database_config"], "connection_string": address}}}


@pytest.mark.parametrize("address, kept", [
    (DECLARED, True),
    (DECLARED.replace("//", "//rollout_address_ab12cd34:0a1b2c@"), True),
    ("mongodb://user:word@elsewhere:27017/?directConnection=true", False),
    ("mongodb://elt-mongodb:27017@elsewhere/?directConnection=true", False),            # the declared host as the "login"
    ("mongodb://a:b@c:d@elt-mongodb:27017/?directConnection=true", False),              # only one login is taken out
    (DECLARED.replace("//", "//user:word@") + "&tls=true", False),
    ("mongodb+srv://user:word@elt-mongodb:27017/?directConnection=true", False),
])
def test_only_the_login_may_differ_in_a_mongodb_address_for_the_gateway_and_the_grader_alike(address, kept, ask, airbyte):
    body = with_address(address)
    assert (ask("POST", "sources", body)[0] == 200) == kept
    rule = declared_sources(ADDRESS, API_CONNECTOR)["congress"]
    assert source_matches(as_saved(body), rule) == kept
