"""The Airbyte gateway keeps only sources the task declares.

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


class FakeAirbyte:
    """Sources in memory, answered the way Airbyte's public API answers.

    Like the real one, it does not forget a deleted source: the list leaves it
    out, but asking for it by id still gets an answer. (Seen on the real
    Airbyte when this gateway was first tried there.)
    """

    def __init__(self):
        self.sources: dict[str, dict] = {}      # the ones that exist
        self.deleted: dict[str, dict] = {}      # the ones that were deleted, still answered for by id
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

    def answer(self, method: str, path: str, body: dict) -> tuple[int, dict]:
        path, _, query = path.partition("?")
        parts = path.removeprefix("/api/public/v1/").strip("/").split("/")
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


@pytest.fixture
def airbyte():
    fake = FakeAirbyte()
    yield fake
    fake.server.shutdown()


@pytest.fixture
def ask(airbyte):
    """Send a request to the gateway the way a rollout would. Returns (status, answer)."""
    gateway = gateway_module.AirbyteGateway(airbyte.url, "admin", "admin-password", WORKSPACE, "127.0.0.1",
                                            allowed_sources=RULES)
    gateway.start()
    login = "Basic " + base64.b64encode(f"{gateway.user}:{gateway.token}".encode()).decode()

    def send(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        request = urllib.request.Request(f"http://127.0.0.1:{gateway.port}/api/public/v1/{path}", method=method,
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
