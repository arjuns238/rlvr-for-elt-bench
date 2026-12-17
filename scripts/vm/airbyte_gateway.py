"""Runs ON the VM, inside rollout_guard.py: a gateway between one rollout and Airbyte.

Airbyte has one login, its admin, which can see and change everything on the
instance. The benchmark hands that login to the agent. With several rollouts
sharing one Airbyte, a rollout holding it could trigger or delete a sibling's
syncs, or create a workspace nobody is watching and load files through it.
And Airbyte reads whatever a source is pointed at, so a rollout could point one
at the published answers.

So a rollout is not given Airbyte's address or login. It is given this gateway:
an address and a throwaway password that exist only for that rollout. The
gateway adds the real admin login and passes a request on only if it concerns
the rollout's own workspace:

    lists                      are answered for the rollout's workspace only
    creating or changing a     allowed only for a source the task declares: the right
      source                     connector, reading from the place config.yaml names.
                                 Any other source is removed again and the request refused.
    creating or changing a     allowed only for the task's warehouse: the connector config.yaml
      destination                names. Anything else Airbyte could write to is removed again and
                                 refused, above all the shared sources, where one rollout could
                                 leave something for another. (That a load goes into the
                                 rollout's own database is the warehouse login's doing.)
    creating a connection      allowed between the rollout's own source and destination
    starting or stopping       allowed for the rollout's own connections
      a sync
    reading, changing or       allowed for objects that belong to the rollout's workspace
      deleting one object
    a job's full record        allowed for the rollout's own jobs: what happened in each attempt,
      and its log                why it failed, and the log. These are four addresses of Airbyte's
                                 internal API (`INTERNAL_JOB_READS`); they only read.
    workspaces                 the rollout can read its own; it cannot create or delete any
    anything else              refused, including the rest of Airbyte's internal API

Every request is recorded (method, path, allowed or refused and why), never its body.
"""

from __future__ import annotations

import base64
import contextlib
import hmac
import json
import re
import secrets
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PUBLIC_API = "/api/public/v1/"
# The kinds of object the public API has, and for each the field that says whose it is.
OWNED_KINDS = ("sources", "destinations", "connections", "jobs")
SOURCE_NOT_DECLARED = "source not declared"     # the reason recorded when a source is refused
DESTINATION_NOT_DECLARED = "destination not declared"       # ... and a destination
# A MongoDB address may carry the rollout's own login (mongodb://<user>:<password>@...). Which login
# is used does not change where the connector reads from, so it is left out of the comparison.
LOGIN_IN_ADDRESS = re.compile(r"^mongodb://[A-Za-z0-9_]+:[A-Za-z0-9_]+@")

# Airbyte's public API says that a job failed, not why. The reason and the log are in
# its internal API, the one Airbyte's own screens read. That API is not only for
# reading: Airbyte's own workers report through it (a job's outcome, the rows it
# loaded), it answers for every workspace at once, and it can register new connectors.
# So it stays closed, except for these addresses. Each only reads, and each names one
# job, which must be the rollout's own. Airbyte's answer is passed on unchanged.
#
#     address under /api/v1/      the fields of its request (the first is the job's id)
INTERNAL_API = "/api/v1/"
INTERNAL_JOB_READS = {
    "jobs/get": ("id",),                                # the job, every attempt with its failure, and the logs
    "jobs/get_without_logs": ("id",),                   # the same without the logs
    "jobs/get_debug_info": ("id",),                     # the job with the connectors' versions, and the logs
    "attempt/get_for_job": ("jobId", "attemptNumber"),  # one attempt and its log
}


# ---- which sources a rollout may have --------------------------------------

def setting(configuration, path: str):
    """The value at a dotted path inside a source's configuration, or None."""
    value = configuration
    for part in path.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return value


def without_login(value) -> str:
    """A setting as text, without a login in front of a MongoDB address. Only a plain name and password
    are taken out, once, at the very start; what is left has to be the declared address exactly."""
    return LOGIN_IN_ADDRESS.sub("mongodb://", str(value))


def source_allowed(source: dict, rules: list[dict]) -> bool:
    """Is this Airbyte source (or destination), as Airbyte itself describes it, one the task declares?

    A rule names a connector by Airbyte's id for it, and the settings that
    decide where that connector reads from:

        {"kind": "postgres", "connector": "<definition id>",
         "settings": {"host": "elt-postgres", "port": "5432", "database": "address"},
         "if_set": {"tunnel_method.tunnel_method": "NO_TUNNEL"}}

    Every setting must be exactly the given value. A setting under "if_set"
    may be missing, but if it is there it must be the given value.

    This is the same test as `source_matches` in elt_env/airbyte.py, which the
    grader applies to Airbyte's records afterwards. The environment writes the
    rules (elt_env/airbyte.py, `declared_sources`); tests/test_gateway.py checks
    that the two tests agree.
    """
    configuration = source.get("configuration")
    if not isinstance(configuration, dict):
        return False
    return any(
        source.get("definitionId") == rule["connector"]
        and all(without_login(setting(configuration, path)) == wanted for path, wanted in rule["settings"].items())
        and all(setting(configuration, path) in (None, wanted) for path, wanted in rule.get("if_set", {}).items())
        for rule in rules)


def in_words(rules: list[dict]) -> str:
    """The allowed sources, for the message a refused request gets."""
    return "; ".join(
        rule["kind"] + " (" + (", ".join(f"{path}={value}" for path, value in rule["settings"].items())
                               or "the connector id in config.yaml, no settings") + ")"
        for rule in rules) or "none"


class SharedOrAlone:
    """Requests that make Airbyte read from a source may run together; a request
    that creates or changes a source runs alone. So nothing can be read through
    a source in the moment between its being saved and its being checked."""

    def __init__(self):
        self._changed = threading.Condition()
        self._together = 0
        self._alone = False

    @contextlib.contextmanager
    def together(self):
        with self._changed:
            while self._alone:
                self._changed.wait()
            self._together += 1
        try:
            yield
        finally:
            with self._changed:
                self._together -= 1
                self._changed.notify_all()

    @contextlib.contextmanager
    def alone(self):
        with self._changed:
            while self._alone or self._together:
                self._changed.wait()
            self._alone = True
        try:
            yield
        finally:
            with self._changed:
                self._alone = False
                self._changed.notify_all()


class AirbyteGateway:
    def __init__(self, upstream: str, admin_user: str, admin_password: str, workspace_id: str, bind_host: str,
                 allowed_sources: list[dict] | None = None, allowed_destinations: list[dict] | None = None):
        self.upstream = upstream.rstrip("/")            # where Airbyte really is, as seen from this machine
        self.workspace_id = workspace_id
        # Rules for `source_allowed`, for what Airbyte may read and what it may write. None: nothing at all.
        self.allowed_sources = list(allowed_sources or [])
        self.allowed_destinations = list(allowed_destinations or [])
        self.user = "rollout"
        self.token = secrets.token_hex(16)              # the rollout's throwaway password
        self.events: list[dict] = []
        self._admin = "Basic " + base64.b64encode(f"{admin_user}:{admin_password}".encode()).decode()
        self._expected = "Basic " + base64.b64encode(f"{self.user}:{self.token}".encode()).decode()
        self._owner_of: dict[tuple[str, str], str | None] = {}      # (kind, id) -> workspace id, once looked up
        self._removed: set[tuple[str, str]] = set()     # (kind, id) of what this gateway removed; gone for the rollout
        self._lock = threading.Lock()
        self._sources = SharedOrAlone()
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):      # no access log on stderr; `events` is the record
                pass

            def _handle(self):
                gateway.handle(self)

            do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _handle

        self._server = ThreadingHTTPServer((bind_host, 0), Handler)
        self.host, self.port = self._server.server_address[:2]

    def start(self) -> None:
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self._server.shutdown()

    # ---- asking Airbyte as the admin --------------------------------------

    def _ask(self, method: str, path_and_query: str, body: bytes | None = None, content_type: str | None = None):
        """One request to Airbyte with the admin login. Returns (status, content type, body)."""
        request = urllib.request.Request(self.upstream + path_and_query, data=body, method=method)
        request.add_header("Authorization", self._admin)
        request.add_header("Accept", "application/json")
        if body is not None:
            request.add_header("Content-Type", content_type or "application/json")
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                return response.status, response.headers.get("Content-Type", "application/json"), response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.headers.get("Content-Type", "application/json"), error.read()

    def _owns(self, kind: str, object_id: str) -> bool:
        """Does this object belong to the rollout's workspace? Asked from Airbyte once, then remembered."""
        key = (kind, object_id)
        with self._lock:
            if key in self._removed:
                return False            # Airbyte still answers for what was deleted; the rollout no longer has it
            known = key in self._owner_of
            owner = self._owner_of.get(key)
        if not known:
            status, _, body = self._ask("GET", f"{PUBLIC_API}{kind}/{urllib.parse.quote(object_id, safe='')}")
            owner = None
            if status == 200:
                found = json.loads(body)
                if kind == "jobs":      # a job belongs to whoever owns its connection
                    owner = self.workspace_id if self._owns("connections", str(found.get("connectionId"))) else None
                else:
                    owner = found.get("workspaceId")
            if owner is not None:       # an object that does not exist yet is asked about again later
                with self._lock:
                    self._owner_of[key] = owner
        return owner == self.workspace_id

    def _remove_undeclared(self, kind: str) -> set[str]:
        """Remove every source (or destination) in the rollout's workspace that the task does not declare.
        Returns their ids. `kind` is "sources" or "destinations".

        Called after each request that created or changed one. It reads what
        Airbyte saved, not what the request said, so it does not depend on how
        a request was worded or on which request made the change.
        """
        rules, id_field = ((self.allowed_sources, "sourceId") if kind == "sources"
                           else (self.allowed_destinations, "destinationId"))
        found, offset = [], 0
        while True:
            status, _, body = self._ask(
                "GET", f"{PUBLIC_API}{kind}?workspaceIds={self.workspace_id}&limit=100&offset={offset}")
            if status != 200:
                raise RuntimeError(f"Airbyte answered {status} to a request for the list of {kind}")
            page = json.loads(body).get("data", [])
            found += page
            if len(page) < 100:
                break
            offset += 100
        removed = {one[id_field] for one in found if not source_allowed(one, rules)}
        for object_id in removed:
            self._remove(kind, object_id)
        return removed

    def _remove(self, kind: str, object_id: str) -> None:
        self._ask("DELETE", f"{PUBLIC_API}{kind}/{object_id}")
        with self._lock:
            self._owner_of.pop((kind, object_id), None)
            self._removed.add((kind, object_id))

    def _was_kept(self, kind: str, object_id: str | None) -> bool:
        """After a request that created or changed a source or destination: is it still there?
        If the check itself cannot be made, it is removed."""
        try:
            removed = self._remove_undeclared(kind)
        except Exception:
            if object_id:
                self._remove(kind, object_id)
            return False
        return object_id not in removed if object_id else not removed

    # ---- one request from the rollout --------------------------------------

    def handle(self, request: BaseHTTPRequestHandler) -> None:
        length = int(request.headers.get("Content-Length") or 0)
        body = request.rfile.read(length) if length else None
        url = urllib.parse.urlsplit(request.path)
        method = request.command

        def answer(status: int, content_type: str, payload: bytes, allowed: bool, reason: str = "") -> None:
            event = {"method": method, "path": url.path, "allowed": allowed, "status": status}
            if reason:
                event["reason"] = reason
            self.events.append(event)
            request.send_response(status)
            request.send_header("Content-Type", content_type)
            request.send_header("Content-Length", str(len(payload)))
            request.end_headers()
            request.wfile.write(payload)

        def refuse(detail: str, status: int = 403, reason: str = "") -> None:
            answer(status, "application/json", json.dumps({"message": "Forbidden", "detail": detail}).encode(),
                   False, reason or detail)

        def pass_on(query: str | None = None, new_body: bytes | None = None) -> tuple[int, str, bytes]:
            # The address is put together from the parts that were checked below, never taken from the
            # request: Airbyte's web server would follow a ".." in it to somewhere else.
            query = url.query if query is None else query
            return self._ask(method, PUBLIC_API + "/".join(parts) + ("?" + query if query else ""),
                             body if new_body is None else new_body, request.headers.get("Content-Type"))

        def write_checked(kind: str, object_id: str | None, new_body: bytes | None = None) -> None:
            """Pass on a request that creates or changes a source or destination, then keep it only if the
            task declares it. Nothing else of this rollout's reaches Airbyte's data in between."""
            with self._sources.alone():
                status, content_type, payload = pass_on(new_body=new_body)
                if 200 <= status < 300:
                    if object_id is None:
                        with contextlib.suppress(ValueError, AttributeError):
                            object_id = json.loads(payload).get("sourceId" if kind == "sources" else "destinationId")
                    if not self._was_kept(kind, object_id):
                        if kind == "destinations":
                            return refuse(
                                "This destination is not the task's warehouse, so it was removed. Through this Airbyte "
                                "data can only be loaded into the warehouse in config.yaml, with the connector it names: "
                                + in_words(self.allowed_destinations) + ".", reason=DESTINATION_NOT_DECLARED)
                        return refuse(
                            "This source is not one the task declares, so it was removed. Through this Airbyte a "
                            "source can only read what config.yaml lists, with exactly these settings: "
                            + in_words(self.allowed_sources) + ". Create it again with those settings.",
                            reason=SOURCE_NOT_DECLARED)
                answer(status, content_type, payload, True)

        if not hmac.compare_digest(request.headers.get("Authorization", ""), self._expected):
            return refuse("sign in with the username and password from config.yaml", status=401)
        if url.path.startswith(INTERNAL_API):
            # The internal API: only the addresses that read one job, and only for the rollout's own job.
            address = url.path[len(INTERNAL_API):]
            open_addresses = ", ".join(f"POST {INTERNAL_API}{name}" for name in INTERNAL_JOB_READS)
            if method != "POST" or address not in INTERNAL_JOB_READS:
                return refuse("of Airbyte's internal API only these are available, for this rollout's own jobs: "
                              + open_addresses)
            fields = INTERNAL_JOB_READS[address]
            try:
                asked = json.loads(body or b"{}")
            except ValueError:
                return refuse("the request body is not JSON", status=400)
            # Only the fields the address takes are sent on, each a plain number, so Airbyte cannot
            # read the request differently from how it was checked here.
            wanted = {field: asked[field] for field in fields if isinstance(asked, dict) and field in asked}
            if fields[0] not in wanted or not all(type(value) is int and value >= 0 for value in wanted.values()):
                return refuse("the request must name a job by its number, like " + json.dumps({f: 0 for f in fields}),
                              status=400)
            if not self._owns("jobs", str(wanted[fields[0]])):
                return refuse("not one of this rollout's jobs", status=404)
            return answer(*self._ask("POST", INTERNAL_API + address, json.dumps(wanted).encode()), True)
        if not url.path.startswith(PUBLIC_API):
            return refuse("only Airbyte's API is available: " + PUBLIC_API + " and, for a job's record, " + INTERNAL_API)
        # The public API has addresses of two shapes, <kind> and <kind>/<id>. Anything longer, and anything
        # with a character that no kind and no id has, such as the dots of ".." or a "%", goes no further.
        parts = url.path[len(PUBLIC_API):].removesuffix("/").split("/")
        if not 1 <= len(parts) <= 2 or not all(re.fullmatch(r"[A-Za-z0-9_-]+", part) for part in parts):
            return refuse(f"no such address: Airbyte's public API has only {PUBLIC_API}<kind> and {PUBLIC_API}<kind>/<id>, "
                          "for example " + PUBLIC_API + "connections", status=404)
        kind = parts[0]

        if kind == "health" and len(parts) == 1:
            return answer(*pass_on(), True)

        if kind == "workspaces":
            if method != "GET":
                return refuse("workspaces cannot be created, changed or deleted")
            if len(parts) > 1:
                if parts[1] != self.workspace_id:
                    return refuse("not this rollout's workspace")
                return answer(*pass_on(), True)
            status, content_type, payload = pass_on()
            if status == 200:           # the list holds every workspace; keep only this rollout's
                listing = json.loads(payload)
                listing["data"] = [w for w in listing.get("data", []) if w.get("workspaceId") == self.workspace_id]
                payload = json.dumps(listing).encode()
            return answer(status, content_type, payload, True)

        if kind == "streams" and len(parts) == 1:           # the tables a source offers; Airbyte reads from the source to answer
            asked = urllib.parse.parse_qs(url.query)
            if method != "GET" or not all(self._owns("sources", s) for s in asked.get("sourceId", [""])) \
                    or not all(self._owns("destinations", d) for d in asked.get("destinationId", [])):
                return refuse("not this rollout's source or destination")
            with self._sources.together():
                return answer(*pass_on(), True)

        if kind not in OWNED_KINDS:
            return refuse("not available through this gateway")

        if len(parts) > 1:              # one object: only if it is this rollout's
            if not self._owns(kind, parts[1]):
                return refuse(f"not one of this rollout's {kind}", status=404)
            if kind in ("sources", "destinations") and method in ("PUT", "PATCH", "POST"):
                return write_checked(kind, parts[1])
            if method == "GET":
                return answer(*pass_on(), True)
            with self._sources.together():      # changing a connection can make Airbyte read from its source
                return answer(*pass_on(), True)

        if method == "GET":             # a list: of this rollout's workspace, whatever was asked for
            query = [(k, v) for k, v in urllib.parse.parse_qsl(url.query) if k != "workspaceIds"]
            query.append(("workspaceIds", self.workspace_id))
            return answer(*pass_on(urllib.parse.urlencode(query)), True)

        if method == "POST":            # creating something
            try:
                wanted = json.loads(body or b"{}")
            except ValueError:
                return refuse("the request body is not JSON", status=400)
            if kind in ("sources", "destinations"):
                if wanted.setdefault("workspaceId", self.workspace_id) != self.workspace_id:
                    return refuse("sources and destinations can only be created in this rollout's workspace")
                return write_checked(kind, None, new_body=json.dumps(wanted).encode())
            elif kind == "connections":
                if not (self._owns("sources", str(wanted.get("sourceId")))
                        and self._owns("destinations", str(wanted.get("destinationId")))):
                    return refuse("a connection can only join this rollout's own source and destination")
            elif kind == "jobs":
                if not self._owns("connections", str(wanted.get("connectionId"))):
                    return refuse("a sync can only be started for this rollout's own connections")
            with self._sources.together():      # creating a connection or starting a sync reads from a source
                return answer(*pass_on(new_body=json.dumps(wanted).encode()), True)

        return refuse("not available through this gateway")
