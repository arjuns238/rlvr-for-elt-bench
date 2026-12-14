"""Runs ON the VM, inside rollout_guard.py: a gateway between one rollout and Airbyte.

Airbyte has one login, its admin, which can see and change everything on the
instance. The benchmark hands that login to the agent. With several rollouts
sharing one Airbyte, a rollout holding it could trigger or delete a sibling's
syncs, or create a workspace nobody is watching and load files through it.

So a rollout is not given Airbyte's address or login. It is given this gateway:
an address and a throwaway password that exist only for that rollout. The
gateway adds the real admin login and passes a request on only if it concerns
the rollout's own workspace:

    lists                      are answered for the rollout's workspace only
    creating a source or       allowed in the rollout's workspace only
      destination
    creating a connection      allowed between the rollout's own source and destination
    starting or stopping       allowed for the rollout's own connections
      a sync
    reading, changing or       allowed for objects that belong to the rollout's workspace
      deleting one object
    workspaces                 the rollout can read its own; it cannot create or delete any
    anything else              refused, including Airbyte's internal API

Every request is recorded (method, path, allowed or refused), never its body.
"""

from __future__ import annotations

import base64
import hmac
import json
import secrets
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PUBLIC_API = "/api/public/v1/"
# The kinds of object the public API has, and for each the field that says whose it is.
OWNED_KINDS = ("sources", "destinations", "connections", "jobs")


class AirbyteGateway:
    def __init__(self, upstream: str, admin_user: str, admin_password: str, workspace_id: str, bind_host: str):
        self.upstream = upstream.rstrip("/")            # where Airbyte really is, as seen from this machine
        self.workspace_id = workspace_id
        self.user = "rollout"
        self.token = secrets.token_hex(16)              # the rollout's throwaway password
        self.events: list[dict] = []
        self._admin = "Basic " + base64.b64encode(f"{admin_user}:{admin_password}".encode()).decode()
        self._expected = "Basic " + base64.b64encode(f"{self.user}:{self.token}".encode()).decode()
        self._owner_of: dict[tuple[str, str], str | None] = {}      # (kind, id) -> workspace id, once looked up
        self._lock = threading.Lock()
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

    # ---- one request from the rollout --------------------------------------

    def handle(self, request: BaseHTTPRequestHandler) -> None:
        length = int(request.headers.get("Content-Length") or 0)
        body = request.rfile.read(length) if length else None
        url = urllib.parse.urlsplit(request.path)

        def answer(status: int, content_type: str, payload: bytes, allowed: bool) -> None:
            self.events.append({"method": request.command, "path": url.path, "allowed": allowed, "status": status})
            request.send_response(status)
            request.send_header("Content-Type", content_type)
            request.send_header("Content-Length", str(len(payload)))
            request.end_headers()
            request.wfile.write(payload)

        def refuse(reason: str, status: int = 403) -> None:
            answer(status, "application/json", json.dumps({"message": "Forbidden", "detail": reason}).encode(), False)

        def pass_on(query: str | None = None, new_body: bytes | None = None) -> tuple[int, bytes]:
            query = url.query if query is None else query
            status, content_type, payload = self._ask(
                request.command, url.path + ("?" + query if query else ""),
                body if new_body is None else new_body, request.headers.get("Content-Type"))
            return status, content_type, payload

        if not hmac.compare_digest(request.headers.get("Authorization", ""), self._expected):
            return refuse("sign in with the username and password from config.yaml", status=401)
        if not url.path.startswith(PUBLIC_API):
            return refuse("only Airbyte's public API is available")
        parts = [part for part in url.path[len(PUBLIC_API):].split("/") if part]
        kind = parts[0] if parts else "health"
        method = request.command

        if kind == "health":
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

        if kind == "streams":           # the tables a source offers
            asked = urllib.parse.parse_qs(url.query)
            if method != "GET" or not all(self._owns("sources", s) for s in asked.get("sourceId", [""])) \
                    or not all(self._owns("destinations", d) for d in asked.get("destinationId", [])):
                return refuse("not this rollout's source or destination")
            return answer(*pass_on(), True)

        if kind not in OWNED_KINDS:
            return refuse("not available through this gateway")

        if len(parts) > 1:              # one object: only if it is this rollout's
            if not self._owns(kind, parts[1]):
                return refuse(f"not one of this rollout's {kind}", status=404)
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
            elif kind == "connections":
                if not (self._owns("sources", str(wanted.get("sourceId")))
                        and self._owns("destinations", str(wanted.get("destinationId")))):
                    return refuse("a connection can only join this rollout's own source and destination")
            elif kind == "jobs":
                if not self._owns("connections", str(wanted.get("connectionId"))):
                    return refuse("a sync can only be started for this rollout's own connections")
            return answer(*pass_on(new_body=json.dumps(wanted).encode()), True)

        return refuse("not available through this gateway")
