"""Runs ON the VM, inside rollout_guard.py: a rollout may read the S3 source and not write to it.

All rollouts read the same S3 stand-in. It has no logins to speak of, so whoever
reaches it can also write, and what one rollout left there another could find.
A rollout reaches it only through its own web proxy, which is the benchmark's
(agents/common/network_proxy.py). This adds one rule to that proxy: to the S3
source's address, only requests that read are passed on.

Airbyte does not go through a rollout's proxy, so loading is not affected.
"""

from __future__ import annotations

from urllib.parse import urlsplit

from agents.common import network_proxy

READING = ("GET", "HEAD")       # what S3 answers with data. CONNECT is not among them: what goes through a tunnel cannot be seen


def s3_endpoint(config: dict) -> tuple[str, int] | None:
    """Where the task's S3 source is, from its config.yaml; None if it has none."""
    address = config.get("aws_s3", {}).get("AWS_ENDPOINT_URL")
    if not address:
        return None
    parts = urlsplit(str(address))
    return parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)


class _ReadOnly(network_proxy._Handler):
    def _dispatch(self):
        if self.command not in READING:
            try:
                host, port, _ = self._target()
            except (ValueError, UnicodeError):
                return super()._dispatch()          # refused there as malformed
            if (host, port) == self.proxy.read_only_endpoint:
                self.proxy._event(host, port, self.command, False, "read_only")
                self.send_error(403)
                return None
        return super()._dispatch()


def let_only_read(proxy: network_proxy.RestrictedProxy, endpoint: tuple[str, int] | None) -> None:
    """From now on `proxy` passes only reading requests on to `endpoint`. Call it before the proxy answers anybody."""
    proxy.read_only_endpoint = endpoint
    proxy._server.RequestHandlerClass = _ReadOnly
