#!/usr/bin/env python3
"""Runs ON the VM, one process per rollout, for as long as the rollout lives.
It decides what the rollout's container can reach.

    rollout_guard.py <run name> <destination>          e.g.  rollout_guard.py human_resources-1a2b3c4d snowflake

Two things happen here.

1. Airbyte. The rollout is not given Airbyte's address or its admin login. A
   gateway (airbyte_gateway.py) is started for this rollout and written into
   the rollout's config.yaml in their place. Through it the rollout can work
   in its own Airbyte workspace and nowhere else.

2. The internet. The benchmark's own guard (ELT-Bench
   agents/common/network_guard.py, unchanged) closes the container's access to
   everything that is not on an allowed list:
     - it starts a small proxy on the VM that passes web traffic only to listed
       hosts, and gives the container that proxy
     - inside the container's own network it blocks every other connection,
       except the task's database sources, which do not speak HTTP
   The list is built from the rollout's config.yaml before the container
   exists: the warehouse's own addresses (for Snowflake, asked from the account
   with the rollout's login), the Airbyte gateway, the task's sources and the
   hosts of its flat files. Nothing else: no package indexes, no code hosting.

How start_agent_container.sh uses it:
  1. starts this in the background, then waits for guard/ready.json, which
     holds the settings the container has to be started with
  2. starts the container with those settings
  3. this process sees the container, installs the rules, and writes
     guard/enforced; the script waits for that before handing the container over
  4. remove_rollout.sh stops this process when the rollout is over

guard/network_policy.json is rewritten every few seconds with the allowed list
and every connection the proxy allowed or refused; guard/airbyte_requests.json
with every request the Airbyte gateway allowed or refused. The environment
keeps a copy of both with the rollout's records.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

BENCH_DIR = Path.home() / "ELT-Bench"
NETWORK = "elt-docker_elt_network"      # the Docker network of the task's sources, which the container joins
AIRBYTE_ON_THIS_MACHINE = "http://localhost:8000"

sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agents.common.network_guard import ContainerNetworkGuard  # noqa: E402
from agents.common.network_policy import build_network_policy  # noqa: E402
from airbyte_gateway import AirbyteGateway  # noqa: E402
from read_only_proxy import let_only_read, s3_endpoint  # noqa: E402

# The benchmark's policy builder always adds the address of the model API its
# own runner calls. A rollout here does not call a model from inside the
# container, so that entry is taken out again.
MODEL_API = ("api.anthropic.com", 443)


def bridge_address() -> str:
    """The VM's own address on the containers' network: where containers can reach services on the VM."""
    described = json.loads(subprocess.run(["docker", "network", "inspect", NETWORK],
                                          check=True, capture_output=True, text=True).stdout)[0]
    return next(item["Gateway"] for item in described["IPAM"]["Config"] if "." in item.get("Gateway", ""))


def main() -> None:
    run, destination = sys.argv[1], sys.argv[2]
    run_dir = Path.home() / "rollouts" / run
    guard_dir = run_dir / "guard"
    guard_dir.mkdir(parents=True, exist_ok=True)
    (guard_dir / "pid").write_text(str(os.getpid()))
    container = f"agent-{run}"
    config_path = run_dir / "workspace" / "config.yaml"

    def fail(message: str) -> None:
        (guard_dir / "failed").write_text(message + "\n")
        raise SystemExit(message)

    try:
        # 1. The Airbyte gateway: replace Airbyte's address and admin login in the rollout's config.
        config = yaml.safe_load(config_path.read_text())
        airbyte = config["Airbyte"]["config"]
        # The sources this rollout may have in Airbyte. The environment sent the list and
        # start_agent_container.sh saved it here, outside the workspace, before the container
        # existed. It is read once. Without it the gateway keeps no source at all.
        allowed_file = guard_dir / "allowed_sources.json"
        allowed_sources = json.loads(allowed_file.read_text()) if allowed_file.is_file() else []
        # What Airbyte may write to: the warehouse, through the connector the benchmark names for it.
        allowed_destinations = [{"kind": destination, "connector": airbyte[f"{destination}_definition_id"], "settings": {}}]
        gateway = AirbyteGateway(AIRBYTE_ON_THIS_MACHINE, airbyte["username"], airbyte["password"],
                                 airbyte["workspace_id"], bind_host=bridge_address(),
                                 allowed_sources=allowed_sources, allowed_destinations=allowed_destinations)
        gateway.start()
        airbyte["server_url"] = f"http://{gateway.host}:{gateway.port}/api/public/v1/"
        airbyte["username"], airbyte["password"] = gateway.user, gateway.token
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))

        # 2. The allowed list and the proxy.
        policy = build_network_policy(config_path, destination, runner="claude", model="claude", environ={})
        policy.http_endpoints = [endpoint for endpoint in policy.http_endpoints if tuple(endpoint) != MODEL_API]
        guard = ContainerNetworkGuard(policy, NETWORK, guard_dir / "network_policy.json")
        guard.start()               # answers nobody until the container's address is known (guard.install)
        let_only_read(guard.proxy, s3_endpoint(config))
    except Exception as error:      # the benchmark's errors are written not to include credentials
        fail(f"could not set up the gateway, the allowed list or the proxy: {type(error).__name__}: {error}")

    # Set when remove_rollout.sh asks this process to stop. An event, not a flag checked
    # between sleeps: the removal script deletes the rollout's folder once this process is
    # gone, and a late last write here would put the folder back.
    stopping = threading.Event()

    def stop(*_):
        stopping.set()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def save_records() -> None:
        guard.save_audit()
        (guard_dir / "airbyte_requests.json").write_text(json.dumps(
            {"workspace": gateway.workspace_id, "requests": gateway.events[-2000:]}, indent=1))

    try:
        (guard_dir / "ready.json").write_text(json.dumps(
            {"environment": guard.environment, "docker_arguments": guard.docker_security_args}))

        # Wait for start_agent_container.sh to start the container, then lock it down.
        deadline = time.monotonic() + 180
        while not stopping.is_set():
            running = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", container],
                                     capture_output=True, text=True).stdout.strip()
            if running == "true":
                break
            if time.monotonic() > deadline:
                fail("the container did not appear within 180 s")
            time.sleep(0.5)
        if not stopping.is_set():
            try:
                guard.install(container)
            except Exception as error:
                fail(f"could not install the rules in the container: {type(error).__name__}: {error}")
            (guard_dir / "enforced").write_text("ok\n")

        while not stopping.wait(5):         # every 5 s, and at once when asked to stop
            save_records()
    finally:
        save_records()
        gateway.stop()
        guard.close()


if __name__ == "__main__":
    main()
