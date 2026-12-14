#!/usr/bin/env python3
"""Runs ON the VM. Makes the benchmark's API connector available in one Airbyte workspace.

    publish_api_connector.py <workspace id>        prints the connector's definition id

Most ELT-Bench tasks have tables behind a small REST API. The benchmark reads
them with a connector of its own (ELT-Bench setup/elt_snowflake.yaml), which
its setup publishes into Airbyte. A connector published this way belongs to
one workspace. Here every rollout has a workspace of its own, so the connector
is published again into each one that needs it (the environment asks for that
when it sets a rollout up), and the rollout's config.yaml is given that
workspace's definition id.

The publishing itself is the benchmark's own code, unchanged: `provision` in
ELT-Bench setup/setup_airbyte.py, called with the workspace to publish into.
It talks to Airbyte with the admin login, read from the cluster on this VM.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import yaml

BENCH_DIR = Path.home() / "ELT-Bench"
AIRBYTE_ON_THIS_MACHINE = "http://localhost:8000"
CONNECTOR_NAME = "Elt Snowflake"        # the name the benchmark's setup gives it


def main() -> None:
    workspace_id = sys.argv[1]
    spec = importlib.util.spec_from_file_location("benchmark_setup_airbyte", BENCH_DIR / "setup" / "setup_airbyte.py")
    setup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup)

    manifest = yaml.safe_load((BENCH_DIR / "setup" / "elt_snowflake.yaml").read_text())
    username, password = setup.local_credentials()
    api = setup.Airbyte(AIRBYTE_ON_THIS_MACHINE, username, password)
    with contextlib.redirect_stdout(io.StringIO()):     # the benchmark's function prints progress lines
        _, definition_id = setup.provision(api, manifest, CONNECTOR_NAME, workspace_id)
    print(definition_id)


if __name__ == "__main__":
    main()
