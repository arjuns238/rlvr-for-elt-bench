#!/usr/bin/env python3
"""Runs ON the VM. Makes the benchmark's API connector available in one Airbyte workspace.

    publish_api_connector.py <workspace id> <destination>      prints the connector's definition id

Most ELT-Bench tasks have tables behind a small REST API. The benchmark reads
them with a connector of its own, which its setup publishes into Airbyte. A
connector published this way belongs to one workspace. Here every rollout has
a workspace of its own, so the connector is published again into each one
that needs it (the environment asks for that when it sets a rollout up), and
the rollout's config.yaml is given that workspace's definition id.

The benchmark keeps one version of the connector per warehouse, and they
differ: setup/elt_snowflake.yaml published as "Elt Snowflake", and likewise
elt_databricks.yaml and elt_redshift.yaml (ELT-Bench README, "Other
destinations can use ..."). `<destination>` is the benchmark's name for the
warehouse and picks the version.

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


def connector_of(destination: str, bench_dir: Path = BENCH_DIR) -> tuple[Path, str]:
    """The benchmark's API connector for a warehouse: its file, and the name its setup publishes it under."""
    if not destination.isalpha():
        raise SystemExit(f"not a warehouse name: {destination!r}")
    manifest = bench_dir / "setup" / f"elt_{destination}.yaml"
    if not manifest.is_file():
        raise SystemExit(f"the benchmark has no API connector for {destination!r}: {manifest} not found")
    return manifest, f"Elt {destination.capitalize()}"


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: publish_api_connector.py <workspace id> <destination>")
    workspace_id = sys.argv[1]
    manifest_file, connector_name = connector_of(sys.argv[2])
    spec = importlib.util.spec_from_file_location("benchmark_setup_airbyte", BENCH_DIR / "setup" / "setup_airbyte.py")
    setup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup)

    manifest = yaml.safe_load(manifest_file.read_text())
    username, password = setup.local_credentials()
    api = setup.Airbyte(AIRBYTE_ON_THIS_MACHINE, username, password)
    with contextlib.redirect_stdout(io.StringIO()):     # the benchmark's function prints progress lines
        _, definition_id = setup.provision(api, manifest, connector_name, workspace_id)
    print(definition_id)


if __name__ == "__main__":
    main()
