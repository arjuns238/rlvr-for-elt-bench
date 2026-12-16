#!/usr/bin/env python3
"""Runs ON the VM. Prints one line: a fingerprint of a task's source data as it is right now.

    source_fingerprint.py <task>

Every rollout of a task reads the same source databases. In Postgres a rollout
can only read (source_login.sh); MongoDB and the S3 stand-in have no such
login, so there it could also write. If a rollout changed a source, the
content check of every rollout after it would compare against the wrong data.
The environment takes this fingerprint when a rollout starts and again when it
is graded; if the two differ, the rollout is not graded.

Covered: the task's Postgres tables (a hash over every row), its files on the
S3 stand-in (their content hash) and its MongoDB database (MongoDB's own hash
of every collection). Not covered: flat files on Google Drive, which a rollout
cannot change, and the tables behind the benchmark's REST API, whose server a
rollout's container cannot reach (only Airbyte reads from it).

The task's sources are read from the benchmark's own copy of the task's
config.yaml, not from a rollout's.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import yaml

BENCH_DIR = Path.home() / "ELT-Bench"
# Where the S3 stand-in is reachable from the VM itself (ELT-Bench elt-docker/docker-compose.yml).
S3_ON_THIS_MACHINE = "http://localhost:4566"
# The AWS command line tool is installed next to this Python (the benchmark's requirements bring it).
AWS = str(Path(sys.executable).parent / "aws")


def run(command: list[str], environment: dict[str, str]) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True,
                          env={**os.environ, **environment}, timeout=120).stdout.strip()


def main() -> None:
    task = sys.argv[1]
    config = yaml.safe_load((BENCH_DIR / "inputs" / task / "config.yaml").read_text())
    parts: list[str] = []

    postgres = config.get("postgres", {}).get("config")
    if postgres:
        for table in sorted(postgres["tables"]):
            # One hash over all rows, whatever order they are stored in.
            query = (f"select count(*) || ':' || coalesce(md5(string_agg(md5(t::text), '' order by md5(t::text))), '') "
                     f'from "{postgres["schema"]}"."{table}" t')
            # Through the container's local socket: the admin cannot sign in over the network.
            answer = run(["docker", "exec", "elt-postgres", "psql", "-X", "-U", "postgres", "-d", postgres["database"],
                          "-At", "-c", query], {})
            parts.append(f"postgres/{table}={answer}")

    s3 = config.get("aws_s3")
    if s3:
        environment = {"AWS_ACCESS_KEY_ID": str(s3["AWS_ACCESS_KEY_ID"]),
                       "AWS_SECRET_ACCESS_KEY": str(s3["AWS_SECRET_ACCESS_KEY"]),
                       "AWS_DEFAULT_REGION": str(s3["AWS_DEFAULT_REGION"])}
        for item in sorted(s3["data"], key=lambda entry: entry["path"]):
            bucket, _, key = item["path"].removeprefix("s3://").partition("/")
            answer = run([AWS, "--endpoint-url", S3_ON_THIS_MACHINE, "s3api", "head-object", "--bucket", bucket,
                          "--key", key, "--query", "[ETag, ContentLength]", "--output", "text"], environment)
            parts.append(f"s3/{item['path']}={answer}")

    mongodb = config.get("mongodb", {}).get("config")
    if mongodb:
        script = f"print(db.getSiblingDB({mongodb['database']!r}).runCommand({{dbHash: 1}}).md5)"
        answer = run(["docker", "exec", "elt-mongodb", "mongosh", "--quiet", "--eval", script], {})
        parts.append(f"mongodb/{mongodb['database']}={answer}")

    fingerprint = hashlib.sha256("\n".join(parts).encode()).hexdigest()
    print(f"{fingerprint} ({len(parts)} sources)")


if __name__ == "__main__":
    main()
