#!/usr/bin/env python3
"""Runs ON the VM. Prints one line: a fingerprint of what a task's sources hold right now.

    source_fingerprint.py <task>                fails (exit 3) if the sources are not as they were loaded
    source_fingerprint.py <task> --as-loaded    records them; start_sources.sh does this after loading

Every rollout of every task reads the same source databases, and they are not
wiped between rollouts. A rollout can only read them (source_login.sh,
mongo_login.sh, read_only_proxy.py). This is the backstop behind that: if
anything in them differs from what was loaded, something got around it, and

  - a changed table would make every later content check compare with the wrong data;
  - an added file or collection could pass something from one rollout to another.

So it covers the task's Postgres tables (a hash over every row), and in MongoDB
and the S3 stand-in not only the task's data but all there is: every object in
every bucket, and every collection of every database. The environment asks when
a group of rollouts starts and when each rollout is graded; on a difference no
rollout is started or graded.

Not covered: flat files on Google Drive, which a rollout cannot change, and the
tables behind the benchmark's REST API, whose server a rollout cannot reach.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import botocore.session
import yaml

HERE = Path(__file__).resolve().parent
BENCH_DIR = Path.home() / "ELT-Bench"
RECORDS = Path.home() / "sources_as_loaded"         # one file per task, and one for what all tasks share
S3_ON_THIS_MACHINE = "http://localhost:4566"        # ELT-Bench elt-docker/docker-compose.yml


def run(command: list[str]) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True, timeout=600).stdout.strip()


def digest(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def task_config(task: str) -> dict:
    """The benchmark's own copy of the task's config.yaml, not a rollout's. It has one per warehouse
    (elt-bench/<warehouse>/<task>/); what they say about the sources is the same, so any will do."""
    copies = sorted((BENCH_DIR / "elt-bench").glob(f"*/{task}/config.yaml"))
    if not copies:
        sys.exit(f"the benchmark has no task called {task}")
    return yaml.safe_load(copies[0].read_text())


def declared_in_shared(config: dict) -> list[str]:
    """What the task itself needs in S3 and MongoDB, named as in the lines below. (The S3 stand-in
    forgets its files when the VM restarts, so another task's loading can record a state without them.)"""
    files = [item["path"].removeprefix("s3://") for item in config.get("aws_s3", {}).get("data", [])]
    mongodb = config.get("mongodb", {}).get("config", {})
    return files + [f"{mongodb['database']}.{table}" for table in mongodb.get("tables", [])]


def postgres_tables(config: dict) -> list[str]:
    """One line per table of the task: its row count and a hash over all rows, whatever order they are stored in.
    And one for what is stored in the database outside any table.

    The hash is the sum of the rows' own hashes, each half by itself. Putting them in order and hashing
    the list would need all of them in memory at once, and Postgres stops at 1 GB, which the two
    largest tasks pass."""
    postgres = config.get("postgres", {}).get("config")
    if not postgres:
        return []
    def ask(query: str) -> str:     # through the container's local socket: the admin cannot sign in over the network
        return run(["docker", "exec", "elt-postgres", "psql", "-X", "-U", "postgres", "-d", postgres["database"], "-At", "-c", query])

    lines = []
    for table in sorted(postgres["tables"]):
        halves = [f"coalesce(sum(('x' || substr(hash, {start}, 16))::bit(64)::bigint::numeric), 0)" for start in (1, 17)]
        lines.append(f"{table}=" + ask(f"select concat_ws(':', count(*), {', '.join(halves)}) from "
                                       f'(select md5(t::text) as hash from "{postgres["schema"]}"."{table}" t) as rows'))
    return lines + ["large objects=" + ask("select count(*) from pg_largeobject_metadata")]


def s3_objects() -> list[str]:
    """One line per bucket and per object in it: its name, content hash and size."""
    s3 = botocore.session.get_session().create_client(
        "s3", endpoint_url=S3_ON_THIS_MACHINE, region_name="us-west-2", aws_access_key_id="test", aws_secret_access_key="test")
    lines = []
    for bucket in sorted(b["Name"] for b in s3.list_buckets()["Buckets"]):
        lines.append(bucket)
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
            lines += [f"{bucket}/{item['Key']}={item['ETag']}:{item['Size']}" for item in page.get("Contents", [])]
    return lines


def mongodb_collections() -> list[str]:
    """One line per collection of every database: MongoDB's own hash of its content."""
    script = """admin.adminCommand({listDatabases: 1, nameOnly: true}).databases.map(d => d.name).sort()
        .filter(name => !["admin", "config", "local"].includes(name)).forEach(name =>
            Object.entries(admin.getSiblingDB(name).runCommand({dbHash: 1}).collections).sort()
                .forEach(([collection, hash]) => print(name + "." + collection + "=" + hash)));"""
    return run(["bash", str(HERE / "mongo_login.sh"), "admin", script]).splitlines()


def main() -> None:
    task = sys.argv[1]
    config = task_config(task)
    now = {task: postgres_tables(config), "shared": s3_objects() + mongodb_collections()}
    tables = sum(not line.startswith("large objects=") for line in now[task])
    there = {line.split("=")[0] for line in now["shared"]}
    missing = [name for name in declared_in_shared(config) if name not in there]
    if missing:
        print(f"{task} is not loaded ({', '.join(missing)} missing): run start_sources.sh {task}", file=sys.stderr)
        sys.exit(3)
    RECORDS.mkdir(mode=0o700, exist_ok=True)
    if sys.argv[2:] == ["--as-loaded"]:
        for name, lines in now.items():
            (RECORDS / f"{name}.json").write_text(json.dumps(lines, indent=0) + "\n")
        print(f"recorded {tables} Postgres tables of {task}, and {len(now['shared'])} buckets, files and collections")
        return

    for name, lines in now.items():
        record = RECORDS / f"{name}.json"
        if not record.is_file():
            print(f"there is no record of what was loaded for {name}: run start_sources.sh {task}", file=sys.stderr)
            sys.exit(3)
        loaded = json.loads(record.read_text())
        different = sorted(set(lines) ^ set(loaded))
        if different:
            named = ", ".join(sorted({line.split("=")[0] for line in different})[:8])
            print(f"the sources are not as they were loaded ({named}): run start_sources.sh {task}", file=sys.stderr)
            sys.exit(3)
    print(f"{digest(now[task] + now['shared'])} ({tables} tables, {len(now['shared'])} shared)")


if __name__ == "__main__":
    main()
