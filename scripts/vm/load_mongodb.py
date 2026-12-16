#!/usr/bin/env python3
"""Runs ON the VM, from start_sources.sh. Runs the benchmark's MongoDB loader, signed in.

    load_mongodb.py <the benchmark's mongo.py> --path <its setup folder>

The benchmark's MongoDB has no logins, so its loader does not sign in. Here it
has (mongo_login.sh). The loader's file is run as it is; only the function it
opens its connection with is given the admin's login. The password is read
from the container and stays in this process.
"""

from __future__ import annotations

import functools
import runpy
import subprocess
import sys

import pymongo

password = subprocess.run(["docker", "exec", "elt-mongodb", "cat", "/data/configdb/admin-password"],
                          check=True, capture_output=True, text=True).stdout.strip()
pymongo.MongoClient = functools.partial(pymongo.MongoClient, username="admin", password=password, authSource="admin")
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
