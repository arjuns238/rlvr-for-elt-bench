"""Check that the service login ELT_HARNESS can sign in to Snowflake with its key.

Prints three things that help when the sign-in fails:
  - the version of the Snowflake connector being used
  - the fingerprint of the public key that matches the local private key.
    In Snowflake, `desc user ELT_HARNESS;` shows the fingerprint it has on file
    as RSA_PUBLIC_KEY_FP; the two must be identical.
  - the result of the sign-in, or the error

A fingerprint is a short hash of the public key. It is not a secret.
Changes nothing in Snowflake.

Usage:
    uv run --with snowflake-connector-python python scripts/snowflake/check_harness_login.py --account <account identifier>
"""

from __future__ import annotations

import argparse
import base64
import hashlib
from pathlib import Path

import snowflake.connector
from cryptography.hazmat.primitives import serialization

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS_KEY_FILE = REPO_ROOT / "snowflake_harness_key.p8"


def public_key_fingerprint() -> str:
    private_key = serialization.load_pem_private_key(HARNESS_KEY_FILE.read_bytes(), password=None)
    public_der = private_key.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    return "SHA256:" + base64.b64encode(hashlib.sha256(public_der).digest()).decode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--account", required=True, help="account identifier, e.g. MYORG-MYACCOUNT")
    args = parser.parse_args()

    print("connector version:", snowflake.connector.__version__)
    print("local key fingerprint:", public_key_fingerprint())
    try:
        with snowflake.connector.connect(
            account=args.account, user="ELT_HARNESS", role="ELT_HARNESS_ROLE",
            private_key_file=str(HARNESS_KEY_FILE),
        ) as connection:
            row = connection.cursor().execute(
                "select current_user(), current_role(), current_account()").fetchone()
            print("signed in:", row)
            # How each login is set up. A service login should have no password.
            for user in ("ELT_HARNESS", "AIRBYTE_USER"):
                try:
                    properties = {r[0]: r[1] for r in connection.cursor().execute(f"desc user {user}")}
                    shown = {k: properties.get(k) for k in ("TYPE", "HAS_PASSWORD", "HAS_RSA_PUBLIC_KEY", "DEFAULT_ROLE")}
                    print(f"{user}: {shown}")
                except Exception as error:
                    print(f"{user}: could not describe ({type(error).__name__}: {error})")
            # What could cost money or is left over: warehouses (billed only while STARTED) and databases.
            cursor = connection.cursor().execute("show warehouses")
            names = [d[0] for d in cursor.description]
            for row in cursor.fetchall():
                record = dict(zip(names, row))
                print(f"warehouse {record['name']}: {record['state']}, size {record['size']}, "
                      f"auto-suspend after {record['auto_suspend']} s")
            cursor = connection.cursor().execute("show databases")
            names = [d[0] for d in cursor.description]
            print("databases:", [dict(zip(names, row))["name"] for row in cursor.fetchall()])
    except Exception as error:
        print(f"sign-in FAILED: {type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
