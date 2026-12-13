"""Step 2 of the Snowflake setup. Runs on the laptop, after the SQL printed by
scripts/snowflake/bootstrap.sh has been run once in Snowflake's web page.

Signs in as the service login ELT_HARNESS with its private key. Nobody's personal
login or password is used, and no password is typed anywhere.

What it does:

  1. Creates what the agent needs (nothing is replaced if it already exists):
       AIRBYTE_ROLE, AIRBYTE_USER   the login the agent and Airbyte use; same
                                    names as the benchmark's own setup.sql
       AIRBYTE_WAREHOUSE            extra-small, suspends after 60 idle seconds
  2. Sets a fresh random password on AIRBYTE_USER. The benchmark's task files
     and Airbyte's Snowflake destination sign in with a password, so the agent's
     login needs one.
  3. Writes snowflake_credential.json in the repository root (git-ignored,
     readable only by you): the account, the agent's password, and where the
     harness key is.
  4. Signs in as AIRBYTE_USER with that password to confirm it works, and
     checks that the harness may create and drop a database.

Safe to run again: every run replaces the agent's password and rewrites the file.

Note on isolation: every rollout would share AIRBYTE_ROLE, so two rollouts running
at the same time could read each other's databases. That is fine for one hand run
and has to change before rollouts run in parallel. The harness is allowed to
create roles and users so that it can later make one per rollout.

Usage:
    uv run --with snowflake-connector-python python scripts/snowflake/setup_account.py --account <account identifier>
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import string
from pathlib import Path

import snowflake.connector

REPO_ROOT = Path(__file__).resolve().parents[2]
CREDENTIAL_FILE = REPO_ROOT / "snowflake_credential.json"
HARNESS_KEY_FILE = REPO_ROOT / "snowflake_harness_key.p8"

WAREHOUSE = "AIRBYTE_WAREHOUSE"
AGENT = {"user": "AIRBYTE_USER", "role": "AIRBYTE_ROLE"}
HARNESS = {"user": "ELT_HARNESS", "role": "ELT_HARNESS_ROLE"}

# Run in this order, as ELT_HARNESS_ROLE. None of these statements contains a password.
SETUP_STATEMENTS = [
    f"create role if not exists {AGENT['role']}",
    # The harness can read whatever the agent's role owns (needed for grading).
    f"grant role {AGENT['role']} to role {HARNESS['role']}",
    # Warehouse: the compute that runs queries, billed per second while awake.
    f"create warehouse if not exists {WAREHOUSE} warehouse_size = xsmall "
    "warehouse_type = standard auto_suspend = 60 auto_resume = true initially_suspended = true",
    f"grant usage on warehouse {WAREHOUSE} to role {AGENT['role']}",
    f"create user if not exists {AGENT['user']} "
    f"default_role = {AGENT['role']} default_warehouse = {WAREHOUSE}",
    f"grant role {AGENT['role']} to user {AGENT['user']}",
]


def new_password(length: int = 32) -> str:
    """A random password of letters and digits.

    Snowflake's built-in rule asks for 14+ characters with an upper-case letter,
    a lower-case letter and a digit. Letters and digits only, so the value needs
    no escaping in SQL, YAML or Terraform files.
    """
    alphabet = string.ascii_letters + string.digits
    while True:
        password = "".join(secrets.choice(alphabet) for _ in range(length))
        if (any(c.islower() for c in password) and any(c.isupper() for c in password)
                and any(c.isdigit() for c in password)):
            return password


def connect_as_harness(account: str, **extra):
    return snowflake.connector.connect(
        account=account, user=HARNESS["user"], role=HARNESS["role"],
        private_key_file=str(HARNESS_KEY_FILE), **extra)


def write_credentials(account: str, agent_password: str) -> None:
    content = {
        "account": account,
        "warehouse": WAREHOUSE,
        "agent": {**AGENT, "password": agent_password},
        "harness": {**HARNESS, "private_key_file": HARNESS_KEY_FILE.name},
    }
    # Created readable and writable by the owner only.
    descriptor = os.open(CREDENTIAL_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w") as handle:
        json.dump(content, handle, indent=2)
        handle.write("\n")
    os.chmod(CREDENTIAL_FILE, 0o600)


def check(label: str, action) -> bool:
    """Run one check and report the outcome in plain words. Never echoes a secret."""
    try:
        print(f"  ok: {label}: {action()}")
        return True
    except Exception as error:
        print(f"  FAILED: {label}: {type(error).__name__}: {error}")
        return False


def agent_can_sign_in(account: str, password: str):
    with snowflake.connector.connect(account=account, user=AGENT["user"], password=password,
                                     role=AGENT["role"], warehouse=WAREHOUSE) as connection:
        return connection.cursor().execute(
            "select current_user(), current_role(), current_warehouse()").fetchone()


def harness_can_manage_databases(account: str):
    with connect_as_harness(account, warehouse=WAREHOUSE) as connection:
        cursor = connection.cursor()
        cursor.execute("create database ELT_SETUP_CHECK")
        cursor.execute("drop database ELT_SETUP_CHECK")
        return "created and dropped a database"


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2 of the Snowflake setup (see the top of this file).")
    parser.add_argument("--account", required=True, help="account identifier, e.g. MYORG-MYACCOUNT")
    args = parser.parse_args()

    if not HARNESS_KEY_FILE.exists():
        raise SystemExit(f"{HARNESS_KEY_FILE.name} not found. Run scripts/snowflake/bootstrap.sh first.")

    agent_password = new_password()

    print(f"Signing in as {HARNESS['user']} with its key ...")
    with connect_as_harness(args.account) as connection:
        cursor = connection.cursor()
        print("Creating the agent's role, login and warehouse ...")
        for statement in SETUP_STATEMENTS:
            cursor.execute(statement)
            print("  ok:", statement.split(" default_role")[0].split(" warehouse_size")[0])
        print("Setting the agent's password ...")
        # Letters and digits only (see new_password), so quoting it is safe.
        cursor.execute(f"alter user {AGENT['user']} set password = '{agent_password}'")

    write_credentials(args.account, agent_password)
    print(f"Saved to {CREDENTIAL_FILE.name} (git-ignored).")

    print("\nChecking ...")
    results = [
        check(f"{AGENT['user']} signs in with its password",
              lambda: agent_can_sign_in(args.account, agent_password)),
        check(f"{HARNESS['user']} manages databases",
              lambda: harness_can_manage_databases(args.account)),
    ]
    print("\nAll done." if all(results) else "\nSetup ran, but a check failed (see FAILED above).")


if __name__ == "__main__":
    main()
