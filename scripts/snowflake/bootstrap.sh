#!/usr/bin/env bash
# Step 1 of the Snowflake setup. Runs on the laptop. Needs no Snowflake login.
#
# Makes a key pair for a service login called ELT_HARNESS and prints the short
# block of SQL that has to be run ONCE in Snowflake's web page by the account
# owner. After that, everything else is done from the command line by
# scripts/snowflake/setup_account.py, signed in as ELT_HARNESS with the key.
#
# Why a key pair: it works however the account owner signs in (password, Google,
# anything), and nobody has to choose, type or share a password.
#   - the private key stays on this machine in snowflake_harness_key.p8 (git-ignored)
#   - the SQL contains only the public key, which is not a secret
#
# Safe to run again: an existing key is kept, and the same SQL is printed.
#
# Usage:
#   scripts/snowflake/bootstrap.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PRIVATE_KEY="$REPO_ROOT/snowflake_harness_key.p8"

if [ ! -f "$PRIVATE_KEY" ]; then
  # Same commands as Snowflake's key-pair documentation (unencrypted key).
  umask 077
  openssl genrsa 2048 2>/dev/null | openssl pkcs8 -topk8 -inform PEM -out "$PRIVATE_KEY" -nocrypt
  echo "created private key: $PRIVATE_KEY (readable only by you, ignored by git)" >&2
else
  echo "using existing private key: $PRIVATE_KEY" >&2
fi

# The public key as one line without the BEGIN/END lines, which is the form Snowflake expects.
PUBLIC_KEY="$(openssl rsa -in "$PRIVATE_KEY" -pubout 2>/dev/null | grep -v '^-----' | tr -d '\n')"

cat <<SQL
-- Run once, as the account owner, in a Snowflake worksheet.
-- Creates the service login our code uses. Contains no password or other secret.
use role accountadmin;

-- Leftovers from an earlier attempt, if any, so that the new login owns what it manages.
drop user if exists AIRBYTE_USER;
drop role if exists AIRBYTE_ROLE;
drop warehouse if exists AIRBYTE_WAREHOUSE;

create role if not exists ELT_HARNESS_ROLE;
grant role ELT_HARNESS_ROLE to role SYSADMIN;
-- What the harness may create: a database per rollout, the agent's role and login, and a warehouse.
grant create database, create role, create user, create warehouse on account to role ELT_HARNESS_ROLE;

create user if not exists ELT_HARNESS type = service default_role = ELT_HARNESS_ROLE;
alter user ELT_HARNESS set rsa_public_key = '$PUBLIC_KEY';
grant role ELT_HARNESS_ROLE to user ELT_HARNESS;

-- Shows one row if this worked.
show users like 'ELT_HARNESS';
SQL

# The second half of the same paste: rights that Snowflake gives every login by itself.
echo
cat "$REPO_ROOT/scripts/snowflake/lock_down.sql"
