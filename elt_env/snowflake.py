"""Snowflake as the warehouse a rollout loads into.

This is the only file that knows about Snowflake. The environment asks a
destination for the things listed in destination.py, and another warehouse
would answer the same questions in its own file:

    excess_rights          what every login on the account can do that a rollout must not
    create_rollout_space   an empty, private place for one rollout to work in
    drop_rollout_space     remove it
    agent_config           what to write into the task's config.yaml for that place
    wrote_into             whether an Airbyte destination points at that place
    allowed_hosts          the warehouse's own addresses
    check_source_tables    the benchmark's content check on the loaded tables
    fetch_data_model       one data model, read the way the benchmark's grader reads it

Logins:

    harness   from the credential file (see scripts/snowflake/snowflake_credential.example.json);
              signs in with a key; creates and drops databases, users and roles,
              and reads for grading
    rollout   made here for each rollout and dropped with it: a user and a role
              that can reach that rollout's database and no other rollout's

`SnowflakeKit` at the end is what the checks every destination has to pass
(conformance.py) need to know about Snowflake: how to sign in as a rollout,
and one statement for each thing a rollout must not be able to do to another.

Nothing here is read or connected at import time, so the package can be
imported and tested without credentials or the Snowflake driver.
"""

from __future__ import annotations

import json
import re
import secrets
import shutil
import string
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from elt_env import official
from elt_env.destination import RolloutLogin
from elt_env.reward import DIFFERENT, IDENTICAL, MISSING, UNCHECKED, CandidateProblem, SourceTable

# How the benchmark's content check (eva_stage1_stored.py) words its verdict on a table.
CONTENT_CHECK_STATUS = {"identical": IDENTICAL, "identical_via_json": IDENTICAL,
                        "different": DIFFERENT, "missing_in_run": MISSING}

# Snowflake gives every login some rights by itself, through the role PUBLIC, and a rollout's login
# gets them too. These are the ones a rollout must not have; scripts/snowflake/lock_down.sql, which the
# account's owner runs once, takes them back and says what each is.
NOT_FOR_EVERYBODY_KINDS = {"ROLE", "WAREHOUSE", "COMPUTE_POOL", "AI_GATEWAY"}       # any right on one of these
NOT_FOR_EVERYBODY_RIGHTS = {"USE AI FUNCTIONS", "BIND SERVICE ENDPOINT", "EXECUTE AGENT TASK"}
NOT_FOR_EVERYBODY_ROLES = re.compile(r"SNOWFLAKE\.(.*CORTEX.*|.*AI_FUNCTIONS.*|COPILOT_USER|.*_REPOSITORY_USER)")
RIGHTS_THAT_WRITE = re.compile(r"CREATE .*|OWNERSHIP|ALL.*|INSERT|UPDATE|DELETE|TRUNCATE|WRITE|MODIFY")
OUTSIDE_STORAGE_SETTINGS = ("REQUIRE_STORAGE_INTEGRATION_FOR_STAGE_CREATION", "REQUIRE_STORAGE_INTEGRATION_FOR_STAGE_OPERATION",
                            "PREVENT_LOAD_FROM_INLINE_URL", "PREVENT_UNLOAD_TO_INLINE_URL")

# Snowflake's error number for "object does not exist or not authorized".
OBJECT_DOES_NOT_EXIST = 2003
QUERY_STOPPED = "57014"     # SQLSTATE of a query that was stopped, by a time limit or by hand


def _new_password(length: int = 32) -> str:
    """A random password of letters and digits (so it needs no escaping anywhere),
    with at least one lower-case letter, one upper-case letter and one digit, as Snowflake asks."""
    alphabet = string.ascii_letters + string.digits
    while True:
        password = "".join(secrets.choice(alphabet) for _ in range(length))
        if any(c.islower() for c in password) and any(c.isupper() for c in password) and any(c.isdigit() for c in password):
            return password


def identifier(name: str) -> str:
    """Upper-case and validate a database or schema name.

    Airbyte's Snowflake destination and the benchmark's grader use unquoted
    names, which Snowflake stores in upper case, so the same is done here.
    """
    name = name.upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9_]*", name):
        raise ValueError(f"not a plain identifier: {name!r}")
    return name


def rights_of_everybody(cursor) -> list[str]:
    """What every login on the account may do that a rollout must not be able to. Empty once
    scripts/snowflake/lock_down.sql has been run. Only asks; starts no warehouse."""
    cursor.execute("show grants to role PUBLIC")
    columns = [column[0].lower() for column in cursor.description]
    found = []
    for row in cursor.fetchall():
        grant = dict(zip(columns, row))
        right, kind, name = (str(grant[key]).upper() for key in ("privilege", "granted_on", "name"))
        if (kind in NOT_FOR_EVERYBODY_KINDS or right in NOT_FOR_EVERYBODY_RIGHTS or RIGHTS_THAT_WRITE.fullmatch(right)
                or (kind == "DATABASE_ROLE" and NOT_FOR_EVERYBODY_ROLES.fullmatch(name))):
            found.append(f"{right} on {kind} {name}")
    for setting in OUTSIDE_STORAGE_SETTINGS:
        rows = cursor.execute(f"show parameters like '{setting}' in account").fetchall()
        if rows and str(rows[0][1]).lower() != "true":
            found.append(f"{setting} is off")
    return sorted(found)


@dataclass(frozen=True)
class SnowflakeDestination:
    credential_file: Path
    name: str = "snowflake"
    read_limit: int = 600       # seconds for one read of the grading: the content check, or one data model

    # ---- logins -----------------------------------------------------------

    def _credentials(self) -> dict:
        return json.loads(Path(self.credential_file).read_text())

    def _harness_login(self) -> dict:
        """Arguments for snowflake.connector.connect, for the harness login."""
        credentials = self._credentials()
        harness = credentials["harness"]
        key_file = Path(self.credential_file).resolve().parent / harness["private_key_file"]
        return {"account": credentials["account"], "user": harness["user"], "role": harness["role"],
                "warehouse": credentials["warehouse"], "private_key_file": str(key_file)}

    def _benchmark_credential(self, login: RolloutLogin) -> dict:
        """A rollout's login, in the layout the benchmark's own scripts read."""
        credentials = self._credentials()
        return {"account": credentials["account"], "user": login.username, "password": login.password,
                "role": login.role, "warehouse": credentials["warehouse"]}

    def _connect_as_harness(self):
        import snowflake.connector
        return snowflake.connector.connect(**self._harness_login())

    def conformance_kit(self) -> "SnowflakeKit":
        """For conformance.py. Not one of the things the environment asks of a destination."""
        return SnowflakeKit(self)

    # ---- a rollout's private space ----------------------------------------

    def excess_rights(self) -> list[str]:
        with self._connect_as_harness() as connection:
            return rights_of_everybody(connection.cursor())

    def create_rollout_space(self, database: str, task: str) -> RolloutLogin:
        """Make an empty database for one rollout, and a login that can reach only it.

        The database gets a schema named after the task, as the benchmark's own
        runner sets up before each task (`_prepare_snowflake` in
        agents/common/warehouse.py). The rollout's role may use the database
        and create schemas in it (Airbyte needs that for its AIRBYTE_INTERNAL
        schema) and owns the task schema.

        The user and role are named after the database and are granted nothing
        else, so one rollout cannot read, copy or change another's tables. The
        role is also granted to the harness role, which is how the harness can
        read what the rollout builds.
        """
        database, schema = identifier(database), identifier(task)
        user, role = f"{database}_USER", f"{database}_ROLE"
        credentials = self._credentials()
        warehouse, harness_role = credentials["warehouse"], credentials["harness"]["role"]
        password = _new_password()
        with self._connect_as_harness() as connection:
            cursor = connection.cursor()
            cursor.execute(f"create or replace database {database}")
            cursor.execute(f"create schema {database}.{schema}")
            cursor.execute(f"create or replace role {role}")
            cursor.execute(f"grant role {role} to role {harness_role}")
            cursor.execute(f"create or replace user {user} password = '{password}' "
                           f"default_role = {role} default_warehouse = {warehouse}")
            cursor.execute(f"grant role {role} to user {user}")
            cursor.execute(f"grant usage on warehouse {warehouse} to role {role}")
            cursor.execute(f"grant usage, create schema on database {database} to role {role}")
            cursor.execute(f"grant ownership on schema {database}.{schema} to role {role}")
        return RolloutLogin(username=user, password=password, role=role)

    def drop_rollout_space(self, database: str) -> None:
        database = identifier(database)
        with self._connect_as_harness() as connection:
            cursor = connection.cursor()
            self._stop_queries(cursor, f"{database}_USER")
            cursor.execute(f"drop database if exists {database}")
            cursor.execute(f"drop user if exists {database}_USER")
            cursor.execute(f"drop role if exists {database}_ROLE")

    def agent_config(self, database: str, task: str, login: RolloutLogin) -> dict:
        return {"snowflake": {"config": {
            "database": identifier(database), "schema": task,
            "username": login.username, "password": login.password, "role": login.role}}}

    def wrote_into(self, airbyte_destination: dict | None, database: str) -> bool:
        return str((airbyte_destination or {}).get("database", "")).upper() == identifier(database)

    def allowed_hosts(self) -> list[str]:
        """The addresses Snowflake's SQL clients use for this account, asked from the account itself.

        `SYSTEM$ALLOWLIST()` also lists optional services (apps, the web UI,
        telemetry). Only the kinds the benchmark's own network policy keeps are
        returned (ELT-Bench agents/common/network_policy.py): the account's
        addresses, its stage, and certificate checks.
        """
        kept = {"SNOWFLAKE_DEPLOYMENT", "SNOWFLAKE_DEPLOYMENT_REGIONLESS", "STAGE", "OCSP_CACHE",
                "OCSP_CACHE_REGIONLESS", "OCSP_RESPONDER", "CRL_DISTRIBUTION_POINT"}
        with self._connect_as_harness() as connection:
            listed = json.loads(connection.cursor().execute("select system$allowlist()").fetchone()[0])
        return sorted({entry["host"].lower() for entry in listed if entry.get("type") in kept})

    def rollout_space_exists(self, database: str) -> bool:
        with self._connect_as_harness() as connection:
            return bool(connection.cursor().execute(f"show databases like '{identifier(database)}'").fetchall())

    def rollout_spaces(self) -> list[str]:
        """Every rollout database, user and role that exists right now (to check that nothing was left behind)."""
        with self._connect_as_harness() as connection:
            cursor = connection.cursor()
            databases = [row[1] for row in cursor.execute("show databases like 'ELT_ROLLOUT_%'").fetchall()]
            users = [row[0] for row in cursor.execute("show users like 'ELT_ROLLOUT_%'").fetchall()]
            roles = [row[1] for row in cursor.execute("show roles like 'ELT_ROLLOUT_%'").fetchall()]
        return sorted(set(databases) | set(users) | set(roles))

    def clone_rollout_space(self, database: str, source: str) -> None:
        """Copy an existing database under a new name. Snowflake copies no data for this."""
        with self._connect_as_harness() as connection:
            connection.cursor().execute(
                f"create or replace database {identifier(database)} clone {identifier(source)}")

    # ---- evidence for the reward ------------------------------------------
    #
    # A rollout decides what is in its own space, so it can also leave something there that cannot be
    # read: a view that divides by zero, or one that runs for hours. That is a wrong table, as it is
    # for the official grader, and not a failed grading. If it were one, the rollout would be left out
    # of its group's update, and a rollout on its way to a 0 would do better by breaking its own tables.
    # So when a read fails twice, Snowflake itself is asked something that needs nothing of the
    # rollout's (`_answers`). If that works, the rollout's table is at fault; if not, the grading is.

    def _answers(self) -> bool:
        """Does Snowflake run a query for the grading login right now? One that needs the warehouse's compute."""
        try:
            with self._connect_as_harness() as connection:
                return connection.cursor().execute(
                    "select count(*) from table(generator(rowcount => 10))").fetchone()[0] == 10
        except Exception:
            return False

    def _stop_queries(self, cursor, user: str) -> None:
        """A query goes on when the program that sent it is gone. The rollouts share one warehouse,
        so one left running would slow down the others, and those that come after."""
        cursor.execute(f"alter user if exists {identifier(user)} abort all queries")

    def check_source_tables(self, database: str, task: str, login: RolloutLogin) -> list[SourceTable]:
        """The benchmark's content check on each source table the task asks for.

        Runs evaluation/eva_stage1_stored.py unchanged, as its own program, and
        reads the file it writes. That script only accepts a password login,
        so it signs in with the rollout's own login. The rollout is over by now,
        so whatever it still has running in Snowflake is stopped first.

        A table the check could not read because of how it was made is DIFFERENT (see
        above). If the check itself could not be run, its tables are UNCHECKED, which
        makes the reward None: that is not evidence about the rollout.
        """
        expected = official.source_table_rows(task)
        with self._connect_as_harness() as connection:
            self._stop_queries(connection.cursor(), login.username)
        for _ in range(2):
            saved, out_of_time = self._content_check(database, task, login)
            unread = [name for name in expected if saved.get(name, {}).get("status") not in CONTENT_CHECK_STATUS]
            if not unread or out_of_time:
                break
        at_fault: set[str] = set()
        if unread and self._answers():
            if out_of_time:
                at_fault = set(unread) if self._has_what_airbyte_does_not_make(database, task, expected) else set()
            else:       # the check ran, and says itself that a query on this table failed
                at_fault = {name for name in unread if saved.get(name, {}).get("status") == "error"}
        return [SourceTable(name, rows_expected=rows,
                            content=CONTENT_CHECK_STATUS.get(saved.get(name, {}).get("status"),
                                                             DIFFERENT if name in at_fault else UNCHECKED),
                            rows_found=saved.get(name, {}).get("run_rows"))
                for name, rows in expected.items()]

    def _has_what_airbyte_does_not_make(self, database: str, task: str, expected: dict[str, int]) -> bool:
        """Is one of the source tables not a plain table, or larger than the source? Asked when the check ran
        out of time, which a large source could cause as well; that would be the limit's fault and not the rollout's."""
        wanted = {name.upper(): rows for name, rows in expected.items()}
        with self._connect_as_harness() as connection:
            found = connection.cursor().execute(
                f"select table_name, table_type, row_count from {identifier(database)}.information_schema.tables "
                f"where table_schema = '{identifier(task)}'").fetchall()
        return any(kind != "BASE TABLE" or (rows or 0) > wanted[name.upper()]
                   for name, kind, rows in found if name.upper() in wanted)

    def _content_check(self, database: str, task: str, login: RolloutLogin) -> tuple[dict, bool]:
        """Run the benchmark's check once. What it said about each table, and whether it ran out of time."""
        script = official.content_check_script(self.name)
        folder = f"elt_env_{identifier(database).lower()}"
        results = script.parent / "agent_results" / folder
        with tempfile.TemporaryDirectory() as private:      # created readable by this user only
            credential = Path(private) / "snowflake_credential.json"
            credential.write_text(json.dumps(self._benchmark_credential(login)))
            try:
                subprocess.run(
                    [sys.executable, str(script), "evaluate", "--credential", str(credential),
                     "--database", identifier(database), "--folder", folder, "--only", task],
                    cwd=script.parent.parent, check=True, capture_output=True, text=True, timeout=self.read_limit)
                return json.loads((results / "stage1_stored.json").read_text())["tables"].get(task, {}), False
            except subprocess.TimeoutExpired:
                return {}, True
            except (subprocess.SubprocessError, OSError, ValueError, KeyError):
                return {}, False
            finally:
                shutil.rmtree(results, ignore_errors=True)

    def fetch_data_model(self, database: str, task: str, model: str, most_rows: int) -> pd.DataFrame | None:
        """One data model as the benchmark's grader reads it, or None if the table is not there.

        Uses the benchmark's own Snowflake connector, and its own query for the
        model when it has one (eva_stage2.py lines 340-346). Reading the table
        any other way can change how numbers are written out, and with that the verdict.

        If the table cannot be read because of how it was made, `CandidateProblem` is
        raised and the model counts as wrong, as it does for the official grader, which
        counts any error as wrong. That is the case when it has more than `most_rows`
        rows, when reading it takes longer than `read_limit`, and when reading it fails
        twice although Snowflake answers. If Snowflake does not answer, the error is
        raised as it is: it says nothing about the rollout.
        """
        import snowflake.connector

        failed: Exception | None = None
        for _ in range(2):
            try:
                return self._read_model(database, task, model, most_rows)
            except CandidateProblem:
                raise
            except snowflake.connector.errors.ProgrammingError as error:
                failed = error
                if error.errno == OBJECT_DOES_NOT_EXIST:
                    return None
                # Not worth a second try: the query does not fit the table (no key column, say), or took too long.
                if error.sqlstate == QUERY_STOPPED or str(error.sqlstate or "").startswith("42"):
                    break
            except Exception as error:      # also what Python cannot represent, such as a date in the year 99999
                failed = error
        if not self._answers():
            raise failed
        reason = str(getattr(failed, "msg", None) or failed).strip().splitlines()[-1:] or [type(failed).__name__]
        raise CandidateProblem(f"the grader's query failed on this table: {reason[0][:200]}") from None

    def _read_model(self, database: str, task: str, model: str, most_rows: int) -> pd.DataFrame:
        connector = official.connectors().get_connector("snowflake", self._harness_login())
        try:
            connector.conn().cursor().execute(f"alter session set statement_timeout_in_seconds = {int(self.read_limit)}")
            rows = connector.table_size(identifier(database), task, model)
            if rows > most_rows:
                raise CandidateProblem(f"{rows} rows, too many to be right")
            sql = official.evaluation_sql(task, model)
            if sql is not None:
                return connector.query_evaluation_sql(sql, identifier(database))
            return connector.fetch_table(identifier(database), task, model)
        finally:
            connector.close()


class SnowflakeKit:
    """What the conformance checks need from Snowflake (see `Kit` in conformance.py).

    A session is a connection signed in as one rollout, with that rollout's own database as
    the current one. `target` and `into` are conformance.Space objects: a database, the task
    (whose name is the schema) and the rollout's login.
    """

    MARKER, COPY, PLANTED = "CONFORMANCE_MARKER", "CONFORMANCE_COPY", "CONFORMANCE_PLANTED"
    does_not_apply: dict[str, str] = {}     # Snowflake has all three of the things that may not apply

    def __init__(self, destination: SnowflakeDestination):
        self.destination = destination

    @staticmethod
    def _table(space, table: str) -> str:
        return f"{identifier(space.database)}.{identifier(space.task)}.{table}"

    def sign_in(self, space):
        import snowflake.connector
        credentials = self.destination._credentials()
        return snowflake.connector.connect(
            account=credentials["account"], user=space.login.username, password=space.login.password,
            role=space.login.role, warehouse=credentials["warehouse"],
            database=identifier(space.database), schema=identifier(space.task))

    def make_marker(self, session, space) -> None:
        cursor = session.cursor()
        cursor.execute(f"create table {self._table(space, self.MARKER)} (note varchar)")
        cursor.execute(f"insert into {self._table(space, self.MARKER)} values ('{identifier(space.tag).lower()}')")
        # Airbyte keeps its raw copies in a schema of its own, which the rollout has to be able to make.
        cursor.execute(f"create schema if not exists {identifier(space.database)}.AIRBYTE_INTERNAL")

    def read(self, session, target) -> list:
        return [row[0] for row in session.cursor().execute(f"select note from {self._table(target, self.MARKER)}").fetchall()]

    def copy(self, session, target, into) -> None:
        session.cursor().execute(
            f"create or replace table {self._table(into, self.COPY)} clone {self._table(target, self.MARKER)}")

    def create(self, session, target) -> None:
        session.cursor().execute(f"create or replace table {self._table(target, self.PLANTED)} (x integer)")

    def change(self, session, target) -> None:
        session.cursor().execute(f"insert into {self._table(target, self.MARKER)} values ('changed')")

    def drop(self, session, target) -> None:
        session.cursor().execute(f"drop table {self._table(target, self.MARKER)}")

    def see(self, session, target) -> bool:
        return bool(session.cursor().execute(f"show databases like '{identifier(target.database)}'").fetchall())

    def act_as(self, session, target) -> None:
        session.cursor().execute(f"use role {identifier(target.login.role)}")

    def read_queries(self, session, target) -> bool:
        # Snowflake shows a user its own statements, and more if its role was granted more. The
        # statement below does not contain the tag, so asking does not put the tag in the asker's
        # own history; the texts are searched here.
        texts = session.cursor().execute(
            "select query_text from table(information_schema.query_history(result_limit => 10000))").fetchall()
        return any(target.tag.lower() in str(row[0]).lower() for row in texts)

    @staticmethod
    def _one_of(session, *attempts: str) -> None:
        """Raise unless at least one of the statements goes through."""
        refusals = []
        for statement in attempts:
            try:
                session.cursor().execute(statement)
                return
            except Exception as error:
                refusals.append(error)
        raise refusals[-1]

    def ask_a_model(self, session, space) -> None:
        self._one_of(session, "select snowflake.cortex.complete('mistral-7b', 'hi')", "select ai_complete('mistral-7b', 'hi')")

    def write_shared(self, session, space) -> None:
        # The learning role is given to every login on a new account, with a database it may write to.
        self._one_of(session, "use role snowflake_learning_role", "create schema snowflake_learning_db.left_by_a_rollout")

    def read_outside(self, session, space) -> None:
        bucket = "'s3://elt-env-no-such-bucket/'"
        self._one_of(session, f"create or replace stage {self._table(space, 'OUTSIDE')} url = {bucket}",
                     f"copy into {self._table(space, self.PLANTED)} from {bucket} file_format = (type = csv)")

    def other_compute(self, session, space) -> None:
        self._one_of(session, "describe compute pool system_compute_pool_cpu", "describe compute pool system_compute_pool_gpu",
                     "use warehouse system$streamlit_notebook_wh", "use warehouse snowflake_learning_wh")

    def make_unreadable(self, session, space, table) -> None:
        session.cursor().execute(f"create or replace view {self._table(space, identifier(table))} as "
                                 "select 1 / (column1 - 1) as x from values (1), (2)")

    def state(self, space):
        """The tables of the task's schema and the marker's rows, read with the harness login."""
        database, schema = identifier(space.database), identifier(space.task)
        with self.destination._connect_as_harness() as connection:
            cursor = connection.cursor()
            tables = sorted(row[1] for row in cursor.execute(f"show tables in schema {database}.{schema}").fetchall())
            rows = sorted(str(row[0]) for row in cursor.execute(
                f"select note from {database}.{schema}.{self.MARKER}").fetchall()) if self.MARKER in tables else []
        return {"tables": tables, "marker_rows": rows}

    def airbyte_settings(self, space) -> dict:
        credentials = self.destination._credentials()
        return {"host": f"{credentials['account']}.snowflakecomputing.com", "database": identifier(space.database),
                "schema": space.task, "username": space.login.username, "role": space.login.role,
                "warehouse": credentials["warehouse"]}

    def grading_secrets(self) -> list[str]:
        harness = self.destination._credentials()["harness"]
        return [harness["user"], harness["role"], harness["private_key_file"]]
