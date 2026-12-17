"""The Snowflake destination (elt_env/snowflake.py), without Snowflake.

The real account is replaced by a connection that only records the statements
it is sent, and the benchmark's content-check program by one that writes the
file the real one writes. So these tests show what the destination asks
Snowflake to do, not that Snowflake does it: that was checked on a real
account with scripts/check_destination.py (the checks every destination has to pass).

The last section holds every destination to the list in destination.py, which
is what lets the environment work with a warehouse it has never heard of.
"""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
import types

import pandas as pd
import pytest

import elt_env.snowflake as snowflake_module
from elt_env import official
from elt_env.destination import Destination, RolloutLogin
from elt_env.reward import DIFFERENT, IDENTICAL, MISSING, UNCHECKED, CandidateProblem
from elt_env.snowflake import SnowflakeDestination, identifier
from elt_env.standins import StandInDestination

LOGIN = RolloutLogin("ELT_ROLLOUT_AB12_USER", "Passw0rdOfTheRollout", "ELT_ROLLOUT_AB12_ROLE")


class RecordingConnection:
    """Stands in for a Snowflake connection: keeps every statement, answers with `rows`. `everybody` is
    what the account grants every login (privilege, kind, name), and `settings` its account settings."""

    description = [("created_on",), ("privilege",), ("granted_on",), ("name",)]

    def __init__(self, rows=()):
        self.statements: list[str] = []
        self.rows = list(rows)
        self.everybody: list[tuple[str, str, str]] = []
        self.settings: dict[str, str] = {}
        self.answers: dict[str, list] = {}      # part of a statement -> its rows

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def cursor(self):
        return self

    def execute(self, statement):
        self.statements.append(statement)
        return self

    def fetchall(self):
        if self.statements[-1] == "show grants to role PUBLIC":
            return [("today", *grant) for grant in self.everybody]
        if self.statements[-1].startswith("show parameters like '"):
            name = self.statements[-1].split("'")[1]
            return [(name, self.settings.get(name, "true"))]
        for part, rows in self.answers.items():
            if part in self.statements[-1]:
                return rows
        return self.rows

    def fetchone(self):
        return self.rows[0]


@pytest.fixture
def snowflake(tmp_path, monkeypatch):
    """A destination with a credential file of made-up values and a recording connection."""
    credential = tmp_path / "snowflake_credential.json"
    credential.write_text(json.dumps({"account": "ORG-ACCOUNT", "warehouse": "ELT_WH",
                                      "harness": {"user": "ELT_HARNESS", "role": "ELT_HARNESS_ROLE",
                                                  "private_key_file": "harness_key.p8"}}))
    connection = RecordingConnection()
    monkeypatch.setattr(SnowflakeDestination, "_connect_as_harness", lambda self: connection)
    return SnowflakeDestination(credential), connection


# ---------------------------------------------------------------------------
# A rollout's private space
# ---------------------------------------------------------------------------

def test_a_rollout_gets_a_database_a_schema_and_a_login_of_its_own(snowflake):
    destination, connection = snowflake
    login = destination.create_rollout_space("elt_rollout_ab12", "human_resources")
    assert login.username == "ELT_ROLLOUT_AB12_USER" and login.role == "ELT_ROLLOUT_AB12_ROLE"
    said = connection.statements
    assert said[0] == "create or replace database ELT_ROLLOUT_AB12"
    assert said[1] == "create schema ELT_ROLLOUT_AB12.HUMAN_RESOURCES"
    assert any(s.startswith("create or replace user ELT_ROLLOUT_AB12_USER") and f"'{login.password}'" in s for s in said)
    # The role is granted this rollout's database and the shared compute, and nothing else.
    granted = [s for s in said if s.startswith("grant") and s.endswith("to role ELT_ROLLOUT_AB12_ROLE")]
    assert granted == ["grant usage on warehouse ELT_WH to role ELT_ROLLOUT_AB12_ROLE",
                       "grant usage, create schema on database ELT_ROLLOUT_AB12 to role ELT_ROLLOUT_AB12_ROLE",
                       "grant ownership on schema ELT_ROLLOUT_AB12.HUMAN_RESOURCES to role ELT_ROLLOUT_AB12_ROLE"]
    # The harness can read what the rollout builds, because it holds the rollout's role.
    assert "grant role ELT_ROLLOUT_AB12_ROLE to role ELT_HARNESS_ROLE" in said


def test_every_rollout_gets_a_different_password_that_needs_no_escaping(snowflake):
    destination, _ = snowflake
    passwords = {destination.create_rollout_space(f"ELT_ROLLOUT_{i}A", "airline").password for i in range(20)}
    assert len(passwords) == 20
    assert all(len(p) == 32 and p.isalnum() and any(c.isdigit() for c in p) and any(c.islower() for c in p)
               and any(c.isupper() for c in p) for p in passwords)


def test_dropping_removes_the_database_the_user_and_the_role(snowflake):
    destination, connection = snowflake
    destination.drop_rollout_space("ELT_ROLLOUT_AB12")
    assert connection.statements == ["alter user if exists ELT_ROLLOUT_AB12_USER abort all queries",
                                     "drop database if exists ELT_ROLLOUT_AB12",
                                     "drop user if exists ELT_ROLLOUT_AB12_USER",
                                     "drop role if exists ELT_ROLLOUT_AB12_ROLE"]


@pytest.mark.parametrize("name", ["x; drop database PROD", "ELT ROLLOUT", "1ABC", "a-b", "", "x'y"])
def test_a_name_that_is_not_a_plain_identifier_never_reaches_snowflake(name, snowflake):
    destination, connection = snowflake
    with pytest.raises(ValueError, match="not a plain identifier"):
        identifier(name)
    for call in (lambda: destination.create_rollout_space(name, "airline"),
                 lambda: destination.create_rollout_space("ELT_ROLLOUT_AB12", name),
                 lambda: destination.drop_rollout_space(name)):
        with pytest.raises(ValueError):
            call()
    assert connection.statements == []


def test_leftovers_are_every_rollout_database_user_and_role(snowflake):
    destination, connection = snowflake
    connection.rows = [("ELT_ROLLOUT_AA_USER", "ELT_ROLLOUT_AA")]      # each `show` puts the name in one of these places
    assert destination.rollout_spaces() == ["ELT_ROLLOUT_AA", "ELT_ROLLOUT_AA_USER"]
    assert connection.statements == ["show databases like 'ELT_ROLLOUT_%'", "show users like 'ELT_ROLLOUT_%'",
                                     "show roles like 'ELT_ROLLOUT_%'"]


# ---------------------------------------------------------------------------
# What the rollout and Airbyte are told
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("task", ["human_resources", "address", "airline", "world_development_indicators"])
def test_the_rollouts_values_replace_settings_the_tasks_config_already_has(task, snowflake):
    """The start script sets these values in the task's config.yaml. A key the file does not
    have would be added next to the real one, and the rollout would use the benchmark's default."""
    destination, _ = snowflake
    patch = destination.agent_config("elt_rollout_ab12", task, LOGIN)
    section = official.task_config(task, "snowflake")["snowflake"]["config"]
    assert set(patch) == {"snowflake"} and set(patch["snowflake"]["config"]) <= set(section)
    assert patch["snowflake"]["config"] == {"database": "ELT_ROLLOUT_AB12", "schema": task, "username": LOGIN.username,
                                            "password": LOGIN.password, "role": LOGIN.role}


def test_an_airbyte_destination_counts_only_if_it_names_the_rollouts_database(snowflake):
    destination, _ = snowflake
    assert destination.wrote_into({"database": "elt_rollout_ab12", "schema": "x"}, "ELT_ROLLOUT_AB12")    # Snowflake ignores case
    assert not destination.wrote_into({"database": "ELT_ROLLOUT_CD34"}, "ELT_ROLLOUT_AB12")
    assert not destination.wrote_into({}, "ELT_ROLLOUT_AB12")
    assert not destination.wrote_into(None, "ELT_ROLLOUT_AB12")      # Airbyte keeps no settings of a deleted destination


def test_only_the_addresses_sql_clients_need_are_allowed(snowflake):
    destination, connection = snowflake
    connection.rows = [(json.dumps([{"type": "SNOWFLAKE_DEPLOYMENT", "host": "ORG-Account.snowflakecomputing.com"},
                                    {"type": "STAGE", "host": "stage.blob.example.net"},
                                    {"type": "SNOWSIGHT_DEPLOYMENT", "host": "app.snowflake.com"},
                                    {"type": "OCSP_CACHE", "host": "ocsp.snowflakecomputing.com"}]),)]
    assert destination.allowed_hosts() == ["ocsp.snowflakecomputing.com", "org-account.snowflakecomputing.com",
                                           "stage.blob.example.net"]


# ---------------------------------------------------------------------------
# What every login on the account gets by itself (scripts/snowflake/lock_down.sql)
# ---------------------------------------------------------------------------

# As a new account had it on 2026-12-16: what a rollout must not have, and what does no harm.
NOT_FOR_A_ROLLOUT = [("USE AI FUNCTIONS", "ACCOUNT", "A"), ("USAGE", "DATABASE_ROLE", "SNOWFLAKE.CORTEX_USER"),
                     ("USAGE", "DATABASE_ROLE", "SNOWFLAKE.COPILOT_USER"),
                     ("USAGE", "AI_GATEWAY", "SNOWFLAKE"), ("EXECUTE AGENT TASK", "ACCOUNT", "A"),
                     ("USAGE", "ROLE", "SNOWFLAKE_LEARNING_ROLE"), ("USAGE", "COMPUTE_POOL", "SYSTEM_COMPUTE_POOL_CPU"),
                     ("USAGE", "COMPUTE_POOL", "SYSTEM_COMPUTE_POOL_GPU"), ("BIND SERVICE ENDPOINT", "ACCOUNT", "A"),
                     ("USAGE", "WAREHOUSE", "SYSTEM$STREAMLIT_NOTEBOOK_WH"),
                     ("USAGE", "DATABASE_ROLE", "SNOWFLAKE.PYPI_REPOSITORY_USER"),
                     ("USAGE", "DATABASE_ROLE", "SNOWFLAKE.ANACONDA_REPOSITORY_USER")]
HARMLESS = [("USAGE", "DATABASE", "SNOWFLAKE_SAMPLE_DATA"), ("SELECT", "TABLE", "SNOWFLAKE_SAMPLE_DATA.TPCH_SF1.ORDERS"),
            ("USAGE", "APPLICATION_ROLE", "SNOWFLAKE.PUBLIC"), ("USAGE", "DATABASE_ROLE", "SNOWFLAKE.CORE_VIEWER"),
            ("USAGE", "DATABASE_ROLE", "SNOWFLAKE.ML_USER"),        # forecasting on own data; cannot be taken back
            ("VIEW LINEAGE", "ACCOUNT", "A"), ("MANAGE ACCESS ON CHART ARTIFACTS", "ACCOUNT", "A")]


def test_an_account_whose_owner_took_those_rights_back_has_none_left(snowflake):
    destination, connection = snowflake
    connection.everybody = HARMLESS
    assert destination.excess_rights() == []


@pytest.mark.parametrize("grant", NOT_FOR_A_ROLLOUT + [("CREATE SCHEMA", "DATABASE", "SHARED"), ("INSERT", "TABLE", "SHARED.X.Y"),
                                                       ("OWNERSHIP", "SCHEMA", "SHARED.X")], ids=lambda g: f"{g[0]} {g[2]}")
def test_a_right_like_this_is_named(snowflake, grant):
    destination, connection = snowflake
    connection.everybody = HARMLESS + [grant]
    (named,) = destination.excess_rights()
    assert grant[0] in named and grant[2] in named


def test_so_is_snowflake_reading_from_any_outside_storage(snowflake):
    destination, connection = snowflake
    connection.settings = {"PREVENT_LOAD_FROM_INLINE_URL": "false"}
    assert destination.excess_rights() == ["PREVENT_LOAD_FROM_INLINE_URL is off"]


def test_the_lock_down_takes_back_every_right_the_check_looks_for():
    """Otherwise an owner could run it and still be refused."""
    import re
    from pathlib import Path
    from elt_env.snowflake import OUTSIDE_STORAGE_SETTINGS
    text = (Path(__file__).resolve().parents[1] / "scripts" / "snowflake" / "lock_down.sql").read_text().lower()
    lines = re.findall(r"^    '(.*)',?$", text, re.M)
    for right, kind, name in NOT_FOR_A_ROLLOUT:
        wanted = right.lower() if kind == "ACCOUNT" else name.lower()
        assert any(line.startswith("revoke") and line.endswith("from role public") and wanted in line for line in lines), (right, name)
    assert [f"alter account set {setting.lower()} = true" for setting in OUTSIDE_STORAGE_SETTINGS] == [l for l in lines if l.startswith("alter")]


# ---------------------------------------------------------------------------
# Evidence for the reward
# ---------------------------------------------------------------------------

def content_check_that_writes(saved_tables, seen):
    """Stands in for running the benchmark's content-check program: writes its result file."""

    def run(command, cwd, **_):
        seen["command"] = command
        seen["credential"] = json.loads(open(command[command.index("--credential") + 1]).read())
        folder = cwd / "evaluation" / "agent_results" / command[command.index("--folder") + 1]
        folder.mkdir(parents=True)
        seen["results"] = folder
        (folder / "stage1_stored.json").write_text(json.dumps({"tables": {"human_resources": saved_tables}}))

    return run


def test_the_benchmarks_content_check_is_run_as_the_rollout_and_its_verdicts_are_read(snowflake, monkeypatch):
    destination, _ = snowflake
    seen: dict = {}
    monkeypatch.setattr(subprocess, "run", content_check_that_writes(
        {"employee": {"status": "identical"}, "location": {"status": "different", "run_rows": 16},
         "position": {"status": "missing_in_run"}}, seen))
    tables = destination.check_source_tables("elt_rollout_ab12", "human_resources", LOGIN)
    assert [(t.name, t.rows_expected, t.content, t.rows_found) for t in tables] == [
        ("employee", 25, IDENTICAL, None), ("location", 8, DIFFERENT, 16), ("position", 4, MISSING, None)]
    # The official program, unchanged, on this rollout's database, signed in as the rollout itself.
    assert seen["command"][1] == str(official.content_check_script("snowflake"))
    assert seen["command"][seen["command"].index("--database") + 1] == "ELT_ROLLOUT_AB12"
    assert seen["credential"] == {"account": "ORG-ACCOUNT", "user": LOGIN.username, "password": LOGIN.password,
                                  "role": LOGIN.role, "warehouse": "ELT_WH"}
    # Neither the password file nor the result folder is left on disk.
    assert not open_ok(seen["command"][seen["command"].index("--credential") + 1]) and not seen["results"].exists()


def open_ok(path) -> bool:
    try:
        open(path).close()
        return True
    except OSError:
        return False


def answers(monkeypatch, yes: bool):
    """Whether Snowflake itself answers the grading login when a read has failed."""
    monkeypatch.setattr(SnowflakeDestination, "_answers", lambda self: yes)


@pytest.mark.parametrize("snowflake_answers", [True, False])
def test_a_content_check_that_could_not_run_marks_every_table_unchecked(snowflake, monkeypatch, snowflake_answers):
    destination, _ = snowflake
    answers(monkeypatch, snowflake_answers)
    runs = []

    def fails(command, **_):
        runs.append(command)
        raise subprocess.CalledProcessError(1, command, stderr="could not connect")

    monkeypatch.setattr(subprocess, "run", fails)
    tables = destination.check_source_tables("ELT_ROLLOUT_AB12", "human_resources", LOGIN)
    assert [t.content for t in tables] == [UNCHECKED] * 3 and len(runs) == 2       # tried twice


ERROR = {"status": "error", "error": "100051 (22012): Division by zero"}


@pytest.mark.parametrize("snowflake_answers, verdict", [(True, DIFFERENT), (False, UNCHECKED)])
def test_a_source_table_that_cannot_be_read_is_not_loaded_unless_snowflake_is_down(snowflake, monkeypatch, snowflake_answers, verdict):
    """Were it "unchecked", a rollout could keep out of its group's update by breaking its own table."""
    destination, _ = snowflake
    answers(monkeypatch, snowflake_answers)
    monkeypatch.setattr(subprocess, "run", content_check_that_writes(
        {"employee": ERROR, "location": {"status": "identical"}, "position": {"status": "missing_in_run"}}, {}))
    tables = destination.check_source_tables("ELT_ROLLOUT_AB12", "human_resources", LOGIN)
    assert [t.content for t in tables] == [verdict, IDENTICAL, MISSING]


def test_a_table_that_failed_once_and_then_could_be_read_gets_the_second_verdict(snowflake, monkeypatch):
    destination, _ = snowflake
    good = {name: {"status": "identical"} for name in ("employee", "location", "position")}
    results = iter([{**good, "employee": ERROR}, good])
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: content_check_that_writes(next(results), {})(*a, **k))
    assert [t.content for t in destination.check_source_tables("ELT_ROLLOUT_AB12", "human_resources", LOGIN)] == [IDENTICAL] * 3


@pytest.mark.parametrize("found, verdict", [
    ([("EMPLOYEE", "VIEW", None), ("LOCATION", "BASE TABLE", 8)], DIFFERENT),           # Airbyte makes no views
    ([("EMPLOYEE", "BASE TABLE", 10**9), ("LOCATION", "BASE TABLE", 8)], DIFFERENT),    # far more than the source has
    ([("EMPLOYEE", "BASE TABLE", 25), ("LOCATION", "BASE TABLE", 8), ("NOTES", "VIEW", None)], UNCHECKED),
])
def test_a_check_that_runs_out_of_time_counts_against_the_rollout_only_if_its_tables_explain_it(snowflake, monkeypatch, found, verdict):
    """A large source can take long as well. Then the limit is wrong, not the rollout."""
    destination, statements = snowflake
    answers(monkeypatch, True)
    runs = []

    def too_slow(command, timeout, **_):
        runs.append(timeout)
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(subprocess, "run", too_slow)
    statements.answers["information_schema.tables"] = found
    tables = destination.check_source_tables("ELT_ROLLOUT_AB12", "human_resources", LOGIN)
    assert [t.content for t in tables] == [verdict] * 3 and runs == [600]               # not tried again


def test_what_the_rollout_still_has_running_is_stopped_before_its_tables_are_checked(snowflake, monkeypatch):
    """A query goes on when the program that sent it is gone, on the warehouse all rollouts share."""
    destination, statements = snowflake
    before = []
    check = content_check_that_writes({name: {"status": "identical"} for name in ("employee", "location", "position")}, {})
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (before.extend(statements.statements), check(*a, **k))[1])
    destination.check_source_tables("elt_rollout_ab12", "human_resources", LOGIN)
    assert before == [f"alter user if exists {LOGIN.username} abort all queries"]


def test_a_table_the_check_says_nothing_about_is_unchecked_not_missing(snowflake, monkeypatch):
    destination, _ = snowflake
    answers(monkeypatch, True)
    monkeypatch.setattr(subprocess, "run", content_check_that_writes({"employee": {"status": "identical"}}, {}))
    tables = destination.check_source_tables("ELT_ROLLOUT_AB12", "human_resources", LOGIN)
    assert [t.content for t in tables] == [IDENTICAL, UNCHECKED, UNCHECKED]


class ProgrammingError(Exception):
    def __init__(self, msg="", errno=None, sqlstate=None):
        super().__init__(msg)
        self.msg, self.errno, self.sqlstate = msg, errno, sqlstate


@pytest.fixture
def grader_connection(snowflake, monkeypatch):
    """The benchmark's own Snowflake reader, replaced by one that answers as a test tells it to."""
    driver = types.ModuleType("snowflake.connector")
    driver.errors = types.SimpleNamespace(ProgrammingError=ProgrammingError)
    package = types.ModuleType("snowflake")
    package.connector = driver
    monkeypatch.setitem(sys.modules, "snowflake", package)
    monkeypatch.setitem(sys.modules, "snowflake.connector", driver)

    class Reader:
        answer: object = pd.DataFrame({"POSITION_ID": [1]})
        rows = 1
        asked: list = []
        settings: list = []
        closed = 0

        def _give(self):
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer

        def conn(self):
            return types.SimpleNamespace(cursor=lambda: types.SimpleNamespace(execute=Reader.settings.append))

        def table_size(self, database, schema, table):
            self._give()
            return self.rows

        def query_evaluation_sql(self, sql, database):
            Reader.asked.append(("the benchmark's query", database))
            return self._give()

        def fetch_table(self, database, schema, table):
            Reader.asked.append(("the whole table", database, schema, table))
            return self._give()

        def close(self):
            Reader.closed += 1

    Reader.asked, Reader.settings, Reader.closed = [], [], 0
    monkeypatch.setattr(snowflake_module.official, "connectors",
                        lambda: types.SimpleNamespace(get_connector=lambda name, login: Reader()))
    return snowflake[0], Reader


def test_a_data_model_is_read_with_the_benchmarks_own_query_when_it_has_one(grader_connection, monkeypatch):
    destination, reader = grader_connection
    monkeypatch.setattr(snowflake_module.official, "evaluation_sql", lambda task, model: "select 1" if model == "positions" else None)
    assert destination.fetch_data_model("elt_rollout_ab12", "human_resources", "positions", 100) is reader.answer
    assert destination.fetch_data_model("elt_rollout_ab12", "human_resources", "locations", 100) is reader.answer
    assert reader.asked == [("the benchmark's query", "ELT_ROLLOUT_AB12"),
                            ("the whole table", "ELT_ROLLOUT_AB12", "human_resources", "locations")]
    assert reader.closed == 2
    assert reader.settings == ["alter session set statement_timeout_in_seconds = 600"] * 2


def test_a_data_model_that_is_not_there_is_none(grader_connection):
    destination, reader = grader_connection
    reader.answer = ProgrammingError("Object 'POSITIONS' does not exist or not authorized.", errno=2003, sqlstate="42S02")
    assert destination.fetch_data_model("ELT_ROLLOUT_AB12", "human_resources", "positions", 100) is None
    assert reader.closed == 1


# What reading a data model can end in because of how the rollout built it. The codes are Snowflake's, from a real account.
THE_TABLES_FAULT = {
    "no key column": (ProgrammingError("SQL compilation error:\ninvalid identifier 'POSITION_ID'", 904, "42000"), 1),
    "a bad conversion": (ProgrammingError("Numeric value 'US$5' is not recognized", 100038, "22018"), 2),
    "division by zero": (ProgrammingError("Division by zero", 100051, "22012"), 2),
    "too slow": (ProgrammingError("Statement reached its statement or warehouse timeout of 600 second(s)", 630, "57014"), 1),
    "a value Python cannot hold": (OverflowError("year 99999 is out of range"), 2),
}


@pytest.mark.parametrize("what", THE_TABLES_FAULT)
def test_a_data_model_that_cannot_be_read_is_wrong_when_snowflake_answers(grader_connection, monkeypatch, what):
    """As for the official grader. Were it a failed grading, a rollout on its way to a 0 could leave
    a broken view and keep out of its group's update."""
    destination, reader = grader_connection
    answers(monkeypatch, True)
    reader.answer, tries = THE_TABLES_FAULT[what]
    with pytest.raises(CandidateProblem, match=str(reader.answer).splitlines()[-1].split("(")[0].replace("$", r"\$")):
        destination.fetch_data_model("ELT_ROLLOUT_AB12", "human_resources", "positions", 100)
    assert reader.closed == tries       # read again only where a second try could end differently


@pytest.mark.parametrize("what", THE_TABLES_FAULT)
def test_the_same_failures_are_passed_on_when_snowflake_does_not_answer(grader_connection, monkeypatch, what):
    destination, reader = grader_connection
    answers(monkeypatch, False)
    reader.answer, _ = THE_TABLES_FAULT[what]
    with pytest.raises(type(reader.answer)):
        destination.fetch_data_model("ELT_ROLLOUT_AB12", "human_resources", "positions", 100)


def test_a_read_that_fails_once_is_tried_again(grader_connection, monkeypatch):
    destination, reader = grader_connection
    good, outcomes = reader.answer, iter([ConnectionError("network unreachable")])

    def give(self):
        for error in outcomes:
            raise error
        return good

    monkeypatch.setattr(reader, "_give", give)
    assert destination.fetch_data_model("ELT_ROLLOUT_AB12", "human_resources", "positions", 100) is good


def test_a_data_model_with_far_too_many_rows_is_wrong_and_is_not_read(grader_connection):
    """Reading it could fill the memory of the process that trains."""
    destination, reader = grader_connection
    reader.rows = 101
    with pytest.raises(CandidateProblem, match="101 rows"):
        destination.fetch_data_model("ELT_ROLLOUT_AB12", "human_resources", "positions", 100)
    assert reader.asked == []


def test_whether_snowflake_answers_is_asked_with_the_grading_login_and_its_compute(snowflake, monkeypatch):
    destination, connection = snowflake
    connection.rows = [(10,)]
    assert destination._answers() and "generator" in connection.statements[-1]      # a plain "select 1" runs without compute
    monkeypatch.setattr(SnowflakeDestination, "_connect_as_harness", lambda self: 1 / 0)
    assert not destination._answers()


# ---------------------------------------------------------------------------
# What every destination must provide
# ---------------------------------------------------------------------------

REQUIRED = [name for name, member in vars(Destination).items()
            if inspect.isfunction(member) and not name.startswith("_")]


@pytest.mark.parametrize("destination_class", [SnowflakeDestination, StandInDestination])
def test_a_destination_answers_every_question_the_environment_asks(destination_class):
    """destination.py lists what the environment needs from a warehouse. Adding a warehouse means
    writing one class with these methods; the environment and the reward stay as they are. (The
    scripts are where a destination is constructed, so they would name the new class.)"""
    assert len(REQUIRED) == 9
    for name in REQUIRED:
        wanted = list(inspect.signature(getattr(Destination, name)).parameters)
        found = list(inspect.signature(getattr(destination_class, name)).parameters)
        assert found == wanted, f"{destination_class.__name__}.{name} takes {found}, the environment passes {wanted}"
    assert isinstance(getattr(destination_class, "name", None) or destination_class().name, str)


def test_importing_the_package_needs_neither_credentials_nor_the_snowflake_driver():
    """A fresh clone has neither; the tests and the stand-in scripts must still run."""
    code = ("import sys; sys.modules['snowflake'] = None; "
            "import elt_env.env, elt_env.snowflake, elt_env.dataset, elt_env.standins; print('imported')")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.stdout.strip() == "imported", done.stderr[-500:]
