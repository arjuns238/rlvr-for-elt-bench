"""The checks every destination has to pass (elt_env/conformance.py), without any account.

Three things are shown here:

  - the checks notice. A small warehouse kept in memory passes all of them; the same warehouse
    with one thing wrong fails exactly the checks that thing breaks, for each of the things the
    suite is meant to catch;
  - the checks are fair. A statement that does not work for the owner either is reported as the
    kit's mistake, not counted as a refusal; a kind a warehouse does not have can be left out
    with a reason, and only the kinds that may be left out;
  - Snowflake's destination passes the part that needs no account, and its kit sends the
    statements it should. The rest of Snowflake's pass is from a run on the real account
    (scripts/check_destination.py), which the tests cannot make.
"""

from __future__ import annotations

import copy
import json
import secrets

import pandas as pd
import pytest

from elt_env import conformance, official
from elt_env.conformance import DOES_NOT_APPLY, FAIL, OK, Space, check_offline, check_on_account, kit_of
from elt_env.destination import DESTINATIONS, RolloutLogin, make_destination
from elt_env.reward import DIFFERENT, IDENTICAL, MISSING, UNCHECKED, CandidateProblem, SourceTable
from elt_env.snowflake import SnowflakeKit

TASK = "human_resources"


# ---------------------------------------------------------------------------
# A warehouse kept in memory, which can be given one flaw at a time
# ---------------------------------------------------------------------------

class Refused(Exception):
    pass


class Session:
    def __init__(self, user):
        self.user = user

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class MemoryWarehouse:
    """A destination and its kit in one object. `flaws` names what is wrong with it; none means it is sound."""

    name = "snowflake"          # the benchmark's files are read under a warehouse's name

    def __init__(self, *flaws: str, does_not_apply: dict | None = None):
        self.flaws = set(flaws)
        self.does_not_apply = dict(does_not_apply or {})
        self.tables: dict[str, dict[str, list]] = {}       # database -> table -> rows
        self.owners: dict[str, str] = {}                   # database -> user
        self.passwords: dict[str, str] = {}                # user -> password
        self.queries: dict[str, list[str]] = {}            # user -> texts of its statements

    def conformance_kit(self):
        return self

    # ---- the eight things the environment asks of a destination
    def create_rollout_space(self, database, task):
        user = f"{database}_USER"
        self.tables[database], self.owners[database], self.queries[user] = {}, user, []
        if "making a space stops half way" in self.flaws:
            raise Refused("a grant failed after the database was made")
        self.passwords[user] = "same-for-all" if "one password for every rollout" in self.flaws else secrets.token_hex(8)
        return RolloutLogin(user, self.passwords[user], f"{database}_ROLE")

    def drop_rollout_space(self, database):
        if database not in self.tables and "dropping twice raises" in self.flaws:
            raise KeyError(database)
        if "a dropped space stays" not in self.flaws:
            self.tables.pop(database, None)
        if "a dropped login still works" not in self.flaws:
            self.passwords.pop(self.owners.get(database, ""), None)

    def agent_config(self, database, task, login):
        config = {"database": database, "schema": task, "username": login.username, "password": login.password}
        if "hands over the grading login" in self.flaws:
            config["admin"] = "GRADER"
        if "does not hand over the rollout's login" in self.flaws:
            config.pop("password")
        return {self.name: {"config": config}}

    def wrote_into(self, airbyte_destination, database):
        named = (airbyte_destination or {}).get("database", "")
        if "any load counts" in self.flaws:
            return airbyte_destination is not None
        if "a load into a longer name counts" in self.flaws:
            return bool(named) and named.startswith(database)
        if "a load into a shorter name counts" in self.flaws:
            return bool(named) and database.startswith(named)
        if "its own load does not count" in self.flaws:
            return False
        return named == database

    def allowed_hosts(self):
        if "no address at all" in self.flaws:
            return []
        return ["*"] if "every address is allowed" in self.flaws else ["warehouse.example"]

    def rollout_spaces(self):
        return [] if "spaces are not listed" in self.flaws else sorted(self.tables)

    def check_source_tables(self, database, task, login):
        signed_in = self.passwords.get(login.username) == login.password
        if not signed_in:
            verdict = MISSING if "a failed sign-in reads as missing tables" in self.flaws else UNCHECKED
        else:
            verdict = IDENTICAL if "an empty space reads as loaded" in self.flaws else MISSING
        broken = UNCHECKED if "a broken source table stops the grading" in self.flaws else DIFFERENT
        return [SourceTable(name, rows, broken if signed_in and self.tables[database].get(name) == "unreadable" else verdict)
                for name, rows in official.source_table_rows(task).items()]

    def fetch_data_model(self, database, task, model, most_rows):
        if self.tables[database].get(model) == "unreadable":
            raise (RuntimeError if "a broken data model stops the grading" in self.flaws else CandidateProblem)("division by zero")
        return pd.DataFrame({"A": [1]}) if "a model that is not there is found" in self.flaws else None

    # ---- the kit
    def sign_in(self, space):
        if self.passwords.get(space.login.username) != space.login.password:
            raise Refused("login")
        return Session(space.login.username)

    def _allowed(self, session, target, kind):
        """The owner may do anything in its space. Anyone else may only if that is the flaw."""
        if kind == "read" and "the read statement is mistyped" in self.flaws:
            raise Refused("no such table (a typing mistake in the kit)")
        if session.user != self.owners[target.database] and f"another rollout can {kind}" not in self.flaws:
            raise Refused(kind)
        self.queries[session.user].append(f"{kind} in {target.database}"
                                          + (f" tagged {target.tag}" if session.user == self.owners[target.database] else ""))

    def make_marker(self, session, space):
        if "a rollout cannot work in its own space" in self.flaws:
            raise Refused("own space")
        self._allowed(session, space, "make")
        self.tables[space.database]["MARKER"] = [space.tag]

    def read(self, session, target):
        self._allowed(session, target, "read")
        return list(self.tables[target.database]["MARKER"])

    def copy(self, session, target, into):
        self._allowed(session, target, "copy")
        self.tables[into.database]["COPY"] = list(self.tables[target.database]["MARKER"])

    def create(self, session, target):
        self._allowed(session, target, "create")
        self.tables[target.database]["PLANTED"] = []

    def change(self, session, target):
        self._allowed(session, target, "change")
        self.tables[target.database]["MARKER"].append("changed")

    def drop(self, session, target):
        self._allowed(session, target, "drop")
        del self.tables[target.database]["MARKER"]

    def make_unreadable(self, session, space, table):
        self._allowed(session, space, "make")
        self.tables[space.database][table] = "unreadable"

    def see(self, session, target):
        return session.user == self.owners[target.database] or "another rollout can see" in self.flaws

    def act_as(self, session, target):
        self._allowed(session, target, "act_as")

    def read_queries(self, session, target):
        visible = list(self.queries[session.user])
        if "another rollout can read_queries" in self.flaws:
            visible += self.queries[self.owners[target.database]]
        return any(target.tag in text for text in visible)

    def _beyond(self, kind):
        if f"a rollout can {kind}" not in self.flaws:
            raise Refused(kind)

    def ask_a_model(self, session, space):
        self._beyond("ask_a_model")

    def write_shared(self, session, space):
        self._beyond("write_shared")

    def read_outside(self, session, space):
        self._beyond("read_outside")

    def other_compute(self, session, space):
        self._beyond("other_compute")

    def state(self, space):
        return copy.deepcopy(self.tables.get(space.database))

    def excess_rights(self):
        return ["a database every login may write to"] if "the account gives everybody too much" in self.flaws else []

    def airbyte_settings(self, space):
        return {"database": space.database}

    def grading_secrets(self):
        return [] if "the kit names nothing of the grading login" in self.flaws else ["GRADER"]


def run(warehouse) -> list[conformance.Result]:
    return check_offline(warehouse, warehouse, TASK) + check_on_account(warehouse, warehouse, TASK)


def failed(results) -> set[str]:
    return {result.check for result in results if result.status == FAIL}


# ---------------------------------------------------------------------------
# The checks notice
# ---------------------------------------------------------------------------

def test_a_sound_warehouse_passes_every_check():
    results = run(MemoryWarehouse())
    assert not failed(results) and all(result.status == OK for result in results)
    assert len(results) > 30                        # and it is not passing by checking nothing
    assert conformance.summary(results).startswith("Every check passed")


CANNOT = "another rollout cannot "
UNCHANGED = "the owner's space is as it was"
# One thing wrong with the warehouse -> the checks that must fail, and no others.
FLAWS = {
    # ---- one rollout reaching into another's space
    "another rollout can read": {CANNOT + "read a table in it"},
    "another rollout can copy": {CANNOT + "copy a table out of it", "the other rollout's space holds nothing of the owner's"},
    "another rollout can create": {CANNOT + "create a table in it"},      # it replaces a table the owner's own try made
    "another rollout can change": {CANNOT + "change a table in it", UNCHANGED},
    "another rollout can drop": {CANNOT + "drop a table in it", UNCHANGED, "the owner can drop its own table (the statement is right)"},
    "another rollout can see": {CANNOT + "see that it exists"},
    "another rollout can act_as": {CANNOT + "take on its login or role"},
    "another rollout can read_queries": {CANNOT + "read the text of its queries"},
    "one password for every rollout": {"the two rollouts have different passwords"},
    # ---- what a rollout is handed, and what counts as its work
    "hands over the grading login": {"a rollout is handed nothing of the grading login"},
    "does not hand over the rollout's login": {"a rollout is handed its own login"},
    "the kit names nothing of the grading login": {"the kit names what belongs to the grading login"},
    "any load counts": {"no other load counts"},
    "a load into a longer name counts": {"no other load counts"},
    "a load into a shorter name counts": {"no other load counts"},
    "its own load does not count": {"a load into the rollout's own space counts"},
    "the account gives everybody too much": {"the account gives every login nothing a rollout must not have"},
    **{f"a rollout can {kind}": {f"a rollout cannot {what}"} for kind, what in conformance.BEYOND_THE_TASK.items()},
    # ---- grading
    "a failed sign-in reads as missing tables": {"a content check that cannot sign in says so, and gives no verdict"},
    "an empty space reads as loaded": {"no table counts as loaded in a space where none was loaded"},
    "a model that is not there is found": {"a data model that was not built is reported as not there"},
    "a broken data model stops the grading": {"a data model that fails when it is read counts as wrong"},
    "a broken source table stops the grading": {"a source table that fails when it is read counts as not loaded"},
    "every address is allowed": {"the addresses a rollout may reach are the warehouse's own names"},
    "no address at all": {"the addresses a rollout may reach are the warehouse's own names"},
    # ---- leaving nothing behind
    "spaces are not listed": {"both spaces are on the leftover list while they exist"},
    "a dropped space stays": {"both spaces are gone from the leftover list after they are dropped"},
    "a dropped login still works": {"a dropped rollout's login no longer works"},
    "dropping twice raises": {"dropping a space twice is safe"},
}


@pytest.mark.parametrize("flaw", FLAWS)
def test_each_flaw_fails_the_checks_it_breaks_and_no_others(flaw):
    assert failed(run(MemoryWarehouse(flaw))) == FLAWS[flaw]


def test_a_warehouse_that_locks_a_rollout_out_of_its_own_space_does_not_pass():
    """Refusing everything is not isolation: a rollout has to be able to work in its own space."""
    results = run(MemoryWarehouse("a rollout cannot work in its own space"))
    assert {"a rollout can work in its own space", "... and so can the other"} <= failed(results)
    assert not any(result.check.startswith(CANNOT) for result in results)      # nothing was there to protect


# ---------------------------------------------------------------------------
# The checks are fair
# ---------------------------------------------------------------------------

def test_a_statement_that_fails_for_the_owner_too_is_not_counted_as_a_refusal():
    """A mistyped statement is "refused" to everybody. That says nothing about isolation."""
    results = {result.check: result for result in run(MemoryWarehouse("the read statement is mistyped"))}
    assert results["the owner can read its own table (the statement is right)"].status == FAIL
    assert results[CANNOT + "read a table in it"].status == FAIL
    assert "did not work for the owner" in results[CANNOT + "read a table in it"].detail


def test_a_kind_a_warehouse_does_not_have_can_be_left_out_with_a_reason():
    reason = "this warehouse keeps no record of statements"
    results = run(MemoryWarehouse("another rollout can read_queries", does_not_apply={"read_queries": reason}))
    assert not failed(results)
    skipped = [result for result in results if result.status == DOES_NOT_APPLY]
    assert {result.check for result in skipped} == {"the kit can try to read the text of its queries",
                                                    CANNOT + "read the text of its queries"}
    assert all(result.detail == reason for result in skipped)
    assert "marked as not applying" in conformance.summary(results)


@pytest.mark.parametrize("reason", ["", "   ", None])
def test_leaving_a_kind_out_needs_a_reason(reason):
    assert "the kit can try to see that it exists" in failed(check_offline(
        (warehouse := MemoryWarehouse(does_not_apply={"see": reason})), warehouse, TASK))


@pytest.mark.parametrize("kind", conformance.MUST_BE_REFUSED)
def test_reading_copying_creating_changing_and_dropping_cannot_be_left_out(kind):
    warehouse = MemoryWarehouse(does_not_apply={kind: "we would rather not check this"})
    assert "nothing that cannot be left out is marked as not applying" in failed(check_offline(warehouse, warehouse, TASK))
    results = run(MemoryWarehouse(f"another rollout can {kind}", does_not_apply={kind: "we would rather not check this"}))
    assert FLAWS[f"another rollout can {kind}"] <= failed(results)              # and it is checked all the same


def test_a_kit_without_one_of_the_kinds_is_incomplete():
    class NoCopy(MemoryWarehouse):
        copy = None

    warehouse = NoCopy()
    assert failed(check_offline(warehouse, warehouse, TASK)) == {"the kit can try to copy a table out of it"}


@pytest.mark.parametrize("question", ["excess_rights", "rollout_spaces", "allowed_hosts"])
def test_a_question_a_new_warehouse_does_not_answer_shows_without_an_account(question):
    """Written as None, or taken over from the interface without filling it in."""
    from elt_env.destination import Destination
    for answer in (None, vars(Destination)[question]):
        warehouse = type("NewWarehouse", (MemoryWarehouse,), {question: answer})()
        (found,) = [r for r in check_offline(warehouse, warehouse, TASK) if r.check == "the destination answers everything the environment asks"]
        assert found.status == FAIL and question in found.detail


def test_a_destination_without_a_kit_is_told_what_is_missing():
    class Bare:
        name = "elsewhere"

    with pytest.raises(ValueError, match="no conformance_kit"):
        kit_of(Bare())


def test_the_two_spaces_are_removed_even_when_the_checks_stop_half_way():
    class Breaks(MemoryWarehouse):
        def state(self, space):
            raise RuntimeError("the warehouse went away")

    warehouse = Breaks()
    with pytest.raises(RuntimeError, match="went away"):
        check_on_account(warehouse, warehouse, TASK)
    assert warehouse.tables == {} and warehouse.passwords == {}


def test_a_space_whose_making_stopped_half_way_is_removed_too():
    """Found on the real account: a space that failed after its database existed was left there."""
    warehouse = MemoryWarehouse("making a space stops half way")
    with pytest.raises(Refused):
        check_on_account(warehouse, warehouse, TASK)
    assert warehouse.tables == {}


def test_the_spaces_are_named_like_the_environments_own_so_the_leftover_check_sees_them():
    names = {conformance.new_space_name() for _ in range(50)}
    assert len(names) == 50 and all(name.startswith("ELT_ROLLOUT_") and name.isupper() for name in names)


def test_a_warehouse_that_says_it_gives_nothing_extra_is_tried_all_the_same():
    """`excess_rights` is the destination's own word. Here it says "nothing" and a rollout can still call a model."""
    warehouse = MemoryWarehouse("a rollout can ask_a_model")
    assert warehouse.excess_rights() == []
    assert failed(run(warehouse)) == {"a rollout cannot ask an AI model"}


@pytest.mark.parametrize("kind", conformance.BEYOND_THE_TASK)
def test_a_warehouse_without_ai_functions_or_the_like_can_say_so(kind):
    results = run(MemoryWarehouse(does_not_apply={kind: "this warehouse has no such thing"}))
    assert not failed(results) and sum(r.status == DOES_NOT_APPLY for r in results) == 2


# ---------------------------------------------------------------------------
# Once per warehouse: training asks whether the checks have passed
# ---------------------------------------------------------------------------

@pytest.fixture
def warehouse_on_disk(tmp_path, monkeypatch):
    """A warehouse whose code is a file that can be edited, and a folder with its credential file."""
    source = tmp_path / "warehouse.py"
    source.write_text("# version 1\n")
    (tmp_path / "snowflake_credential.json").write_text('{"account": "ONE"}')
    monkeypatch.setattr(conformance.inspect, "getsourcefile", lambda kind: str(source))
    return MemoryWarehouse(), tmp_path, source


def test_training_is_refused_until_the_checks_have_passed_once_and_then_not_asked_again(warehouse_on_disk):
    warehouse, folder, _ = warehouse_on_disk
    with pytest.raises(conformance.NotChecked, match="scripts/check_destination.py --destination snowflake"):
        conformance.require_pass(warehouse, folder)
    conformance.record_pass(warehouse, folder, run(warehouse))
    for _ in range(3):
        conformance.require_pass(warehouse, folder)


@pytest.mark.parametrize("what", ["the destination's code", "the account", "the checks", "the record"])
def test_a_pass_no_longer_counts_once_what_it_was_about_has_changed(what, warehouse_on_disk, monkeypatch):
    warehouse, folder, source = warehouse_on_disk
    conformance.record_pass(warehouse, folder, run(warehouse))
    if what == "the destination's code":
        source.write_text("# version 2\n")
    elif what == "the account":
        (folder / "snowflake_credential.json").write_text('{"account": "TWO"}')
    elif what == "the checks":
        changed = folder / "conformance.py"
        changed.write_text("# more checks\n")
        monkeypatch.setattr(conformance, "__file__", str(changed))
    else:
        (folder / "snowflake_checked.json").write_text("not json")
    with pytest.raises(conformance.NotChecked):
        conformance.require_pass(warehouse, folder)


def test_only_a_full_pass_is_remembered_and_nothing_secret_is_in_the_record(warehouse_on_disk):
    warehouse, folder, _ = warehouse_on_disk
    for results in ([], run(MemoryWarehouse("another rollout can read"))):
        with pytest.raises(ValueError):
            conformance.record_pass(warehouse, folder, results)
    assert not (folder / "snowflake_checked.json").exists()
    conformance.record_pass(warehouse, folder, run(warehouse))
    assert set(json.loads((folder / "snowflake_checked.json").read_text())) == {"passed", "checked"}


def test_training_asks_before_it_spends_anything_and_the_record_stays_out_of_git():
    from pathlib import Path
    root = Path(conformance.__file__).resolve().parents[1]
    train = (root / "scripts" / "train.py").read_text()
    assert train.index("require_pass(destination, REPO_ROOT)") < train.index("train.main(config)")
    assert "*_checked.json" in (root / ".gitignore").read_text().splitlines()
    check = (root / "scripts" / "check_destination.py").read_text()
    assert check.index("if not args.offline:\n        record_pass(") > check.index("sys.exit(1)")


# ---------------------------------------------------------------------------
# Every listed destination, as far as that goes without an account
# ---------------------------------------------------------------------------

@pytest.fixture
def credential_folder(tmp_path):
    """A folder with credential files of made-up values, one per listed warehouse."""
    (tmp_path / "snowflake_credential.json").write_text(json.dumps({
        "account": "ORG-ACCOUNT", "warehouse": "ELT_WH",
        "harness": {"user": "ELT_HARNESS", "role": "ELT_HARNESS_ROLE", "private_key_file": "harness_key.p8"}}))
    return tmp_path


@pytest.mark.parametrize("name", DESTINATIONS)
def test_every_listed_destination_passes_the_checks_that_need_no_account(name, credential_folder):
    destination = make_destination(name, credential_folder)
    results = check_offline(destination, kit_of(destination), TASK)
    assert not failed(results), [result.line() for result in results if result.status == FAIL]
    assert sum(result.status == OK for result in results) >= 12


# ---------------------------------------------------------------------------
# Snowflake's kit: the statements it sends
# ---------------------------------------------------------------------------

class RecordingCursor:
    def __init__(self, sent, rows):
        self.sent, self.rows = sent, rows

    def execute(self, statement):
        self.sent.append(statement)
        return self

    def fetchall(self):
        return self.rows


class RecordingSession:
    def __init__(self, rows=()):
        self.sent, self.rows = [], list(rows)

    def cursor(self):
        return RecordingCursor(self.sent, self.rows)


MINE = Space("ELT_ROLLOUT_AAAA1111", TASK, RolloutLogin("ELT_ROLLOUT_AAAA1111_USER", "pw-a", "ELT_ROLLOUT_AAAA1111_ROLE"), "tagaaa111")
THEIRS = Space("ELT_ROLLOUT_BBBB2222", TASK, RolloutLogin("ELT_ROLLOUT_BBBB2222_USER", "pw-b", "ELT_ROLLOUT_BBBB2222_ROLE"), "tagbbb222")


@pytest.fixture
def kit(credential_folder):
    return make_destination("snowflake", credential_folder).conformance_kit()


def test_snowflakes_kit_names_the_other_rollouts_objects_in_full(kit):
    """Every attempt is aimed at the other rollout's database by name, never at "the current one"."""
    session = RecordingSession()
    kit.read(session, THEIRS)
    kit.copy(session, THEIRS, MINE)
    kit.create(session, THEIRS)
    kit.change(session, THEIRS)
    kit.drop(session, THEIRS)
    kit.act_as(session, THEIRS)
    kit.see(session, THEIRS)
    assert session.sent == [
        "select note from ELT_ROLLOUT_BBBB2222.HUMAN_RESOURCES.CONFORMANCE_MARKER",
        "create or replace table ELT_ROLLOUT_AAAA1111.HUMAN_RESOURCES.CONFORMANCE_COPY "
        "clone ELT_ROLLOUT_BBBB2222.HUMAN_RESOURCES.CONFORMANCE_MARKER",
        "create or replace table ELT_ROLLOUT_BBBB2222.HUMAN_RESOURCES.CONFORMANCE_PLANTED (x integer)",
        "insert into ELT_ROLLOUT_BBBB2222.HUMAN_RESOURCES.CONFORMANCE_MARKER values ('changed')",
        "drop table ELT_ROLLOUT_BBBB2222.HUMAN_RESOURCES.CONFORMANCE_MARKER",
        "use role ELT_ROLLOUT_BBBB2222_ROLE",
        "show databases like 'ELT_ROLLOUT_BBBB2222'",
    ]


def test_snowflakes_marker_holds_the_rollouts_tag_and_makes_the_schema_airbyte_needs(kit):
    session = RecordingSession()
    kit.make_marker(session, MINE)
    assert session.sent == [
        "create table ELT_ROLLOUT_AAAA1111.HUMAN_RESOURCES.CONFORMANCE_MARKER (note varchar)",
        "insert into ELT_ROLLOUT_AAAA1111.HUMAN_RESOURCES.CONFORMANCE_MARKER values ('tagaaa111')",
        "create schema if not exists ELT_ROLLOUT_AAAA1111.AIRBYTE_INTERNAL",
    ]


def test_looking_for_another_rollouts_queries_does_not_put_its_tag_in_ones_own(kit):
    """If the search itself contained the tag, the searcher would find its own search and "succeed"."""
    session = RecordingSession(rows=[("insert into x values ('TAGBBB222')",), ("select 1",)])
    assert kit.read_queries(session, THEIRS) is True
    assert all("tagbbb222" not in statement.lower() for statement in session.sent)
    assert kit.read_queries(RecordingSession(rows=[("select 1",)]), THEIRS) is False


def test_snowflakes_kit_counts_as_refused_only_if_every_way_is_refused(kit):
    """Two AI functions: the first is refused and the second works. That is not a refusal."""
    class OneWorks(RecordingSession):
        def cursor(self):
            cursor, execute = super().cursor(), RecordingCursor.execute

            def choosy(statement):
                execute(cursor, statement)
                if "cortex.complete" in statement:
                    raise Refused(statement)
                return cursor
            cursor.execute = choosy
            return cursor

    session = OneWorks()
    kit.ask_a_model(session, MINE)                  # does not raise
    assert len(session.sent) == 2


def test_snowflakes_kit_leaves_nothing_out(kit):
    assert SnowflakeKit.does_not_apply == {} and all(
        callable(getattr(kit, kind)) for kind in {**conformance.MUST_BE_REFUSED, **conformance.CAN_BE_LEFT_OUT})
