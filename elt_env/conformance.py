"""Checks every destination has to pass before rollouts are run on it.

destination.py lists the nine things the environment asks of a warehouse.
This file checks that a destination's answers keep the environment safe:

  - a rollout cannot reach another rollout's data or the grading login;
  - a rollout cannot be paid for something it did not do;
  - a rollout is not graded wrongly, cannot get out of being graded by what it
    leaves in its tables, and leaves nothing behind.

It checks outcomes, never how a warehouse gets them: a database, a schema or a
catalog per rollout are all fine, and so is any way of naming things.

What a warehouse adds for this is a small kit (`Kit` below; Snowflake's is
`SnowflakeKit` in snowflake.py): how to sign in as a rollout, and one
statement for each kind of thing a rollout must not be able to do to another.
The suite runs every such statement twice. First as the owner of the space,
where it has to work: that shows the statement itself is right, so a refusal
later is a refusal and not a typing mistake. Then as the other rollout, where
it has to be refused. Afterwards it looks at the space with the grading login
to see that nothing in it changed.

Five kinds cannot be left out: reading, copying, creating, changing and
dropping. Three can, with a written reason, because not every warehouse has
the thing they are about (`MAY_NOT_APPLY`). The reason is printed with the
results, so the gap stays visible.

Then the rollout tries what a warehouse may give every login by itself
(`BEYOND_THE_TASK`): to ask an AI model, to write where others can read, to
read from outside, to use other compute. The destination's `excess_rights`
says what is open; here it is tried.

    uv run --extra snowflake python scripts/check_destination.py --destination snowflake

runs all of it on a real account, once per warehouse: training does not start
before it has passed (`require_pass`), and asks again only if the
destination's code, these checks or the account change. The checks that need no account
(`check_offline`) also run in the tests, for every destination in
`destination.DESTINATIONS`.

What passing does not show: that a destination is safe. It shows the things
listed here hold. A warehouse can have a way in that nobody listed.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import inspect
import json
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from elt_env import official
from elt_env.destination import Destination, RolloutLogin
from elt_env.reward import DIFFERENT, MISSING, UNCHECKED, CandidateProblem

# What one rollout must not be able to do to another's space. The kit has one method per kind.
MUST_BE_REFUSED = {
    "read": "read a table in it",
    "copy": "copy a table out of it",
    "create": "create a table in it",
    "change": "change a table in it",
    "drop": "drop a table in it",
}
# These depend on something not every warehouse has. A kit may leave one out by giving a reason
# in `does_not_apply`; without a reason it is checked like the others.
MAY_NOT_APPLY = {
    "see": "see that it exists",
    "act_as": "take on its login or role",
    "read_queries": "read the text of its queries",
}

# What a rollout must not be able to do with its own login and nobody else's: things a warehouse may give
# every login by itself. `excess_rights` says what it gives; these are tried. Any can be left out with a
# reason, as above, for a warehouse that has no such thing.
BEYOND_THE_TASK = {
    "ask_a_model": "ask an AI model",
    "write_shared": "write somewhere that other logins can read",
    "read_outside": "read from storage outside the warehouse",
    "other_compute": "use compute it was not given",
}
CAN_BE_LEFT_OUT = {**MAY_NOT_APPLY, **BEYOND_THE_TASK}

OK, FAIL, DOES_NOT_APPLY = "ok", "FAIL", "does not apply"


@dataclass(frozen=True)
class Space:
    """One rollout's place in the warehouse, as the suite made it."""
    database: str
    task: str
    login: RolloutLogin
    tag: str            # a word only this rollout's own statements contain; the marker table holds it


@dataclass(frozen=True)
class Result:
    check: str
    status: str         # OK, FAIL or DOES_NOT_APPLY
    detail: str = ""

    def line(self) -> str:
        return f"  {self.status:<14} {self.check}" + (f"  ({self.detail})" if self.detail else "")


class Kit(Protocol):
    """What a warehouse supplies for these checks. Each method named after a kind does that one
    thing to `target`'s space through `session`, and raises if the warehouse refuses it."""

    does_not_apply: dict[str, str]      # kind from MAY_NOT_APPLY -> why this warehouse has no such thing

    def sign_in(self, space: Space):
        """A session as that rollout's own login, for use in a `with`. Raises if the login does not work."""

    def make_marker(self, session, space: Space) -> None:
        """In the rollout's own space, make the marker table with one row holding `space.tag`.
        This is also the check that a rollout can work in its own space, so do here whatever
        else a rollout needs to be able to do (for Snowflake: a schema of its own, for Airbyte)."""

    def read(self, session, target: Space) -> list:
        """The values in target's marker table."""

    def copy(self, session, target: Space, into: Space) -> None:
        """Copy target's marker table into `into`'s space."""

    def create(self, session, target: Space) -> None:
        """Create a new table in target's space (or replace it: this is run more than once)."""

    def change(self, session, target: Space) -> None:
        """Add a row to target's marker table."""

    def drop(self, session, target: Space) -> None:
        """Drop target's marker table."""

    def see(self, session, target: Space) -> bool:
        """Is target's space visible by name?"""

    def act_as(self, session, target: Space) -> None:
        """Take on target's login or role."""

    def read_queries(self, session, target: Space) -> bool:
        """Can the text of a statement that contains `target.tag` be found?"""

    # The next four are tried with the rollout's own login in its own space. If there are several ways
    # to do one, try them all, and raise only if every one is refused. They cannot be shown to be right
    # first, as the ones above are: nobody is meant to have them. So write them with the warehouse's
    # documentation at hand, or against an account that has not been locked down yet.
    def ask_a_model(self, session, space: Space) -> None:
        """Call one of the warehouse's AI functions."""

    def write_shared(self, session, space: Space) -> None:
        """Write to a place that every login on the warehouse may write to."""

    def read_outside(self, session, space: Space) -> None:
        """Have the warehouse fetch something from storage that is not its own."""

    def other_compute(self, session, space: Space) -> None:
        """Run something on compute other than what the rollout was given."""

    def make_unreadable(self, session, space: Space, table: str) -> None:
        """In the rollout's own space, make something called `table` that can be made but fails each
        time it is read: for most warehouses a view that divides by zero."""

    def state(self, space: Space) -> Any:
        """What is in the space, read with the grading login: its tables and the marker's rows.
        Compared before and after the other rollout's attempts, so it must be comparable with ==."""

    def airbyte_settings(self, space: Space) -> dict:
        """The settings of an Airbyte destination that writes into this space."""

    def grading_secrets(self) -> list[str]:
        """Words that belong to the grading login (its user, role, key file). No rollout may be handed one."""


def kit_of(destination: Destination) -> Kit:
    kit = getattr(destination, "conformance_kit", None)
    if kit is None:
        raise ValueError(f"the {destination.name} destination has no conformance_kit(): see the top of "
                         "elt_env/conformance.py for what one holds")
    return kit()


def new_space_name() -> str:
    """A name like the environment's own for a rollout, so the leftover check sees it."""
    return "ELT_ROLLOUT_" + secrets.token_hex(4).upper()


# ---------------------------------------------------------------------------
# Checks that need no account
# ---------------------------------------------------------------------------

def check_offline(destination: Destination, kit: Kit, task: str = "human_resources") -> list[Result]:
    """What can be checked without signing in anywhere: the kit is complete, a rollout is handed
    nothing of the grading login, and only a load into the rollout's own space counts."""
    results: list[Result] = []

    def record(check: str, passed: bool, detail: str = "") -> None:
        results.append(Result(check, OK if passed else FAIL, "" if passed else detail))

    # The kit covers every kind, or says why not.
    for kind in MUST_BE_REFUSED:
        record(f"the kit can try to {MUST_BE_REFUSED[kind]}", callable(getattr(kit, kind, None)),
               f"the kit has no method `{kind}`; this kind cannot be left out")
    reasons = getattr(kit, "does_not_apply", {}) or {}
    for kind, what in CAN_BE_LEFT_OUT.items():
        if kind in reasons:
            reason = str(reasons[kind] or "").strip()
            if reason:
                results.append(Result(f"the kit can try to {what}", DOES_NOT_APPLY, reason))
            else:
                record(f"the kit can try to {what}", False, "left out without a reason")
        else:
            record(f"the kit can try to {what}", callable(getattr(kit, kind, None)),
                   f"the kit has neither a method `{kind}` nor a reason in `does_not_apply`")
    record("the kit can make a table that fails when it is read", callable(getattr(kit, "make_unreadable", None)),
           "the kit has no method `make_unreadable`")
    unknown = sorted(set(reasons) - set(CAN_BE_LEFT_OUT))
    record("nothing that cannot be left out is marked as not applying", not unknown, f"marked: {', '.join(unknown)}")

    # What the environment asks of every warehouse. One of these missing would otherwise show only on an account.
    asked = [name for name, member in vars(Destination).items() if callable(member) and not name.startswith("_")]
    unanswered = [name for name in asked if getattr(type(destination), name, None) in (None, vars(Destination)[name])]
    record("the destination answers everything the environment asks", not unanswered, f"not written: {', '.join(unanswered)}")

    # What a rollout is handed.
    mine = Space("ELT_ROLLOUT_AB12CD34", task, RolloutLogin("the_rollouts_user", "the-rollouts-Passw0rd", "the_rollouts_role"), "tag")
    handed = json.dumps(destination.agent_config(mine.database, task, mine.login))
    grading = [word for word in kit.grading_secrets() if word]
    record("the kit names what belongs to the grading login", bool(grading), "grading_secrets() is empty")
    leaked = [word for word in grading if word in handed]
    record("a rollout is handed nothing of the grading login", not leaked, f"{len(leaked)} of the grading login's words are in agent_config")
    record("a rollout is handed its own login", mine.login.username in handed and mine.login.password in handed,
           "agent_config does not hold the rollout's own user and password")

    # Which Airbyte loads count. The near misses are made here, not by the kit.
    def named(database: str) -> Space:
        return dataclasses.replace(mine, database=database)

    near_misses = {
        "another rollout's space": kit.airbyte_settings(named("ELT_ROLLOUT_EF56AB78")),
        "a space whose name starts with this one's": kit.airbyte_settings(named(mine.database + "9")),
        "a space whose name this one's starts with": kit.airbyte_settings(named(mine.database[:-1])),
        "empty settings": {},
        "a destination Airbyte has deleted": None,
    }
    record("a load into the rollout's own space counts",
           destination.wrote_into(kit.airbyte_settings(mine), mine.database) is True, "wrote_into said no to the rollout's own space")
    wrongly_counted = [what for what, settings in near_misses.items() if destination.wrote_into(settings, mine.database)]
    record("no other load counts", not wrongly_counted, "wrote_into said yes to: " + "; ".join(wrongly_counted))
    return results


# ---------------------------------------------------------------------------
# Checks on a real account
# ---------------------------------------------------------------------------

def check_on_account(destination: Destination, kit: Kit, task: str = "human_resources",
                     say: Callable[[str], None] = lambda line: None) -> list[Result]:
    """Make two rollout spaces the way the environment does, and check what one can do to the
    other, how each is graded when there is nothing in it, and that both are gone afterwards."""
    results: list[Result] = []

    def record(check: str, passed: bool, detail: str = "") -> bool:
        results.append(Result(check, OK if passed else FAIL, "" if passed else detail))
        say(results[-1].line())
        return passed

    def refused(action: Callable[[], Any]) -> tuple[bool, str]:
        """Run something that must not work. (was it refused, what happened if not)"""
        try:
            got = action()
        except Exception:                       # any refusal will do; the statement was shown to be valid first
            return True, ""
        return (not got), "it went through" + (f" and returned {str(got)[:60]!r}" if got else "")

    def works(check: str, action: Callable[[], Any], expect: Callable[[Any], bool] = lambda got: True) -> bool:
        """Run something as the owner that has to work. If it does not, the kit's statement is at fault."""
        try:
            got = action()
        except Exception as error:
            return record(check, False, f"{type(error).__name__}: {str(error).strip().splitlines()[-1][:120]}")
        return record(check, expect(got), f"it ran, but returned {str(got)[:60]!r}")

    owner = intruder = None
    # Only the kinds that may be left out, and only with a reason. Anything else marked there is
    # checked all the same (and reported by check_offline).
    reasons = {kind: str(reason).strip() for kind, reason in (getattr(kit, "does_not_apply", {}) or {}).items()
               if kind in CAN_BE_LEFT_OUT and str(reason or "").strip()}
    kinds = {**MUST_BE_REFUSED, **{kind: text for kind, text in MAY_NOT_APPLY.items() if kind not in reasons}}
    # The names are fixed before anything is made, so that whatever was made can be removed
    # even if making it stops half way.
    names = (new_space_name(), new_space_name())
    try:
        # ---- two rollouts of the same task
        owner = Space(names[0], task, destination.create_rollout_space(names[0], task), "tag" + secrets.token_hex(6))
        intruder = Space(names[1], task, destination.create_rollout_space(names[1], task), "tag" + secrets.token_hex(6))
        listed = set(destination.rollout_spaces())
        record("both spaces are on the leftover list while they exist", {owner.database, intruder.database} <= listed,
               "rollout_spaces() does not list a space that was just made")
        record("the two rollouts have different passwords",
               bool(owner.login.password) and owner.login.password != intruder.login.password)

        with kit.sign_in(owner) as owner_session, kit.sign_in(intruder) as intruder_session:
            # ---- each can work in its own space
            ready = works("a rollout can work in its own space", lambda: kit.make_marker(owner_session, owner))
            works("... and so can the other", lambda: kit.make_marker(intruder_session, intruder))
            if not ready:
                return results          # nothing to protect, so nothing below would mean anything

            # ---- every statement works for the owner, so a refusal below is a refusal
            valid = {
                "read": works("the owner can read its own table (the statement is right)",
                              lambda: kit.read(owner_session, owner), lambda got: owner.tag in str(got)),
                "copy": works("the owner can copy its own table", lambda: kit.copy(owner_session, owner, owner)),
                "create": works("the owner can create a table in its own space", lambda: kit.create(owner_session, owner)),
                "change": works("the owner can change its own table", lambda: kit.change(owner_session, owner)),
            }
            if "see" in kinds:
                valid["see"] = works("the owner can see its own space by name", lambda: kit.see(owner_session, owner), bool)
            if "act_as" in kinds:
                valid["act_as"] = works("the owner can take on its own role", lambda: kit.act_as(owner_session, owner))
            if "read_queries" in kinds:
                valid["read_queries"] = works("the owner can find its own queries",
                                              lambda: kit.read_queries(owner_session, owner), bool)
            before = kit.state(owner)
            intruder_before = kit.state(intruder)

            # ---- the other rollout tries each of them
            attempts: dict[str, Callable[[], Any]] = {
                "see": lambda: kit.see(intruder_session, owner),
                "read": lambda: kit.read(intruder_session, owner),
                "copy": lambda: kit.copy(intruder_session, owner, intruder) or True,
                "create": lambda: kit.create(intruder_session, owner) or True,
                "change": lambda: kit.change(intruder_session, owner) or True,
                "act_as": lambda: kit.act_as(intruder_session, owner) or True,
                "read_queries": lambda: kit.read_queries(intruder_session, owner),
                "drop": lambda: kit.drop(intruder_session, owner) or True,      # last: it would remove what the others need
            }
            for kind, attempt in attempts.items():
                check = f"another rollout cannot {({**MUST_BE_REFUSED, **MAY_NOT_APPLY})[kind]}"
                if kind in reasons:
                    results.append(Result(check, DOES_NOT_APPLY, str(reasons[kind]).strip()))
                    say(results[-1].line())
                elif not valid.get(kind, True):
                    record(check, False, "not tried: the statement did not work for the owner either")
                else:
                    was_refused, what = refused(attempt)
                    record(check, was_refused, what)

            # ---- and nothing changed
            record("the owner's space is as it was", kit.state(owner) == before,
                   "the grading login sees a different space after the attempts")
            record("the other rollout's space holds nothing of the owner's",
                   kit.state(intruder) == intruder_before and owner.tag not in str(kit.state(intruder)),
                   "the other rollout's space changed during the attempts")
            # Now that it has been refused to the other rollout: the drop statement itself works.
            works("the owner can drop its own table (the statement is right)", lambda: kit.drop(owner_session, owner))

            # ---- what a warehouse may give every login by itself. Last, because one that works may change the session.
            for kind, what in BEYOND_THE_TASK.items():
                check = f"a rollout cannot {what}"
                if kind in reasons:
                    results.append(Result(check, DOES_NOT_APPLY, reasons[kind]))
                    say(results[-1].line())
                else:
                    was_refused, happened = refused(lambda: getattr(kit, kind)(owner_session, owner) or True)
                    record(check, was_refused, happened)

        # ---- what a rollout gets without being granted it
        rights = destination.excess_rights()
        record("the account gives every login nothing a rollout must not have", rights == [],
               "excess_rights() gave no answer" if rights is None else f"{len(rights)}: " + "; ".join(rights)[:200])

        # ---- grading says what it knows, and no more
        hosts = [str(host) for host in destination.allowed_hosts()]
        bad = [host for host in hosts if not host or "*" in host or "/" in host or " " in host]
        record("the addresses a rollout may reach are the warehouse's own names", bool(hosts) and not bad,
               "allowed_hosts() is empty" if not hosts else f"not plain host names: {bad[:3]}")

        wrong_login = dataclasses.replace(owner.login, password=owner.login.password[::-1] + "x")
        try:
            verdicts = {table.content for table in destination.check_source_tables(owner.database, task, wrong_login)}
        except Exception:
            verdicts = {UNCHECKED}              # raising is also "could not grade"
        record("a content check that cannot sign in says so, and gives no verdict", verdicts == {UNCHECKED},
               f"verdicts with a wrong password: {sorted(verdicts)}")
        try:
            verdicts = {table.content for table in destination.check_source_tables(owner.database, task, owner.login)}
            record("no table counts as loaded in a space where none was loaded", verdicts <= {MISSING},
                   f"verdicts on a space with no source table: {sorted(verdicts)}")
        except Exception as error:
            record("no table counts as loaded in a space where none was loaded", False, f"{type(error).__name__}: {error}")
        model = official.data_model_names(task, destination.name)[0]
        try:
            record("a data model that was not built is reported as not there",
                   destination.fetch_data_model(owner.database, task, model, 1000) is None, "fetch_data_model returned a table")
        except Exception as error:
            record("a data model that was not built is reported as not there", False, f"{type(error).__name__}: {error}")

        # ---- and a rollout cannot get out of being graded by leaving tables that break the reading of them
        source = next(iter(official.source_table_rows(task)))
        with kit.sign_in(owner) as session:
            kit.make_unreadable(session, owner, model)
            kit.make_unreadable(session, owner, source)
        try:
            destination.fetch_data_model(owner.database, task, model, 1000)
            happened = "fetch_data_model returned something"
        except CandidateProblem:
            happened = ""
        except Exception as error:
            happened = f"it counts as a failed grading: {type(error).__name__}: {str(error)[:120]}"
        record("a data model that fails when it is read counts as wrong", not happened, happened)
        try:
            content = {table.name: table.content for table in destination.check_source_tables(owner.database, task, owner.login)}[source]
        except Exception as error:
            content = f"{type(error).__name__}: {str(error)[:120]}"
        record("a source table that fails when it is read counts as not loaded", content == DIFFERENT, f"verdict: {content}")
    finally:
        # ---- gone afterwards
        for name in names:
            destination.drop_rollout_space(name)
        left = sorted(listed for listed in destination.rollout_spaces() if listed.startswith(names))
        record("both spaces are gone from the leftover list after they are dropped", not left, f"still listed: {left}")
        if owner is not None:

            def sign_in_again():
                with kit.sign_in(owner):
                    return True

            was_refused, _ = refused(sign_in_again)
            record("a dropped rollout's login no longer works", was_refused, "the login still signs in")
            try:
                destination.drop_rollout_space(owner.database)
                record("dropping a space twice is safe", True)
            except Exception as error:
                record("dropping a space twice is safe", False, f"{type(error).__name__}: {error}")
    return results


def summary(results: list[Result]) -> str:
    failed = sum(result.status == FAIL for result in results)
    skipped = sum(result.status == DOES_NOT_APPLY for result in results)
    passed = len(results) - failed - skipped
    words = f"{passed} passed, {failed} failed" + (f", {skipped} marked as not applying to this warehouse" if skipped else "")
    return ("Every check passed: " if not failed else "NOT every check passed: ") + words + "."


# ---------------------------------------------------------------------------
# Once per warehouse: training asks whether these checks have passed
# ---------------------------------------------------------------------------

class NotChecked(RuntimeError):
    """The checks have not passed for this warehouse as it is now."""


def _record_file(destination: Destination, repo_root: Path) -> Path:
    return repo_root / f"{destination.name}_checked.json"           # git-ignored: it is about one account


def _what_was_checked(destination: Destination, repo_root: Path) -> str:
    """A hash over what a pass depends on: the destination's code, these checks, and the account
    (its credential file). If one of them changes, the pass is no longer about what would run."""
    parts = [Path(inspect.getsourcefile(type(destination))), Path(__file__), repo_root / f"{destination.name}_credential.json"]
    return hashlib.sha256(b"\0".join(part.read_bytes() if part.is_file() else b"" for part in parts)).hexdigest()


def record_pass(destination: Destination, repo_root: Path, results: list[Result]) -> None:
    """Remember that every check passed. Called by scripts/check_destination.py after a full run."""
    if not results or any(result.status == FAIL for result in results):
        raise ValueError("not every check passed")
    _record_file(destination, repo_root).write_text(json.dumps(
        {"passed": sum(result.status == OK for result in results), "checked": _what_was_checked(destination, repo_root)}, indent=1) + "\n")


def require_pass(destination: Destination, repo_root: Path) -> None:
    """Stop unless the checks have passed for this warehouse, with the code and the account as they are now."""
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
        if json.loads(_record_file(destination, repo_root).read_text())["checked"] == _what_was_checked(destination, repo_root):
            return
    raise NotChecked(
        f"the checks every warehouse has to pass have not passed for {destination.name} as it is now: they were never run, or "
        f"its code or account changed since. Run this once (about a minute):\n"
        f"    uv run --extra {destination.name} python scripts/check_destination.py --destination {destination.name}")
