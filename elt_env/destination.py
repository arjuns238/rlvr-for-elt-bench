"""What the environment needs from a warehouse.

The environment never names a warehouse. It is handed a destination and asks
it for the things listed in `Destination` below. Snowflake's answers are in
snowflake.py. Another warehouse is:

  - one more file with the same methods (the large part);
  - one line in `make_destination` below, which is where every script gets
    its destination from a `--destination` name;
  - the benchmark's content check for it, pinned in official.py after it has
    been read and run;
  - its own account set-up, as scripts/snowflake/ and
    scripts/vm/push_snowflake_credential.sh are Snowflake's. That includes
    taking back what the warehouse gives every login by itself
    (scripts/<name>/lock_down.sql). Which rights those are differs from
    warehouse to warehouse; that the question is asked does not
    (`excess_rights`);
  - a kit for the checks every destination has to pass (conformance.py): how
    to sign in as a rollout, and one statement for each thing a rollout must
    not be able to do to another's space. `scripts/check_destination.py` runs
    those checks on the real account, and a destination should not be used
    for rollouts before it passes them.

Everything else takes the warehouse's name and follows the benchmark's own
naming for it: the task files (elt-bench/<name>/), the input folders on the VM,
the API connector's version, the ground truth (gt_<name>/).

The isolation rule lives here too, because every warehouse must keep it in
its own way: a rollout's login can reach that rollout's own space and nothing
that belongs to another rollout.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd

from elt_env.reward import SourceTable

logger = logging.getLogger(__name__)


class WarehouseIsOpen(RuntimeError):
    """A rollout's login would be able to do more on the warehouse than the task needs, or the
    destination does not say what it would be able to do."""


def refuse_excess_rights(destination: Destination) -> None:
    """Ask a destination its `excess_rights` and stop unless it answers that there are none.

    No answer is not "none": a destination that lacks the method, or returns nothing, is refused too.
    For an account whose owner will not change it, ELT_ACCEPT_OPEN_ACCOUNT=1 goes on with a warning;
    that covers rights that were named, not a question that was left open.
    """
    ask = getattr(destination, "excess_rights", None)
    rights = ask() if callable(ask) else None
    if not isinstance(rights, list):
        raise WarehouseIsOpen(f"the {destination.name} destination does not say what every login on that warehouse can do "
                              f"(excess_rights, see {Path(__file__).name}), so no rollout is started on it")
    if not rights:
        return
    message = f"a rollout's login on {destination.name} could do more than the task needs: " + "; ".join(rights)
    if os.environ.get("ELT_ACCEPT_OPEN_ACCOUNT") == "1":
        logger.warning("%s. Going on, because ELT_ACCEPT_OPEN_ACCOUNT=1 is set.", message)
        return
    raise WarehouseIsOpen(message + f". The account's owner can take that back once (scripts/{destination.name}/lock_down.sql), "
                                    "or set ELT_ACCEPT_OPEN_ACCOUNT=1 to run rollouts all the same.")


@dataclass(frozen=True)
class RolloutLogin:
    """The warehouse login one rollout is given. It exists only for that rollout."""
    username: str
    password: str
    role: str


class Destination(Protocol):
    name: str       # the benchmark's name for the warehouse, e.g. "snowflake"

    def excess_rights(self) -> list[str]:
        """What a rollout's login could do on this warehouse that the task does not need, one line each;
        an empty list if nothing. Warehouses give every login some rights by themselves, whatever it is
        granted: to write somewhere all logins can, to use models or compute, to read from outside.
        The environment asks this before it makes anything, and makes nothing unless the answer is []."""

    def create_rollout_space(self, database: str, task: str) -> RolloutLogin:
        """Make an empty, private place for one rollout, and a login that can reach only it."""

    def drop_rollout_space(self, database: str) -> None:
        """Remove the place and its login. Safe to call for something that is already gone."""

    def agent_config(self, database: str, task: str, login: RolloutLogin) -> dict:
        """The values to set in the task's config.yaml so the rollout works in its own space,
        nested the way that file is: e.g. {"snowflake": {"config": {"database": ..., ...}}}."""

    def wrote_into(self, airbyte_destination: dict | None, database: str) -> bool:
        """Does an Airbyte destination with these settings write into this rollout's space?
        (`None`: Airbyte no longer has the settings, because the destination was deleted.)"""

    def allowed_hosts(self) -> list[str]:
        """The warehouse's own addresses: what a rollout and Airbyte must be able to reach."""

    def rollout_spaces(self) -> list[str]:
        """The rollout places that exist right now (to check that nothing was left behind)."""

    def check_source_tables(self, database: str, task: str, login: RolloutLogin) -> list[SourceTable]:
        """The benchmark's content check on each source table the task asks for.

        `login` is the rollout's. The rollout is over when this is asked, so stop what that login
        still has running.

        A table that is there but cannot be read because of how the rollout made it is DIFFERENT.
        UNCHECKED is for a check that could not be run whatever the rollout did."""

    def fetch_data_model(self, database: str, task: str, model: str, most_rows: int) -> pd.DataFrame | None:
        """One data model as the benchmark's grader reads it; None if the table is not there.

        Raises reward.CandidateProblem when it cannot be read because of how the rollout made it: the
        query fails on it, takes too long, or it has more than `most_rows` rows. Raises anything else only
        when the warehouse could not be read whatever the rollout did: that rollout is then not graded and
        left out of its group, and a rollout must not be able to bring that about itself.
        """


# The warehouses a real destination has been written for. The benchmark also has
# "databricks" and "redshift"; the tests run the environment under those names with
# a stand-in destination, but no real destination exists for them here.
DESTINATIONS = ("snowflake",)


def make_destination(name: str, repo_root: Path) -> Destination:
    """The real destination for a warehouse name. Its credential file is `<name>_credential.json`
    in `repo_root`, which git ignores. The import is inside so that a warehouse's own
    packages are needed only when that warehouse is used."""
    if name == "snowflake":
        from elt_env.snowflake import SnowflakeDestination
        return SnowflakeDestination(repo_root / "snowflake_credential.json")
    raise ValueError(f"no destination has been written for {name!r} (have: {', '.join(DESTINATIONS)}). "
                     f"See the top of {Path(__file__).name} for what one needs.")


def ground_truth_dir(name: str, repo_root: Path) -> Path:
    """Where scripts/download_ground_truth.py puts a warehouse's ground truth (the benchmark's gt_<name>/)."""
    return repo_root / "ground_truth" / f"gt_{name}"
