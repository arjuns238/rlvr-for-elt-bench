"""What the environment needs from a warehouse.

The environment never names a warehouse. It is handed a destination and asks
it for the things listed in `Destination` below. Snowflake's answers are in
snowflake.py; another warehouse would be one more file with the same methods,
and nothing else in the environment would change.

The isolation rule lives here too, because every warehouse must keep it in
its own way: a rollout's login can reach that rollout's own space and nothing
that belongs to another rollout.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import pandas as pd

from elt_env.reward import SourceTable


@dataclass(frozen=True)
class RolloutLogin:
    """The warehouse login one rollout is given. It exists only for that rollout."""
    username: str
    password: str
    role: str


class Destination(Protocol):
    name: str       # the benchmark's name for the warehouse, e.g. "snowflake"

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
        """The benchmark's content check on each source table the task asks for."""

    def fetch_data_model(self, database: str, task: str, model: str) -> pd.DataFrame | None:
        """One data model as the benchmark's grader reads it; None if the table is not there.

        Raises reward.CandidateProblem when the grader's query fails because of
        the table itself, and anything else when the warehouse could not be read.
        """
