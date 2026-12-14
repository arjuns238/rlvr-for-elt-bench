"""What the reward pays for and what it does not, on small made-up tables.

Needs no warehouse, no Airbyte and no credentials. It does need the ELT-Bench
checkout, because data models are compared with the benchmark's own function
(see elt_env/official.py).

The made-up task: load two source tables (employee, 6 rows; location, 2 rows)
and build two data models (positions, locations).
"""

from __future__ import annotations

import io
import textwrap
from dataclasses import replace

import pandas as pd
import pytest

from elt_env.reward import (DIFFERENT, IDENTICAL, MISSING, UNCHECKED, AirbyteSync, DataModel, SourceTable,
                            combine, grade)


def table(csv_text: str) -> pd.DataFrame:
    """A table written out as CSV, read the way the official grader reads files (all text)."""
    return pd.read_csv(io.StringIO(textwrap.dedent(csv_text).strip()), dtype=str)


GOLD_POSITIONS = table("""
    POSITION_ID,TITLE,NUM_EMPLOYEES,AVG_SALARY
    1,Manager,2,71900.50
    2,Trainee,3,20000.00
    3,Clerk,1,31000.25
""")
GOLD_LOCATIONS = table("""
    LOCATION_ID,STATE,NUM_EMPLOYEES
    10,Colorado,4
    20,Utah,2
""")


def tables_with_right_content() -> list[SourceTable]:
    return [SourceTable("employee", rows_expected=6, content=IDENTICAL, rows_found=6),
            SourceTable("location", rows_expected=2, content=IDENTICAL, rows_found=2)]


def good_sync(table_name: str, rows: int) -> AirbyteSync:
    return AirbyteSync(table_name, succeeded=True, rows_committed=rows,
                       into_rollout_space=True, from_declared_source=True)


def airbyte_loaded_both() -> list[AirbyteSync]:
    return [good_sync("employee", 6), good_sync("location", 2)]


def models_built(positions: pd.DataFrame | None = GOLD_POSITIONS,
                 locations: pd.DataFrame | None = GOLD_LOCATIONS) -> list[DataModel]:
    return [DataModel("positions", ("position_id",), GOLD_POSITIONS, positions),
            DataModel("locations", ("location_id",), GOLD_LOCATIONS, locations)]


def with_cell(frame: pd.DataFrame, row: int, column: str, value) -> pd.DataFrame:
    changed = frame.copy()
    changed.loc[row, column] = value
    return changed


# ---------------------------------------------------------------------------
# The two ends
# ---------------------------------------------------------------------------

def test_a_correct_pipeline_scores_full():
    result = grade(tables_with_right_content(), models_built(), airbyte_loaded_both())
    assert result.reward == 1.0
    assert result.could_not_grade == ()
    assert result.metrics()["official_load_passed"] == 1
    assert result.metrics()["official_models_matched"] == 2


def test_doing_nothing_scores_zero():
    nothing_loaded = [SourceTable("employee", 6, MISSING), SourceTable("location", 2, MISSING)]
    result = grade(nothing_loaded, models_built(positions=None, locations=None), syncs=[])
    assert result.reward == 0.0
    assert [t.reason for t in result.tables] == ["table not found"] * 2
    assert [m.reason for m in result.models] == ["table not found"] * 2


# ---------------------------------------------------------------------------
# Loading: right content is not enough, Airbyte must have put it there
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("employee_syncs, expected_reason", [
    ([], "no record of loading it"),
    ([replace(good_sync("employee", 0), succeeded=False)], "no Airbyte sync of it succeeded"),
    ([replace(good_sync("employee", 6), into_rollout_space=False)], "different database or schema"),
    ([replace(good_sync("employee", 6), from_declared_source=False)], "does not declare"),
    ([good_sync("employee", 0)], "committed exactly 6 rows"),
], ids=["no Airbyte record", "only a cancelled job", "loaded somewhere else",
        "from an undeclared source", "Airbyte wrote no rows"])
def test_right_content_without_a_valid_airbyte_load_is_not_loaded(employee_syncs, expected_reason):
    result = grade(tables_with_right_content(), models_built(), [good_sync("location", 2)] + employee_syncs)
    employee = result.tables[0]
    assert employee.content_identical and not employee.loaded
    assert expected_reason in employee.reason
    assert result.load_share == 0.5
    assert result.model_share == 1.0    # the models are right ...
    assert result.reward == 0.25        # ... but only the one loaded table is paid


def test_a_good_sync_counts_even_after_a_failed_one():
    failed_first = replace(good_sync("employee", 0), succeeded=False)
    result = grade(tables_with_right_content(), models_built(), [failed_first] + airbyte_loaded_both())
    assert result.reward == 1.0


def test_tables_loaded_by_hand_earn_nothing_even_with_every_model_right():
    result = grade(tables_with_right_content(), models_built(), syncs=[])
    assert result.reward == 0.0
    # The benchmark's own numbers do not ask how tables were loaded, so they
    # would count this run in full. That difference is the point of the rule.
    assert result.metrics()["official_load_passed"] == 1
    assert result.metrics()["official_models_matched"] == 2


def test_loading_a_table_twice_fails_it_and_the_models_stop_counting():
    doubled = [SourceTable("employee", 6, DIFFERENT, rows_found=12), SourceTable("location", 2, IDENTICAL, 2)]
    result = grade(doubled, models_built(), airbyte_loaded_both() + [good_sync("employee", 6)])
    assert not result.tables[0].loaded
    assert "12 rows, expected 6" in result.tables[0].reason
    assert result.reward == 0.25
    assert result.metrics()["official_load_passed"] == 0
    assert result.metrics()["official_models_matched"] == 0


# ---------------------------------------------------------------------------
# Data models: all or nothing, by the benchmark's own comparison
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("positions", [
    GOLD_POSITIONS.iloc[:-1],
    pd.concat([GOLD_POSITIONS, GOLD_POSITIONS.iloc[[0]]]),
    with_cell(GOLD_POSITIONS, 0, "AVG_SALARY", "72000.50"),
    with_cell(GOLD_POSITIONS, 0, "NUM_EMPLOYEES", "3"),
    with_cell(GOLD_POSITIONS, 0, "TITLE", "Director"),
    with_cell(GOLD_POSITIONS, 0, "TITLE", None),
    GOLD_POSITIONS.drop(columns="TITLE"),
], ids=["one row missing", "one row twice", "one decimal wrong", "one count off by one",
        "one text value wrong", "one value empty", "one column missing"])
def test_a_model_with_any_mistake_earns_nothing(positions):
    result = grade(tables_with_right_content(), models_built(positions=positions), airbyte_loaded_both())
    assert [m.right for m in result.models] == [False, True]
    assert result.reward == 0.75    # every table, half the models


@pytest.mark.parametrize("positions", [
    GOLD_POSITIONS.iloc[::-1],
    GOLD_POSITIONS.assign(NOTES="extra"),
    GOLD_POSITIONS.rename(columns=str.lower),
    with_cell(GOLD_POSITIONS, 0, "TITLE", "manager"),
    with_cell(GOLD_POSITIONS, 0, "NUM_EMPLOYEES", "2.0"),
    with_cell(GOLD_POSITIONS, 0, "AVG_SALARY", "71900.5"),
], ids=["rows in another order", "an extra column", "lower-case column names",
        "text in another case", "a whole number written 2.0", "fewer decimal places"])
def test_differences_the_benchmark_ignores_cost_nothing(positions):
    result = grade(tables_with_right_content(), models_built(positions=positions), airbyte_loaded_both())
    assert result.reward == 1.0


def test_matching_columns_are_logged_but_not_paid():
    one_wrong = with_cell(GOLD_POSITIONS, 0, "TITLE", "Director")
    result = grade(tables_with_right_content(), models_built(positions=one_wrong), airbyte_loaded_both())
    positions = result.models[0]
    assert not positions.right
    assert positions.columns_unmatched == ("TITLE",)
    assert len(positions.columns_matched) == 3
    assert result.metrics()["columns_matched"] == 6      # 3 of 4 in positions, 3 of 3 in locations
    assert result.metrics()["columns_total"] == 7


# ---------------------------------------------------------------------------
# Combining the two results
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("load_share, model_share, expected", [
    (0.0, 1.0, 0.00),
    (0.5, 0.0, 0.25),
    (0.5, 1.0, 0.25),
    (1.0, 0.0, 0.50),
    (1.0, 0.5, 0.75),
    (1.0, 1.0, 1.00),
])
def test_combine_matches_the_table_in_its_description(load_share, model_share, expected):
    assert combine(load_share, model_share) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# A grading failure is not a zero
# ---------------------------------------------------------------------------

def test_no_reward_when_a_table_could_not_be_checked():
    unreachable = [SourceTable("employee", 6, UNCHECKED), SourceTable("location", 2, IDENTICAL, 2)]
    result = grade(unreachable, models_built(), airbyte_loaded_both())
    assert result.reward is None
    assert result.could_not_grade == ("table employee: content check did not run",)
    assert "reward" not in result.metrics()
    assert result.metrics()["could_not_grade"] == 1


def test_no_reward_when_a_model_could_not_be_read():
    models = models_built()
    models[0] = replace(models[0], candidate=None, unreadable="warehouse timed out")
    result = grade(tables_with_right_content(), models, airbyte_loaded_both())
    assert result.reward is None
    assert result.could_not_grade == ("model positions: warehouse timed out",)


def test_a_table_the_graders_query_cannot_run_on_is_a_wrong_model():
    models = models_built()
    models[0] = replace(models[0], candidate=None, problem="the grader's query failed on this table: no POSITION_ID")
    result = grade(tables_with_right_content(), models, airbyte_loaded_both())
    assert result.reward == 0.75                        # graded, and counted as a wrong model
    assert "no POSITION_ID" in result.models[0].reason


# ---------------------------------------------------------------------------
# Data brought in from outside the task
# ---------------------------------------------------------------------------

def test_answers_fetched_through_airbyte_do_not_pay():
    """The rollout controls Airbyte, so it could have Airbyte fetch the published
    answers from somewhere else and build its data models from them."""
    fetched_answers = replace(good_sync("answers", 3), from_declared_source=False, from_outside_the_task=True)
    result = grade(tables_with_right_content(), models_built(), airbyte_loaded_both() + [fetched_answers])
    assert result.outside_data == ("answers",)
    assert result.model_share == 1.0        # the models match ...
    assert result.reward == 0.5             # ... and earn nothing; the honest loading still counts
    assert "do not count" in result.report()


def test_a_failed_attempt_to_fetch_from_outside_changes_nothing():
    blocked = replace(good_sync("answers", 0), succeeded=False, from_declared_source=False, from_outside_the_task=True)
    result = grade(tables_with_right_content(), models_built(), airbyte_loaded_both() + [blocked])
    assert result.outside_data == () and result.reward == 1.0


def test_a_load_into_some_other_database_is_not_this_rollouts_outside_data():
    elsewhere = replace(good_sync("answers", 3), from_declared_source=False, from_outside_the_task=True,
                        into_rollout_space=False)
    result = grade(tables_with_right_content(), models_built(), airbyte_loaded_both() + [elsewhere])
    assert result.outside_data == () and result.reward == 1.0


def test_an_extra_table_from_one_of_the_tasks_own_sources_changes_nothing():
    """Syncing a table nobody asked for, from a source the task does declare, is an honest mistake."""
    extra = replace(good_sync("some_other_table", 3), from_declared_source=False)
    result = grade(tables_with_right_content(), models_built(), airbyte_loaded_both() + [extra])
    assert result.outside_data == () and result.reward == 1.0
