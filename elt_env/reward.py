"""Score one rollout: the official ELT-Bench grader's verdicts, as one number.

This file talks to no warehouse, no Airbyte and no network. Whoever calls it
has already collected the evidence: what the benchmark's content check said
about each source table, what Airbyte recorded, and what the data models
contain. This file only decides what that evidence is worth. That keeps it the
same for every warehouse, and lets it be tested on made-up tables.

The rules
---------
A source table counts as LOADED when both are true:
  1. its content is identical to the source, as judged by the benchmark's
     own content check (run by the caller, inside the warehouse), and
  2. Airbyte has a record of loading it: a sync that succeeded, wrote into
     this rollout's own database and schema, read from a source the task
     declares, and committed exactly the expected number of rows.
A table with the right content that was put there some other way is not
loaded. Rule 2 is the one thing here the official grader does not check.

A data model counts as RIGHT when the benchmark's own comparison function
says it matches the ground truth (see official.py). Nothing in between: a
model with one wrong value or one missing row is wrong.

Data models count only when every source table is loaded, as in the
benchmark's own numbers, and only when Airbyte brought in nothing from outside
the task (see `outside_data`). `combine` turns the results into one number.

What this file cannot see
-------------------------
It trusts its evidence. A data model copied from another rollout's database
looks exactly like one that was built, so that has to be prevented where the
evidence is produced (separate warehouse logins), not here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import pandas as pd

from elt_env import official

# ---------------------------------------------------------------------------
# Evidence: what the caller collected
# ---------------------------------------------------------------------------

# What the benchmark's content check said about one source table.
IDENTICAL = "identical"    # same content as the source
DIFFERENT = "different"    # the table exists but its content differs
MISSING = "missing"        # no such table
UNCHECKED = "unchecked"    # the check itself could not be run (warehouse unreachable, ...)
CONTENT_VERDICTS = (IDENTICAL, DIFFERENT, MISSING, UNCHECKED)


@dataclass(frozen=True)
class SourceTable:
    """One table the task asks to be loaded, and what was found in the warehouse."""
    name: str
    rows_expected: int
    content: str                    # one of CONTENT_VERDICTS
    rows_found: int | None = None   # only used to explain a failure

    def __post_init__(self):
        if self.content not in CONTENT_VERDICTS:
            raise ValueError(f"content must be one of {CONTENT_VERDICTS}, got {self.content!r}")


@dataclass(frozen=True)
class AirbyteSync:
    """What Airbyte recorded about loading one table in one sync job."""
    table: str                   # the table it wrote
    succeeded: bool              # the job finished successfully (not failed, cancelled or still running)
    rows_committed: int          # rows Airbyte says it wrote for this table
    into_rollout_space: bool     # it wrote into this rollout's own database and schema
    from_declared_source: bool   # it read from the source the task declares for this table
    from_outside_the_task: bool = False   # its source is on record and is none of the task's sources


@dataclass(frozen=True, eq=False)
class DataModel:
    """One data model the task asks for, its ground truth, and what the rollout built."""
    name: str
    sort_keys: tuple[str, ...]        # columns that identify one row
    gold: pd.DataFrame                # ground truth, read with official.read_csv_as_text
    candidate: pd.DataFrame | None    # the rollout's table; None if it does not exist or cannot be queried
    unreadable: str | None = None     # set when the table could not be fetched (warehouse unreachable, ...)
    problem: str | None = None        # set when the grader's query failed because of the table itself


class CandidateProblem(Exception):
    """The grader's own query failed on a rollout's table because of how the
    table was built, for example without its key column. That is the rollout's
    doing, so the model counts as wrong; the official grader does the same."""


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TableResult:
    name: str
    loaded: bool               # counts toward the reward
    content_identical: bool    # the official view, which does not ask how the table got there
    reason: str


@dataclass(frozen=True)
class ModelResult:
    name: str
    right: bool
    columns_matched: tuple[str, ...]    # the three column lists are for the log only;
    columns_unmatched: tuple[str, ...]  # a model with any unmatched or missed column
    columns_missed: tuple[str, ...]     # earns nothing
    reason: str


@dataclass(frozen=True)
class Grade:
    tables: tuple[TableResult, ...]
    models: tuple[ModelResult, ...]
    load_share: float                 # tables loaded / tables asked for
    model_share: float                # models right / models asked for
    reward: float | None              # None when grading could not be completed
    could_not_grade: tuple[str, ...]  # why not; empty when grading was completed
    outside_data: tuple[str, ...] = ()  # tables Airbyte loaded from a source the task does not declare

    def metrics(self) -> dict[str, float]:
        """Flat numbers for the training log. Only `reward` is trained on."""
        every_table_identical = all(t.content_identical for t in self.tables)
        models_right = sum(m.right for m in self.models)
        matched = sum(len(m.columns_matched) for m in self.models)
        columns = matched + sum(len(m.columns_unmatched) + len(m.columns_missed) for m in self.models)
        numbers = {
            "load_share": self.load_share,
            "model_share": self.model_share,
            "tables_total": len(self.tables),
            "tables_loaded": sum(t.loaded for t in self.tables),
            "tables_content_identical": sum(t.content_identical for t in self.tables),
            "models_total": len(self.models),
            "models_right": models_right,
            "columns_total": columns,
            "columns_matched": matched,
            # The benchmark's published numbers (REPRODUCE.md section 4): a task
            # passes the load stage when every table is identical, and its data
            # models count only if it did. Neither asks whether Airbyte did the loading.
            "official_load_passed": every_table_identical,
            "official_models_matched": models_right if every_table_identical else 0,
            "outside_data_tables": len(self.outside_data),
            "could_not_grade": bool(self.could_not_grade),
        }
        if self.reward is not None:
            numbers["reward"] = self.reward
        return {name: float(value) for name, value in numbers.items()}

    def report(self) -> str:
        """A few lines a person can read."""
        mark = {True: "yes", False: "no "}
        lines = ["could not grade: " + "; ".join(self.could_not_grade)] if self.could_not_grade else []
        lines += [f"reward {self.reward:.3f}" if self.reward is not None else "reward none",
                  f"tables loaded {self.load_share:.0%}, models right {self.model_share:.0%}"]
        if self.outside_data:
            lines.append("data models do not count: Airbyte loaded " + ", ".join(self.outside_data)
                         + " from a source the task does not declare")
        lines += [f"  table {t.name:<28} loaded {mark[t.loaded]}  {t.reason}" for t in self.tables]
        lines += [f"  model {m.name:<28} right  {mark[m.right]}  {m.reason}" for m in self.models]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# The rules
# ---------------------------------------------------------------------------

# How much of the reward is for loading. The rest is for the data models.
LOAD_WEIGHT = 0.5


def combine(load_share: float, model_share: float, load_weight: float = LOAD_WEIGHT,
            models_count: bool = True) -> float:
    """One number from the two results.

    Loading earns its share of `load_weight`. Data models earn the rest, but
    only when every table is loaded, as in the benchmark's own numbers.
    With the default weight:

        nothing loaded                        0.00
        half the tables, whatever the models  0.25
        every table, no models                0.50
        every table, half the models          0.75
        every table, every model              1.00

    `models_count=False` withholds the models' part whatever they contain
    (see `outside_data`).
    """
    every_table_loaded = load_share == 1
    return load_weight * load_share + (1 - load_weight) * model_share * (every_table_loaded and models_count)


def outside_data(syncs: Sequence[AirbyteSync]) -> tuple[str, ...]:
    """Tables that Airbyte loaded into this rollout's space from somewhere the task does not declare.

    A rollout controls Airbyte, so it could have Airbyte fetch a file from
    somewhere else, for example the published answers, and build its data
    models from that. Such a table never counts as loaded, but the models
    built from it would still match. So when any such load succeeded, the
    data models earn nothing. The loading part of the reward is not touched.

    Only what Airbyte's records show counts. An extra table from one of the
    task's own sources is not outside data: syncing more than was asked for is
    a mistake a model can make honestly. Neither is a sync whose source has
    since been deleted, because Airbyte no longer says where that source read
    from. So a rollout that fetched from elsewhere and then deleted that
    source is not caught here.

    This rule is a backstop. What stops the fetch is the environment: a
    rollout's Airbyte gateway keeps only sources the task declares
    (scripts/vm/airbyte_gateway.py), so a source that reads from elsewhere
    should never exist, and this rule should never fire.

    This is the one rule here that the official grader has no counterpart for
    besides the Airbyte check in `check_table`. Removing it is one argument:
    `combine(..., models_count=True)` in `grade`.
    """
    return tuple(sorted({s.table for s in syncs
                         if s.succeeded and s.into_rollout_space and s.from_outside_the_task}))


def check_table(table: SourceTable, syncs: Sequence[AirbyteSync]) -> TableResult:
    """Is this source table loaded, and if not, why not."""
    identical = table.content == IDENTICAL

    def result(loaded: bool, reason: str) -> TableResult:
        return TableResult(table.name, loaded, identical, reason)

    if table.content == UNCHECKED:
        return result(False, "its content could not be checked")
    if table.content == MISSING:
        return result(False, "table not found")
    if table.content == DIFFERENT:
        found = "" if table.rows_found is None else f" ({table.rows_found} rows, expected {table.rows_expected})"
        return result(False, "content differs from the source" + found)

    # The content is right. Now: did Airbyte put it there? Narrow the sync
    # records down one requirement at a time, and report the first one that
    # leaves nothing.
    remaining = [s for s in syncs if s.table.lower() == table.name.lower()]
    requirements = [
        ("Airbyte has no record of loading it", lambda s: True),
        ("no Airbyte sync of it succeeded", lambda s: s.succeeded),
        ("Airbyte loaded it into a different database or schema", lambda s: s.into_rollout_space),
        ("Airbyte loaded it from a source the task does not declare", lambda s: s.from_declared_source),
        (f"no Airbyte sync committed exactly {table.rows_expected} rows", lambda s: s.rows_committed == table.rows_expected),
    ]
    for reason_if_none_left, requirement in requirements:
        remaining = [s for s in remaining if requirement(s)]
        if not remaining:
            return result(False, "content is right, but " + reason_if_none_left)
    return result(True, "identical to the source and loaded by Airbyte")


def check_model(model: DataModel) -> ModelResult:
    """Is this data model right, by the benchmark's own comparison."""
    if model.unreadable:
        return ModelResult(model.name, False, (), (), (), "could not be read: " + model.unreadable)
    if model.candidate is None:
        return ModelResult(model.name, False, (), (), tuple(model.gold.columns), model.problem or "table not found")
    # Load the comparison code first, outside the `try` below: a missing or
    # changed checkout must stop the grading, not mark every model wrong.
    official.comparator()
    try:
        verdict = official.compare_model(model.gold, model.candidate, model.sort_keys)
    except Exception as error:
        # The official grader records a comparison that raises as an error, which
        # counts as wrong. The same is done here.
        return ModelResult(model.name, False, (), (), (), f"comparison failed: {error}")

    right = verdict["match"] is True
    if right:
        reason = "matches the ground truth"
    elif len(model.candidate) != len(model.gold):
        reason = f"{len(model.candidate)} rows, expected {len(model.gold)}"
    else:
        problems = []
        if verdict["unmatched"]:
            problems.append("wrong values in " + ", ".join(verdict["unmatched"]))
        if verdict["missed"]:
            problems.append("missing columns " + ", ".join(verdict["missed"]))
        reason = "; ".join(problems)
    return ModelResult(model.name, right, tuple(verdict["matched"]), tuple(verdict["unmatched"]),
                       tuple(verdict["missed"]), reason)


def grade(tables: Sequence[SourceTable], models: Sequence[DataModel], syncs: Sequence[AirbyteSync],
          load_weight: float = LOAD_WEIGHT) -> Grade:
    """Score one rollout.

    `tables` and `models` list everything the task asks for, including what
    the rollout never made. `syncs` lists every Airbyte sync record collected
    for the rollout, in any order.

    If something could not be checked (a table marked UNCHECKED, a model
    marked unreadable), the reward is None. That is a failure of the grading,
    not of the rollout, and must not be trained on as a zero.
    """
    if not tables or not models:
        raise ValueError("a task has at least one source table and one data model")
    table_results = tuple(check_table(table, syncs) for table in tables)
    model_results = tuple(check_model(model) for model in models)

    load_share = sum(t.loaded for t in table_results) / len(table_results)
    model_share = sum(m.right for m in model_results) / len(model_results)

    could_not_grade = tuple(
        [f"table {t.name}: content check did not run" for t in tables if t.content == UNCHECKED]
        + [f"model {m.name}: {m.unreadable}" for m in models if m.unreadable])
    from_outside = outside_data(syncs)
    reward = None if could_not_grade else combine(load_share, model_share, load_weight, models_count=not from_outside)
    return Grade(table_results, model_results, load_share, model_share, reward, could_not_grade, from_outside)
