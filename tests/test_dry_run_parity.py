"""Does the reward agree with the official grader on the real dry run?

On 2026-12-13 one official task, human_resources, was solved by hand on the
real stack and graded with the benchmark's own evaluators. Their output files,
the two data-model tables they exported, and Airbyte's job records were saved
under runs/dry_run_human_resources/vm_records/.

These tests feed those saved files to the reward and check that it reaches the
same verdicts. They need no warehouse and no VM.

The saved records and the ground-truth files are kept out of git, so on a
fresh clone these tests are skipped.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from elt_env import official
from elt_env.reward import (DIFFERENT, IDENTICAL, MISSING, UNCHECKED, AirbyteSync, DataModel, SourceTable,
                            check_model, grade)

REPO_ROOT = Path(__file__).resolve().parents[1]
RECORDS = REPO_ROOT / "runs" / "dry_run_human_resources" / "vm_records"
GROUND_TRUTH = REPO_ROOT / "ground_truth" / "gt_snowflake" / "human_resources"
TASK = "human_resources"

pytestmark = pytest.mark.skipif(
    not (RECORDS.is_dir() and GROUND_TRUTH.is_dir()),
    reason="the dry run's saved records and ground truth are not in git")

# How the official content check (eva_stage1_stored.py) words its verdicts.
OFFICIAL_CONTENT_STATUS = {"identical": IDENTICAL, "identical_via_json": IDENTICAL,
                           "different": DIFFERENT, "missing_in_run": MISSING}


def source_tables(grade_folder: str) -> list[SourceTable]:
    """The official content check's saved verdict for each source table."""
    saved = json.loads((RECORDS / grade_folder / "stage1_stored.json").read_text())["tables"][TASK]
    return [SourceTable(name, rows_expected=rows, rows_found=saved[name].get("run_rows"),
                        content=OFFICIAL_CONTENT_STATUS.get(saved[name]["status"], UNCHECKED))
            for name, rows in official.source_table_rows(TASK).items()]


def data_models() -> list[DataModel]:
    """Each data model as the official grader exported it, next to its ground truth."""
    exported = RECORDS / "official_grade" / TASK
    return [DataModel(name, tuple(official.sort_keys(TASK, name)), gold=gold,
                      candidate=official.read_csv_as_text(exported / f"{name}.csv"))
            for name, gold in official.ground_truth_models(GROUND_TRUTH).items()]


def airbyte_syncs() -> list[AirbyteSync]:
    """Airbyte's saved job records, one per sync job.

    The saved records say which table each job loaded, whether it succeeded
    and how many rows it committed. They do NOT say where the job wrote or
    which source it read: that was not saved. Both are set to True here by
    hand, so these tests do not exercise those two requirements on real data.
    """
    folder = RECORDS / "airbyte_records"
    table_of_connection = {row[0]: row[4] for row in csv.reader(open(folder / "connections.tsv"), delimiter="\t")}
    connection_of_job = {row[0]: row[1] for row in csv.reader(open(folder / "jobs.tsv"), delimiter="\t")}
    syncs = []
    for path in sorted(folder.glob("job_*.json")):
        record = json.loads(path.read_text())
        table = table_of_connection[connection_of_job[str(record["job"]["id"])]]
        last_attempt = record["attempts"][-1]
        committed = sum(stream["stats"]["recordsCommitted"] for stream in last_attempt["streamStats"] or []
                        if stream["streamName"] == table)
        syncs.append(AirbyteSync(table, succeeded=record["job"]["status"] == "succeeded",
                                 rows_committed=committed, into_rollout_space=True, from_declared_source=True))
    return syncs


def test_each_data_model_gets_the_official_verdict():
    saved = json.loads((RECORDS / "official_grade" / "stage2.json").read_text())[TASK]
    models = data_models()
    assert {m.name for m in models} == set(saved)
    for model in models:
        ours, theirs = check_model(model), saved[model.name]
        assert ours.right == theirs["match"]
        assert list(ours.columns_matched) == theirs["matched"]
        assert list(ours.columns_unmatched) == theirs["unmatched"]
        assert list(ours.columns_missed) == theirs["missed"]


def test_the_dry_run_scores_full():
    syncs = airbyte_syncs()
    # Four jobs were saved: the employee sync that was stuck and cancelled, then one good sync per table.
    assert sorted((s.table, s.succeeded, s.rows_committed) for s in syncs) == [
        ("employee", False, 0), ("employee", True, 25), ("location", True, 8), ("position", True, 4)]

    result = grade(source_tables("official_grade"), data_models(), syncs)
    print("\n" + result.report())
    assert result.reward == 1.0

    official_task = json.loads((RECORDS / "official_grade" / "stage1_stored.json").read_text())["tasks"][TASK]
    assert result.metrics()["official_load_passed"] == official_task["passed"]
    assert result.metrics()["official_models_matched"] == 2


def test_after_the_second_employee_sync_the_load_fails():
    """The employee table was then synced a second time, which doubled its rows.

    The official grader failed the load and so skipped the data models. The
    data-model tables themselves had not changed, so the same exports are used.
    """
    result = grade(source_tables("official_grade_after_double_sync"), data_models(), airbyte_syncs())
    print("\n" + result.report())
    employee = next(t for t in result.tables if t.name == "employee")
    assert not employee.loaded and "50 rows, expected 25" in employee.reason
    assert result.load_share == pytest.approx(2 / 3)
    assert result.metrics()["official_load_passed"] == 0
    assert result.metrics()["official_models_matched"] == 0
    assert result.reward == pytest.approx(1 / 3)    # 0.5 * 2/3 for the load; the models stop counting
