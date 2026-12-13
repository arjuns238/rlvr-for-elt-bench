"""The safety checks around loading the benchmark's comparison code."""

from __future__ import annotations

import pandas as pd
import pytest

from elt_env import official
from elt_env.reward import IDENTICAL, DataModel, SourceTable, grade


@pytest.fixture
def other_checkout(tmp_path, monkeypatch):
    """Point the project at an empty stand-in for the ELT-Bench checkout."""
    monkeypatch.setenv("ELT_BENCH_DIR", str(tmp_path))
    official.comparator.cache_clear()
    yield tmp_path
    official.comparator.cache_clear()   # so later tests load the real one again


def test_a_missing_checkout_says_how_to_get_it(other_checkout):
    with pytest.raises(FileNotFoundError, match="Clone ELT-Bench"):
        official.comparator()


def test_a_changed_comparison_file_is_refused(other_checkout):
    """Grading with comparison rules nobody has looked at would be silent and wrong."""
    (other_checkout / "evaluation").mkdir()
    (other_checkout / "evaluation" / "eva_stage2.py").write_text(
        "def check_corretness(gold, candidate):\n    return {'match': True}\n")
    with pytest.raises(RuntimeError, match="not the version"):
        official.comparator()


def test_grading_stops_when_the_comparison_code_cannot_be_loaded(other_checkout):
    """It must not carry on, mark every model wrong and hand back a reward to train on."""
    table = pd.DataFrame({"ID": ["1"]})
    with pytest.raises(FileNotFoundError, match="Clone ELT-Bench"):
        grade([SourceTable("t", 1, IDENTICAL)], [DataModel("m", ("id",), table, table)], syncs=[])


def test_the_real_task_tables_are_read_from_the_checkout():
    assert official.source_table_rows("human_resources") == {"employee": 25, "location": 8, "position": 4}
    assert official.sort_keys("human_resources", "positions") == ["position_id"]
    assert official.sort_keys("human_resources", "no_such_model") == []


def test_data_models_are_listed_from_the_ground_truth_files(tmp_path):
    (tmp_path / "positions.csv").write_text("POSITION_ID,AVG_SALARY\n1,5.00\n")
    models = official.ground_truth_models(tmp_path)
    assert list(models) == ["positions"]
    assert models["positions"].loc[0, "AVG_SALARY"] == "5.00"   # kept as text, decimal places intact
