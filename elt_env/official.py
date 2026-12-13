"""The parts of the official ELT-Bench grader that this project reuses unchanged.

A data model counts as right exactly when the benchmark's own comparison
function says so. To keep that true, the function is imported from a checkout
of the benchmark and is never reimplemented here.

Everything that touches the checkout lives in this one file. How the checkout
is obtained (a clone under third_party/, or a copy kept in this repository)
can therefore change without touching the reward.

The checkout is looked for in third_party/ELT-Bench, or wherever the
environment variable ELT_BENCH_DIR points. To get it:

    git clone https://github.com/uiuc-kang-lab/ELT-Bench third_party/ELT-Bench
    git -C third_party/ELT-Bench checkout 7bc5f48b57a3127a58ee2b4ba279f87edd653599
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
from typing import Sequence

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

# The comparison code this project was checked against. If the file in the
# checkout is a different version, loading stops instead of grading with
# rules nobody here has looked at.
COMPARATOR_FILE = "evaluation/eva_stage2.py"
COMPARATOR_SHA256 = "a32084b77e6f72b88217c99ce807a57c83e50d22405545c54461f2d740b82e26"


def benchmark_dir() -> Path:
    """Where the ELT-Bench checkout is."""
    return Path(os.environ.get("ELT_BENCH_DIR", REPO_ROOT / "third_party" / "ELT-Bench"))


@functools.cache
def comparator():
    """The benchmark's evaluation/eva_stage2.py, imported as a module.

    It is loaded by file path so that the checkout's folders never go on
    Python's import path, where a file could shadow a standard module.
    """
    path = benchmark_dir() / COMPARATOR_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Clone ELT-Bench as described at the top of {Path(__file__).name}, "
            "or point ELT_BENCH_DIR at an existing checkout.")
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != COMPARATOR_SHA256:
        raise RuntimeError(
            f"{path} is not the version this project was checked against "
            f"(sha256 {found[:12]}..., expected {COMPARATOR_SHA256[:12]}...).")
    spec = importlib.util.spec_from_file_location("official_eva_stage2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.cache
def _evaluation_json(name: str) -> dict:
    return json.loads((benchmark_dir() / "evaluation" / name).read_text())


def source_table_rows(task: str) -> dict[str, int]:
    """The tables a task asks to be loaded, with each one's expected row count.

    From evaluation/table.json, e.g. {"employee": 25, "location": 8, "position": 4}.
    """
    return dict(_evaluation_json("table.json")[task])


def sort_keys(task: str, model: str) -> list[str]:
    """The columns that identify one row of a data model, e.g. ["position_id"].

    From evaluation/sort_key.json. A model with no entry gets no keys, as in
    the official lookup. The official module looks the file up relative to the
    current folder and silently uses no keys at all when it is not there, so
    it is read here by full path.

    This file is not the list of a task's data models: it has one entry with
    no ground truth. The official grader takes the list from the ground-truth
    files, and so does `ground_truth_models`.
    """
    return list(_evaluation_json("sort_key.json").get(task, {}).get(model, []))


def ground_truth_models(task_folder: str | Path) -> dict[str, pd.DataFrame]:
    """A task's data models and their ground truth: one CSV per model in `task_folder`.

    The benchmark publishes these per warehouse, e.g. gt_snowflake/human_resources/.
    """
    return {path.stem: read_csv_as_text(path) for path in sorted(Path(task_folder).glob("*.csv"))}


def read_csv_as_text(path: str | Path) -> pd.DataFrame:
    """Read a CSV the way the official grader does: every value kept as text.

    Ground-truth files must be read with this. Letting pandas guess the types
    would turn "5.00" into 5.0 and lose the number of decimal places, which the
    comparison rules depend on.
    """
    return pd.read_csv(path, dtype=str, keep_default_na=True)


def _as_written_to_csv(table: pd.DataFrame) -> pd.DataFrame:
    """A table as the official grader sees it: written to CSV, then read back as text.

    The official driver always does this before comparing (eva_stage2.py lines
    348-359). Comparing a freshly fetched table directly can give a different
    answer, for example for whole numbers that arrive as 5.0.
    """
    return read_csv_as_text(io.StringIO(table.to_csv(index=False)))


def compare_model(gold: pd.DataFrame, candidate: pd.DataFrame, sort_keys: Sequence[str]) -> dict:
    """The official verdict on one data model.

    Does what the official driver does for one table (eva_stage2.py lines
    356-366): both sides as CSV text, both sorted by the model's key columns,
    then `check_corretness`. Returns that function's result unchanged:

        {"match": bool, "matched": [...], "unmatched": [...], "missed": [...], ...}

    `gold` must have been read with `read_csv_as_text`.
    """
    official = comparator()
    keys = list(sort_keys)
    gold = official.sort_by_keys(_as_written_to_csv(gold), keys)
    candidate = official.sort_by_keys(_as_written_to_csv(candidate), keys)
    return official.check_corretness(gold, candidate)
