"""The parts of the official ELT-Bench code that this project reuses unchanged.

A data model counts as right exactly when the benchmark's own comparison
function says so, a source table counts as loaded when the benchmark's own
content check says so, and the model is given the benchmark's own task
instruction. To keep that true, all of it is taken from a checkout of the
benchmark and none of it is reimplemented here.

Everything that touches the checkout lives in this one file. How the checkout
is obtained (a clone under third_party/, or a copy kept in this repository)
can therefore change without touching anything else.

The checkout is looked for in third_party/ELT-Bench, or wherever the
environment variable ELT_BENCH_DIR points. To get it:

    git clone https://github.com/uiuc-kang-lab/ELT-Bench third_party/ELT-Bench
    git -C third_party/ELT-Bench checkout 7bc5f48b57a3127a58ee2b4ba279f87edd653599
"""

from __future__ import annotations

import ast
import functools
import hashlib
import importlib.util
import io
import json
import os
import re
import sys
from pathlib import Path
from typing import Sequence

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

# The files this project runs or reads rules from, and the versions it was
# checked against. If a file in the checkout is a different version, loading
# stops instead of grading with rules nobody here has looked at.
COMPARATOR_FILE = "evaluation/eva_stage2.py"
CONNECTORS_FILE = "evaluation/db_connectors.py"
# The benchmark has one content check per warehouse. Only the ones listed here have been
# read and run by this project; a new warehouse adds its own line and its pin below.
CONTENT_CHECK_FILES = {"snowflake": "evaluation/eva_stage1_stored.py"}
DESTINATIONS_FILE = "agents/common/warehouse.py"
INSTRUCTION_FILE = "agents/claude_agent/run.py"
NETWORK_GUARD_FILE = "agents/common/network_guard.py"
PINNED_SHA256 = {
    COMPARATOR_FILE: "a32084b77e6f72b88217c99ce807a57c83e50d22405545c54461f2d740b82e26",
    CONNECTORS_FILE: "c2caca2cd434028d582f424491a9366e3acdd74008070e770fd0249099f9d0c2",
    CONTENT_CHECK_FILES["snowflake"]: "1d2d71d5781b22e29958187e6be11748b361b0d314ac04662929f5c838c0a463",
    DESTINATIONS_FILE: "02f6b0f353bb604db4d13f9402ccc88784425a06ad92eda743b1d3e7b65bf0a3",
    INSTRUCTION_FILE: "a5e781ff1720235a3ea47b659c67d808e62794ddc3bcf30fb581daf72f634f39",
    NETWORK_GUARD_FILE: "14f6918ee99f25bdfa8e91ee4f1f0ed13798c0ce8c823b56bc95f5c5a9baa932",
}
COMPARATOR_SHA256 = PINNED_SHA256[COMPARATOR_FILE]


def benchmark_dir() -> Path:
    """Where the ELT-Bench checkout is."""
    return Path(os.environ.get("ELT_BENCH_DIR", REPO_ROOT / "third_party" / "ELT-Bench"))


def pinned_file(relative_path: str) -> Path:
    """The full path of one reused file, after checking it is the expected version."""
    path = benchmark_dir() / relative_path
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Clone ELT-Bench as described at the top of {Path(__file__).name}, "
            "or point ELT_BENCH_DIR at an existing checkout.")
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != PINNED_SHA256[relative_path]:
        raise RuntimeError(
            f"{path} is not the version this project was checked against "
            f"(sha256 {found[:12]}..., expected {PINNED_SHA256[relative_path][:12]}...).")
    return path


@functools.cache
def _module(relative_path: str):
    """One of the benchmark's Python files, imported as a module.

    It is loaded by file path so that the checkout's folders never go on
    Python's import path, where a file could shadow a standard module.
    """
    path = pinned_file(relative_path)
    spec = importlib.util.spec_from_file_location("official_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module     # dataclasses in the file look their own module up by name
    spec.loader.exec_module(module)
    return module


def comparator():
    """The benchmark's evaluation/eva_stage2.py: the data-model comparison."""
    return _module(COMPARATOR_FILE)


def connectors():
    """The benchmark's evaluation/db_connectors.py: how its grader reads each warehouse."""
    return _module(CONNECTORS_FILE)


def content_check_script(destination: str) -> Path:
    """The benchmark's source-table content check for one warehouse, to be run as a program."""
    if destination not in CONTENT_CHECK_FILES:
        raise ValueError(f"no content check is pinned for {destination!r}: add the benchmark's script for it "
                         f"to CONTENT_CHECK_FILES and PINNED_SHA256 in {Path(__file__).name} after checking it")
    return pinned_file(CONTENT_CHECK_FILES[destination])


# ---------------------------------------------------------------------------
# What a task asks for
# ---------------------------------------------------------------------------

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


def evaluation_sql(task: str, model: str) -> str | None:
    """The query the official grader uses to read one data model, if it has one.

    From evaluation/sql/<task>/<model>.sql. When there is no such file the
    official grader reads the whole table instead (eva_stage2.py lines 340-346).
    """
    path = benchmark_dir() / "evaluation" / "sql" / task / f"{model}.sql"
    return path.read_text() if path.is_file() else None


def task_config(task: str, destination: str) -> dict:
    """What a task declares: its sources, and which table comes from which.

    From elt-bench/<destination>/<task>/config.yaml in the checkout. The copy a
    rollout is given can be edited by the rollout, so grading reads this one.
    """
    folder = _module(DESTINATIONS_FILE).get_destination(destination).benchmark_dir
    return yaml.safe_load((benchmark_dir() / folder / task / "config.yaml").read_text())


def data_model_names(task: str, destination: str) -> list[str]:
    """The data models a task asks for, by name, e.g. ["positions", "locations"].

    From elt-bench/<destination>/<task>/data_model.yaml, the file a rollout is
    given. Grading does not use this list: like the official grader it takes
    the models from the ground-truth files (`ground_truth_models`).
    """
    folder = _module(DESTINATIONS_FILE).get_destination(destination).benchmark_dir
    text = (benchmark_dir() / folder / task / "data_model.yaml").read_text()
    # Read line by line: a few of these files have an unquoted colon inside a description,
    # which a YAML parser rejects. Models are the list items directly under `models:`.
    return re.findall(r"^  - name:\s*(\S+)\s*$", text, flags=re.MULTILINE)


@functools.cache
def _text_constant(relative_path: str, name: str) -> str:
    """A text the benchmark defines as `NAME = "..."` at the top level of one of its files.

    The files in question use packages this project does not install, so the
    text is read out of the file without importing it.
    """
    tree = ast.parse(pinned_file(relative_path).read_text())
    texts = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            try:
                texts.append(ast.literal_eval(node.value))
            except ValueError:      # written as """...""".strip(): take the text and strip it the same way
                texts.append(ast.literal_eval(node.value.func.value).strip())
    if len(texts) != 1 or not isinstance(texts[0], str):
        raise RuntimeError(f"expected one text named {name} in {relative_path}, found {len(texts)}")
    return texts[0]


def _runner_text(name: str) -> str:
    """A prompt text from the benchmark's own runner, agents/claude_agent/run.py."""
    return _text_constant(INSTRUCTION_FILE, name)


def network_instruction() -> str:
    """What the benchmark tells its agent when the container's internet access is closed
    (`NETWORK_INSTRUCTION` in agents/common/network_guard.py; its runner appends it to
    the system prompt, run.py line 771)."""
    return _text_constant(NETWORK_GUARD_FILE, "NETWORK_INSTRUCTION")


def system_prompt_intro(destination: str, container: str, image: str, network: str, workdir: str) -> str:
    """The benchmark's system prompt for its agent, up to where it lists its tools.

    The rest of the official text describes the Claude agent's own tools (Read,
    Write, Edit, ...), which a rollout here does not have, so the caller adds
    its own description of the tools it does give.
    """
    template = _runner_text("SYSTEM_PROMPT_TEMPLATE").split("TOOL USAGE:")[0]
    adapted = _module(DESTINATIONS_FILE).adapt_prompt(template, destination)
    return adapted.format(container=container, image=image, network=network, container_workdir=workdir).strip()


def task_instruction(task: str, destination: str) -> str:
    """The first message the benchmark's own runner gives its agent for a task.

    The text is `TASK_INSTRUCTION` in agents/claude_agent/run.py, adapted to the
    warehouse by `adapt_prompt` in agents/common/warehouse.py, behind the same
    opening sentence the runner uses (run.py lines 806-810).
    """
    destinations = _module(DESTINATIONS_FILE)
    display_name = destinations.get_destination(destination).display_name
    return (f"Build the ELT pipeline for the `{task}` now. All configuration values "
            f"(including the {display_name} namespace) must come from "
            f"/workspace/config.yaml.\n\n{destinations.adapt_prompt(_runner_text('TASK_INSTRUCTION'), destination)}")


# ---------------------------------------------------------------------------
# Comparing a data model with its ground truth
# ---------------------------------------------------------------------------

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
