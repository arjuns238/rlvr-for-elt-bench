"""Summarize the 100 ELT-Bench tasks from a local checkout of the benchmark.

This script only reads files. It makes no network calls and touches no warehouse.

Usage:
    python3 -I scripts/task_overview.py third_party/ELT-Bench
    python3 -I scripts/task_overview.py third_party/ELT-Bench --csv task_overview.csv

What it reads, per task (a task is one folder name, e.g. "human_resources"):
    elt-bench/snowflake/<task>/config.yaml      where each source table lives
    elt-bench/snowflake/<task>/data_model.yaml  the target tables the model must build
    evaluation/table.json                       expected row count of every source table
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# The five kinds of source a task can pull from, as named in config.yaml.
SOURCE_TYPES = ("postgres", "mongodb", "aws_s3", "custom_api", "flat_files")

# Phrases counted in the target-column descriptions. This is plain substring
# matching to give a feel for what is being asked. It is not a classification.
PHRASES = (
    "replace null",
    "set to 1",
    "ties broken",
    "percentage",
    "average",
    "number of",
    "total",
    "ratio",
    "rank",
    "most",
    "highest",
    "distinct",
)


@dataclass
class Task:
    name: str
    # source type -> table names taken from config.yaml
    sources: dict[str, list[str]] = field(default_factory=dict)
    # source table -> expected row count, from evaluation/table.json
    row_counts: dict[str, int] = field(default_factory=dict)
    # target table -> list of (column name, column description)
    models: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    # True when data_model.yaml is not valid YAML and was read with the fallback
    used_fallback_parser: bool = False

    @property
    def total_rows(self) -> int:
        return sum(self.row_counts.values())

    @property
    def n_columns(self) -> int:
        return sum(len(columns) for columns in self.models.values())


def source_tables(config: dict) -> dict[str, list[str]]:
    """Return {source type: [table, ...]} for one task's config.yaml.

    The layout differs by source type:
        postgres / mongodb / custom_api:  {config: {tables: [...]}}
        aws_s3:                           {data: [{table: ...}, ...]}
        flat_files:                       [{table: ...}, ...]
    """
    found: dict[str, list[str]] = {}
    for source_type in SOURCE_TYPES:
        if source_type not in config:
            continue
        block = config[source_type]
        if source_type == "flat_files":
            tables = [entry["table"] for entry in block]
        elif source_type == "aws_s3":
            tables = [entry["table"] for entry in block["data"]]
        else:
            tables = list(block["config"]["tables"])
        found[source_type] = tables
    return found


def parse_data_model(text: str) -> tuple[dict[str, list[tuple[str, str]]], bool]:
    """Return ({model: [(column, description), ...]}, used_fallback).

    Most files are valid YAML. A few have an unquoted colon inside a
    description, which YAML rejects, so those are read line by line instead.
    """
    try:
        document = yaml.safe_load(text)
        models = {
            model["name"]: [
                (column["name"], str(column.get("description", "")))
                for column in model.get("columns", [])
            ]
            for model in document["models"]
        }
        return models, False
    except yaml.YAMLError:
        pass

    models: dict[str, list[tuple[str, str]]] = {}
    current_model: str | None = None
    for line in text.splitlines():
        model_match = re.match(r"^  - name:\s*(.+?)\s*$", line)
        column_match = re.match(r"^      - name:\s*(.+?)\s*$", line)
        description_match = re.match(r"^        description:\s*(.*)$", line)
        if model_match:
            current_model = model_match.group(1)
            models[current_model] = []
        elif column_match and current_model is not None:
            models[current_model].append((column_match.group(1), ""))
        elif description_match and current_model is not None and models[current_model]:
            column_name, _ = models[current_model][-1]
            models[current_model][-1] = (column_name, description_match.group(1))
    return models, True


def load_tasks(benchmark_root: Path) -> list[Task]:
    task_root = benchmark_root / "elt-bench" / "snowflake"
    expected_rows = json.loads((benchmark_root / "evaluation" / "table.json").read_text())

    tasks = []
    for task_dir in sorted(path for path in task_root.iterdir() if path.is_dir()):
        config = yaml.safe_load((task_dir / "config.yaml").read_text())
        models, used_fallback = parse_data_model((task_dir / "data_model.yaml").read_text())
        tasks.append(
            Task(
                name=task_dir.name,
                sources=source_tables(config),
                row_counts=expected_rows.get(task_dir.name, {}),
                models=models,
                used_fallback_parser=used_fallback,
            )
        )
    return tasks


def print_summary(tasks: list[Task]) -> None:
    n_models = sum(len(task.models) for task in tasks)
    n_columns = sum(task.n_columns for task in tasks)
    n_source_tables = sum(len(task.row_counts) for task in tasks)
    print(f"tasks: {len(tasks)}")
    print(f"source tables: {n_source_tables}")
    print(f"target tables (models): {n_models}")
    print(f"target columns: {n_columns}  (mean {n_columns / n_models:.1f} per model)")

    print("\n-- Source side --")
    tables_by_type: Counter[str] = Counter()
    tasks_by_type: Counter[str] = Counter()
    for task in tasks:
        for source_type, tables in task.sources.items():
            tables_by_type[source_type] += len(tables)
            tasks_by_type[source_type] += 1
    for source_type in SOURCE_TYPES:
        print(
            f"  {source_type:<11} used by {tasks_by_type[source_type]:>3} tasks, "
            f"{tables_by_type[source_type]:>3} tables"
        )
    types_per_task = Counter(len(task.sources) for task in tasks)
    print("  source types per task:", dict(sorted(types_per_task.items())))

    totals = sorted(task.total_rows for task in tasks)
    print(
        "  source rows per task: "
        f"min {totals[0]:,}, median {int(statistics.median(totals)):,}, max {totals[-1]:,}"
    )
    for limit in (1_000, 10_000, 100_000, 1_000_000):
        print(f"    tasks under {limit:>9,} rows: {sum(total < limit for total in totals)}")

    print("\n-- Target side --")
    models_per_task = Counter(len(task.models) for task in tasks)
    print("  models per task:", dict(sorted(models_per_task.items())))
    columns_per_model = sorted(len(columns) for task in tasks for columns in task.models.values())
    print(
        "  columns per model: "
        f"min {columns_per_model[0]}, median {int(statistics.median(columns_per_model))}, "
        f"max {columns_per_model[-1]}"
    )
    # Model names like "amplitude__sessions" follow the naming style of public
    # dbt packages. Count them to see how many tasks look like that.
    prefixed = [task for task in tasks if any("__" in model for model in task.models)]
    print(f"  tasks with a model named like '<package>__<name>': {len(prefixed)}")

    print("\n-- Phrases in target-column descriptions (substring counts) --")
    descriptions = [
        description.lower()
        for task in tasks
        for columns in task.models.values()
        for _, description in columns
    ]
    for phrase in PHRASES:
        count = sum(phrase in description for description in descriptions)
        print(f"  {phrase!r:<16} {count:>5}  ({count / len(descriptions):.0%} of columns)")

    print("\n-- Consistency checks --")
    fallback = [task.name for task in tasks if task.used_fallback_parser]
    print(f"  data_model.yaml files that are not valid YAML: {fallback or 'none'}")
    # The official grader compares table names without regard to case, so a
    # case-only difference is reported separately from a real one.
    different_tables = []
    different_case_only = []
    for task in tasks:
        in_config = {table for tables in task.sources.values() for table in tables}
        in_grader = set(task.row_counts)
        if in_config == in_grader:
            continue
        if {name.lower() for name in in_config} == {name.lower() for name in in_grader}:
            different_case_only.append(task.name)
        else:
            different_tables.append(task.name)
    print(
        "  tasks where config.yaml and evaluation/table.json list different source tables: "
        f"{different_tables or 'none'}"
    )
    print(f"  tasks where they differ only in letter case: {different_case_only or 'none'}")


def print_table(tasks: list[Task]) -> None:
    print("\n-- Tasks, smallest first --")
    print(f"{'task':<32}{'rows':>13}{'src tables':>11}{'src types':>10}{'models':>7}{'columns':>8}")
    for task in sorted(tasks, key=lambda task: task.total_rows):
        print(
            f"{task.name:<32}{task.total_rows:>13,}{len(task.row_counts):>11}"
            f"{len(task.sources):>10}{len(task.models):>7}{task.n_columns:>8}"
        )


def write_csv(tasks: list[Task], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["task", "source_rows", "largest_table_rows", "source_tables", "source_types", "models", "columns"]
        )
        for task in sorted(tasks, key=lambda task: task.total_rows):
            writer.writerow(
                [
                    task.name,
                    task.total_rows,
                    max(task.row_counts.values(), default=0),
                    len(task.row_counts),
                    "+".join(task.sources),
                    len(task.models),
                    task.n_columns,
                ]
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("benchmark_root", type=Path, help="path to a checkout of ELT-Bench")
    parser.add_argument("--csv", type=Path, help="also write the per-task table to this file")
    args = parser.parse_args()

    tasks = load_tasks(args.benchmark_root)
    print_summary(tasks)
    print_table(tasks)
    if args.csv:
        write_csv(tasks, args.csv)
        print(f"\nwrote {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
