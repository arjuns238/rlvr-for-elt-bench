"""Check the sort keys the official grader uses to line up rows.

The model grader sorts the ground truth and the candidate table by the key
columns in evaluation/sort_key.json, then compares row 1 with row 1, row 2
with row 2, and so on. Matching rows by key instead (so that one missing row
does not shift every row after it) only works if every data model has a key
and the key is unique in the ground truth. This script checks both.

Read-only. Writes no files.

Usage:
    python3 -I scripts/sort_key_check.py third_party/ELT-Bench [--gt-dir DIR]

DIR holds ground-truth files as <task>/<model>.csv. Without --gt-dir only the
first check (every model has a key) runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def models_with_evaluation_sql(benchmark_root: Path) -> set[tuple[str, str]]:
    """(task, model) for every query file under evaluation/sql/<task>/<model>.sql."""
    sql_root = benchmark_root / "evaluation" / "sql"
    return {(p.parent.name, p.stem) for p in sql_root.glob("*/*.sql")}


def check_coverage(benchmark_root: Path, sort_keys: dict) -> None:
    graded = models_with_evaluation_sql(benchmark_root)
    keyed = {(task, model) for task, models in sort_keys.items() for model in models}
    empty = sorted((t, m) for t, models in sort_keys.items() for m, k in models.items() if not k)
    sizes = [len(k) for models in sort_keys.values() for k in models.values()]

    print(f"models with an evaluation query: {len(graded)} in {len({t for t, _ in graded})} tasks")
    print(f"models with a sort key entry:    {len(keyed)} in {len(sort_keys)} tasks")
    print(f"graded models without a key entry: {sorted(graded - keyed) or 'none'}")
    print(f"key entries without a graded model: {sorted(keyed - graded) or 'none'}")
    print(f"key entries that are empty lists:   {empty or 'none'}")
    print("key columns per model:", {n: sizes.count(n) for n in sorted(set(sizes))})


def check_uniqueness(gt_dir: Path, sort_keys: dict) -> None:
    print(f"\nkey uniqueness in ground truth under {gt_dir}:")
    for path in sorted(gt_dir.glob("*/*.csv")):
        task, model = path.parent.name, path.stem
        keys = sort_keys.get(task, {}).get(model)
        if not keys:
            print(f"  {task}.{model}: no key in sort_key.json")
            continue
        header = pd.read_csv(path, dtype=str, nrows=0).columns
        by_lower_name = {c.lower(): c for c in header}
        columns = [by_lower_name.get(k.lower()) for k in keys]
        if None in columns:
            print(f"  {task}.{model}: key {keys} not among the columns")
            continue
        rows = pd.read_csv(path, dtype=str, usecols=columns)
        repeated = int(rows.duplicated(keep=False).sum())
        empty = int(rows.isna().any(axis=1).sum())
        verdict = "unique" if repeated == 0 and empty == 0 else "NOT unique"
        print(f"  {task}.{model}: key {keys}, {len(rows)} rows, "
              f"{repeated} with a repeated key, {empty} with an empty key -> {verdict}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("benchmark_root", type=Path, help="checkout of the ELT-Bench repository")
    parser.add_argument("--gt-dir", type=Path, help="folder of ground truth as <task>/<model>.csv")
    args = parser.parse_args()

    sort_keys = json.loads((args.benchmark_root / "evaluation" / "sort_key.json").read_text())
    check_coverage(args.benchmark_root, sort_keys)
    if args.gt_dir:
        check_uniqueness(args.gt_dir, sort_keys)


if __name__ == "__main__":
    main()
