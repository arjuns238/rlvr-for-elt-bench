"""Show how the official ELT-Bench model grader scores near-miss outputs.

Takes one ground-truth CSV, makes altered copies of it (a dropped row, a
rounded column, a renamed key, ...) and passes each copy to the benchmark's
own comparison function, `check_corretness` in evaluation/eva_stage2.py.
Nothing is reimplemented here: the point is to see what the official code
returns for each kind of mistake.

Read-only. Needs no warehouse and no credentials, and writes no files.

Usage:
    python3 -I scripts/grader_probe.py third_party/ELT-Bench \
        path/to/human_resources/positions.csv \
        --task human_resources --model positions
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd


def load_official_grader(benchmark_root: Path):
    """Import evaluation/eva_stage2.py by file path.

    Loading by path keeps the benchmark's directory off sys.path, so no file
    in that checkout can shadow a standard-library module.
    """
    path = benchmark_root / "evaluation" / "eva_stage2.py"
    spec = importlib.util.spec_from_file_location("official_eva_stage2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_sort_key(benchmark_root: Path, task: str, model: str) -> list[str]:
    """The model's key columns from evaluation/sort_key.json.

    Read here by absolute path: the official module looks for the file in
    the current directory and silently uses no keys when it is not there.
    """
    path = benchmark_root / "evaluation" / "sort_key.json"
    return json.loads(path.read_text())[task][model]


def column_kind(column: pd.Series) -> str:
    """'text', 'whole' (every value a whole number) or 'decimal'."""
    numbers = pd.to_numeric(column, errors="coerce")
    if numbers.isna().sum() != column.isna().sum():
        return "text"
    return "whole" if (numbers.dropna() % 1 == 0).all() else "decimal"


def build_cases(gold: pd.DataFrame, keys: list[str]) -> list[tuple[str, pd.DataFrame]]:
    """Altered copies of the ground truth, each with a short label."""
    key_names = {k.lower() for k in keys}
    kinds = {c: column_kind(gold[c]) for c in gold.columns}
    non_key = [c for c in gold.columns if c.lower() not in key_names]
    text_cols = [c for c in non_key if kinds[c] == "text"]
    whole_cols = [c for c in non_key if kinds[c] == "whole"]
    decimal_cols = [c for c in non_key if kinds[c] == "decimal"]
    key = next(c for c in gold.columns if c.lower() in key_names)

    def changed(columns, convert) -> pd.DataFrame:
        """Copy of the ground truth with `convert` applied to every value of `columns`."""
        df = gold.copy()
        for c in columns:
            df[c] = df[c].map(convert, na_action="ignore")
        return df

    def one_cell(column: str, row: int, value) -> pd.DataFrame:
        df = gold.copy()
        df.loc[df.index[row], column] = value
        return df

    cases = [("identical copy", gold.copy())]

    # Differences in how a value is written
    cases.append(("rows in reverse order", gold.iloc[::-1].reset_index(drop=True)))
    cases.append(("an extra column added", gold.assign(extra_column="x")))
    if text_cols:
        cases.append(("text in lower case", changed(text_cols, str.lower)))
    if whole_cols:
        cases.append(("whole numbers written as 5.0",
                      changed(whole_cols, lambda v: f"{float(v):.1f}")))
    if decimal_cols:
        cases.append(("decimals rounded to 2 places",
                      changed(decimal_cols, lambda v: f"{float(v):.2f}")))
        cases.append(("decimals rounded to whole numbers",
                      changed(decimal_cols, lambda v: str(round(float(v))))))
        cases.append(("decimals divided by 100 (fraction, not percentage)",
                      changed(decimal_cols, lambda v: repr(float(v) / 100))))

    # One wrong value
    if text_cols:
        c = text_cols[0]
        cases.append((f"one text value changed ({c})", one_cell(c, 0, gold[c].iloc[0] + "s")))
    if whole_cols:
        c = whole_cols[0]
        cases.append((f"one whole number off by one ({c})",
                      one_cell(c, 0, str(int(float(gold[c].iloc[0])) + 1))))
        zero_rows = [i for i, v in enumerate(gold[c]) if pd.notna(v) and float(v) == 0]
        row = zero_rows[0] if zero_rows else 0
        cases.append((f"one value left empty ({c}, was {gold[c].iloc[row]})",
                      one_cell(c, row, None)))

    # Wrong shape
    cases.append((f"one column missing ({non_key[-1]})", gold.drop(columns=[non_key[-1]])))
    cases.append((f"key column renamed ({key})", gold.rename(columns={key: key + "_x"})))
    cases.append(("one row missing", gold.iloc[:-1].reset_index(drop=True)))
    cases.append(("one row duplicated",
                  pd.concat([gold, gold.iloc[[0]]], ignore_index=True)))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("benchmark_root", type=Path, help="checkout of the ELT-Bench repository")
    parser.add_argument("ground_truth_csv", type=Path, help="ground-truth CSV of one data model")
    parser.add_argument("--task", required=True, help="task name, e.g. human_resources")
    parser.add_argument("--model", required=True, help="data model name, e.g. positions")
    args = parser.parse_args()

    grader = load_official_grader(args.benchmark_root)
    keys = load_sort_key(args.benchmark_root, args.task, args.model)
    # Same read settings as the official driver (eva_stage2.py, evaluate_stage2).
    gold = pd.read_csv(args.ground_truth_csv, dtype=str, keep_default_na=True)

    print(f"{args.task}.{args.model}: {len(gold)} rows, {len(gold.columns)} columns, key {keys}")
    print("column kinds:", {c: column_kind(gold[c]) for c in gold.columns})
    print()
    print(f"{'altered copy':<58} {'columns matched':<16} {'model passes':<13} failing columns")
    for label, candidate in build_cases(gold, keys):
        result = grader.check_corretness(
            grader.sort_by_keys(gold, keys), grader.sort_by_keys(candidate, keys))
        failing = result["unmatched"] + [f"{c} (missing)" for c in result["missed"]]
        matched = f"{len(result['matched'])} of {len(gold.columns)}"
        shown = ", ".join(failing) if len(failing) <= 3 else f"{len(failing)} columns"
        print(f"{label:<58} {matched:<16} {str(result['match']):<13} {shown}")


if __name__ == "__main__":
    main()
