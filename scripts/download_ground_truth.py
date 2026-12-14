"""Download the benchmark's published ground truth for the tasks you want to grade.

    uv run python scripts/download_ground_truth.py human_resources airline

Needs no account. For each task this fetches one CSV per data model from the
benchmark's public dataset on Hugging Face (tttjjj/elt_bench, folder
gt_snowflake/) into ground_truth/gt_snowflake/<task>/, which git ignores. The
environment's grader reads them from there. The list of a task's data models
comes from the ELT-Bench checkout (evaluation/sql/<task>/), so run
scripts/setup_benchmark.sh first.

These files are the answers. They stay on the machine that grades; a rollout's
container cannot reach Hugging Face (scripts/vm/rollout_guard.py).
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

from elt_env import official

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://huggingface.co/datasets/tttjjj/elt_bench/resolve/main/gt_snowflake"


def main() -> None:
    tasks = sys.argv[1:]
    if not tasks:
        raise SystemExit(__doc__)
    for task in tasks:
        queries = sorted((official.benchmark_dir() / "evaluation" / "sql" / task).glob("*.sql"))
        if not queries:
            raise SystemExit(f"no data models found for task {task!r} in the ELT-Bench checkout")
        folder = REPO_ROOT / "ground_truth" / "gt_snowflake" / task
        folder.mkdir(parents=True, exist_ok=True)
        for query in queries:
            target = folder / f"{query.stem}.csv"
            with urllib.request.urlopen(f"{SOURCE}/{task}/{query.stem}.csv", timeout=300) as response:
                target.write_bytes(response.read())
            print(f"{task}/{target.name}: {target.stat().st_size} bytes")


if __name__ == "__main__":
    main()
