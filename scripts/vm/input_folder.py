#!/usr/bin/env python3
"""Runs ON the VM. Prints the benchmark's input folder for one task and one warehouse.

    input_folder.py <ELT-Bench folder> <destination> <task>

The benchmark's setup writes the files an agent is given into one folder per
warehouse: inputs/ for Snowflake, inputs_databricks/ and inputs_redshift/ for
the other two (ELT-Bench setup/write_config.py, `DESTINATIONS`). The folder's
name is read from that file, not repeated here. A task's config.yaml and its
connector ids differ from warehouse to warehouse, so a rollout must be given
the folder of the warehouse it loads into.

Stops with a message if the benchmark does not know the warehouse, or the
folder has not been written yet (scripts/vm/setup_airbyte_connector.sh does that).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def input_folder(bench_dir: Path, destination: str, task: str) -> Path:
    spec = importlib.util.spec_from_file_location("benchmark_write_config", bench_dir / "setup" / "write_config.py")
    write_config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(write_config)
    if destination not in write_config.DESTINATIONS:
        raise SystemExit(f"the benchmark has no warehouse called {destination!r} "
                         f"(it has: {', '.join(write_config.DESTINATIONS)})")
    # The benchmark gives the folder next to its own files; only the folder's name is used here.
    folder = bench_dir / Path(write_config.DESTINATIONS[destination]["default_dest"]).name / task
    if not (folder / "config.yaml").is_file():
        raise SystemExit(f"{folder} has no config.yaml: the benchmark's inputs for {destination!r} have not been "
                         f"written on this machine. Run scripts/vm/setup_airbyte_connector.sh {task} {destination}")
    return folder


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: input_folder.py <ELT-Bench folder> <destination> <task>")
    print(input_folder(Path(sys.argv[1]), sys.argv[2], sys.argv[3]))
