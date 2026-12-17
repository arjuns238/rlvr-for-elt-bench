"""Everything outside the destination file that depends on which warehouse a rollout loads into.

elt_env/destination.py says what a new warehouse has to add. These tests hold the rest of the
code to that: each place that used to say "snowflake" now takes the warehouse's name and follows
the benchmark's own naming for it. For Snowflake every answer is what it was before; for the
benchmark's other two warehouses the answer is a different one, taken from the benchmark's files.

No real Redshift or Databricks destination exists, so nothing here shows that a rollout on one
of them works. It shows that the shared code would hand such a rollout the right things.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from elt_env import destination as destination_module
from elt_env import official
from elt_env.airbyte import AirbyteOnHost
from elt_env.destination import DESTINATIONS, ground_truth_dir, make_destination
from elt_env.sandbox import HostResult
from elt_env.snowflake import SnowflakeDestination

REPO_ROOT = Path(__file__).resolve().parents[1]
VM_SCRIPTS = REPO_ROOT / "scripts" / "vm"
BENCHMARK_WAREHOUSES = ["snowflake", "databricks", "redshift"]


def vm_script(name: str):
    """One of the Python files that run on the VM, imported from where it is."""
    spec = importlib.util.spec_from_file_location(name, VM_SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# From a warehouse's name to its destination (elt_env/destination.py)
# ---------------------------------------------------------------------------

def test_snowflake_is_made_from_its_credential_file_as_before(tmp_path):
    made = make_destination("snowflake", tmp_path)
    assert isinstance(made, SnowflakeDestination) and made.name == "snowflake"
    assert made.credential_file == tmp_path / "snowflake_credential.json"


@pytest.mark.parametrize("name", ["redshift", "databricks", "Snowflake", ""])
def test_a_warehouse_without_a_destination_is_refused_by_name(name, tmp_path):
    with pytest.raises(ValueError, match="no destination has been written"):
        make_destination(name, tmp_path)


def test_every_listed_warehouse_can_be_made(tmp_path):
    assert DESTINATIONS == ("snowflake",)
    assert [make_destination(name, tmp_path).name for name in DESTINATIONS] == list(DESTINATIONS)


def test_the_ground_truth_folder_follows_the_benchmarks_name(tmp_path):
    assert ground_truth_dir("snowflake", tmp_path) == tmp_path / "ground_truth" / "gt_snowflake"
    assert ground_truth_dir("redshift", tmp_path) == tmp_path / "ground_truth" / "gt_redshift"


RUN_SCRIPTS = ["train.py", "evaluate.py", "model_rollout.py", "scripted_rollout.py", "airbyte_allowlist.py",
               "download_ground_truth.py"]


@pytest.mark.parametrize("script", RUN_SCRIPTS)
def test_no_run_script_builds_a_warehouse_itself(script):
    """Each of them gets its destination from `make_destination`, so a new warehouse is one line there."""
    text = (REPO_ROOT / "scripts" / script).read_text()
    code = "\n".join(line.split("#")[0] for line in text.split('"""', 2)[2].splitlines())     # below the usage text
    assert "SnowflakeDestination" not in code and "elt_env.snowflake" not in code
    assert "gt_snowflake" not in code and "snowflake_credential" not in code
    assert '"--destination"' in code


# ---------------------------------------------------------------------------
# The benchmark's content check (elt_env/official.py)
# ---------------------------------------------------------------------------

def test_snowflakes_content_check_is_the_pinned_one():
    assert official.content_check_script("snowflake") == official.benchmark_dir() / "evaluation" / "eva_stage1_stored.py"


@pytest.mark.parametrize("name", ["redshift", "databricks"])
def test_a_content_check_nobody_here_has_read_is_not_used(name):
    """The benchmark has a script for each, but a pin means "checked here", and these have not been."""
    with pytest.raises(ValueError, match="no content check is pinned"):
        official.content_check_script(name)


# ---------------------------------------------------------------------------
# The API connector (elt_env/airbyte.py, scripts/vm/publish_api_connector.py)
# ---------------------------------------------------------------------------

class RecordingHost:
    def __init__(self):
        self.commands = []

    async def run(self, command, stdin=None, timeout=None) -> HostResult:
        self.commands.append(list(command))
        return HostResult(0, "definition-id\n", "")


@pytest.mark.parametrize("name", BENCHMARK_WAREHOUSES)
def test_the_environment_asks_for_the_warehouses_own_api_connector(name):
    host = RecordingHost()
    assert asyncio.run(AirbyteOnHost(host).publish_api_connector("workspace-1", name)) == "definition-id"
    assert host.commands == [["elt-venv/bin/python", "elt-env/scripts/vm/publish_api_connector.py", "workspace-1", name]]


def test_the_api_connector_for_snowflake_is_the_one_published_until_now():
    manifest, name = vm_script("publish_api_connector").connector_of("snowflake", official.benchmark_dir())
    assert manifest == official.benchmark_dir() / "setup" / "elt_snowflake.yaml" and name == "Elt Snowflake"


@pytest.mark.parametrize("warehouse", ["redshift", "databricks"])
def test_another_warehouse_gets_its_own_api_connector(warehouse):
    """The versions are different files with different contents, and the benchmark's README names them."""
    connector_of = vm_script("publish_api_connector").connector_of
    manifest, name = connector_of(warehouse, official.benchmark_dir())
    snowflakes, _ = connector_of("snowflake", official.benchmark_dir())
    assert manifest.is_file() and manifest != snowflakes and manifest.read_bytes() != snowflakes.read_bytes()
    readme = (official.benchmark_dir() / "README.md").read_text()
    assert f'--manifest setup/{manifest.name} --name "{name}"' in readme


@pytest.mark.parametrize("warehouse", ["oracle", "../snowflake", "snowflake.yaml", ""])
def test_a_warehouse_the_benchmark_has_no_connector_for_stops_the_publisher(warehouse):
    with pytest.raises(SystemExit):
        vm_script("publish_api_connector").connector_of(warehouse, official.benchmark_dir())


# ---------------------------------------------------------------------------
# The task's files on the VM (scripts/vm/input_folder.py, start_agent_container.sh)
# ---------------------------------------------------------------------------

TASK = "human_resources"


@pytest.fixture
def vm_home(tmp_path):
    """A home folder like the VM's: the benchmark's write_config.py, an input folder for Snowflake and one
    for Redshift (each marked, so a copy shows where it came from), a Python where the scripts expect it,
    and a `docker` that only writes down what it was asked."""
    bench = tmp_path / "ELT-Bench"
    (bench / "setup").mkdir(parents=True)
    shutil.copy(official.benchmark_dir() / "setup" / "write_config.py", bench / "setup" / "write_config.py")
    for folder, warehouse in (("inputs", "snowflake"), ("inputs_redshift", "redshift")):
        task = bench / folder / TASK
        task.mkdir(parents=True)
        (task / "config.yaml").write_text(yaml.safe_dump({"written_for": warehouse, warehouse: {"config": {"schema": TASK}}}))
        (task / f"{warehouse}_credential.json").write_text("{}")
    programs = tmp_path / "elt-venv" / "bin"
    programs.mkdir(parents=True)
    (programs / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    (programs / "docker").write_text(f'#!/bin/sh\necho "$@" >> "{tmp_path}/docker.log"\n')
    for program in programs.iterdir():
        program.chmod(0o755)
    return tmp_path


def test_the_input_folder_for_snowflake_is_the_one_used_until_now(vm_home):
    folder = vm_script("input_folder").input_folder(vm_home / "ELT-Bench", "snowflake", TASK)
    assert folder == vm_home / "ELT-Bench" / "inputs" / TASK


def test_another_warehouse_has_its_own_input_folder(vm_home):
    folder = vm_script("input_folder").input_folder(vm_home / "ELT-Bench", "redshift", TASK)
    assert folder == vm_home / "ELT-Bench" / "inputs_redshift" / TASK


def test_the_folder_names_are_the_benchmarks_own(vm_home):
    """input_folder.py reads them from the benchmark's write_config.py, so they cannot drift from what
    its setup writes. Here each one is made to exist and then found."""
    bench = vm_home / "ELT-Bench"
    (bench / "inputs_databricks" / TASK).mkdir(parents=True)
    (bench / "inputs_databricks" / TASK / "config.yaml").write_text("{}")
    found = {warehouse: vm_script("input_folder").input_folder(bench, warehouse, TASK).parent.name
             for warehouse in BENCHMARK_WAREHOUSES}
    assert found == {"snowflake": "inputs", "databricks": "inputs_databricks", "redshift": "inputs_redshift"}


@pytest.mark.parametrize("warehouse, said", [("databricks", "have not been written"), ("oracle", "no warehouse called")])
def test_a_missing_input_folder_stops_with_a_reason(vm_home, warehouse, said):
    with pytest.raises(SystemExit, match=said):
        vm_script("input_folder").input_folder(vm_home / "ELT-Bench", warehouse, TASK)


def start_container(vm_home: Path, warehouse: str) -> subprocess.CompletedProcess:
    """Run the real start script in the made-up home folder, with the guard switched off (it needs Linux)."""
    request = {"destination": warehouse, "config": {warehouse: {"config": {"schema": "ELT_ROLLOUT_AB12"}}},
               "allowed_sources": [{"kind": "postgres"}]}
    environment = {**os.environ, "HOME": str(vm_home), "ELT_OPEN_NETWORK": "1",
                   "PATH": f"{vm_home / 'elt-venv' / 'bin'}:{os.environ['PATH']}"}
    return subprocess.run(["bash", str(VM_SCRIPTS / "start_agent_container.sh"), "run-1", TASK],
                          input=json.dumps(request), capture_output=True, text=True, env=environment, timeout=60)


def old_bash() -> bool:
    """macOS ships bash 3.2, which stops at the start script's `docker run` line (an empty list under
    `set -u`). The VM and the tests' Linux run have a newer one."""
    version = subprocess.run(["bash", "-c", "echo ${BASH_VERSINFO[0]}.${BASH_VERSINFO[1]}"],
                             capture_output=True, text=True).stdout.strip()
    return tuple(int(part) for part in version.split(".")) < (4, 4)


@pytest.mark.parametrize("warehouse", ["snowflake", "redshift"])
def test_a_rollout_is_given_the_files_of_its_own_warehouse(vm_home, warehouse):
    done = start_container(vm_home, warehouse)
    if old_bash():
        assert "GUARD_ARGUMENTS[@]: unbound variable" in done.stderr       # got as far as starting the container
    else:
        assert done.returncode == 0, done.stderr
        assert "run -d" in (vm_home / "docker.log").read_text()
    workspace = vm_home / "rollouts" / "run-1" / "workspace"
    config = yaml.safe_load((workspace / "config.yaml").read_text())
    assert config["written_for"] == warehouse                              # the folder it was copied from
    assert config[warehouse]["config"]["schema"] == "ELT_ROLLOUT_AB12"     # the rollout's own values on top
    assert not list(workspace.glob("*_credential.json"))
    assert (workspace / "documentation" / "job_logs.md").is_file()
    assert json.loads((vm_home / "rollouts" / "run-1" / "guard" / "allowed_sources.json").read_text()) == [{"kind": "postgres"}]


def test_a_rollouts_container_may_not_take_the_whole_machine():
    """The rollouts of a group share the VM. One that used up its memory would stop the others from being graded."""
    script = (VM_SCRIPTS / "start_agent_container.sh").read_text()
    assert "LIMITS=(--memory 4g --memory-swap 4g --pids-limit 1024)" in script
    (line,) = [line for line in script.splitlines() if "sleep infinity" in line]
    assert '"${LIMITS[@]}" "$IMAGE"' in line


def test_a_rollout_whose_warehouse_has_no_files_here_does_not_start(vm_home):
    done = start_container(vm_home, "databricks")
    assert done.returncode != 0 and "have not been written" in done.stderr
    assert not (vm_home / "docker.log").exists()                           # no container was touched
    assert not (vm_home / "rollouts" / "run-1" / "workspace" / "config.yaml").exists()


def test_the_set_up_script_passes_the_warehouse_to_both_of_the_benchmarks_helpers():
    script = (VM_SCRIPTS / "setup_airbyte_connector.sh").read_text()
    assert 'DESTINATION="${2:-snowflake}"' in script
    assert '--manifest "$manifest" --name "Elt ${DESTINATION^}"' in script and 'manifest="setup/elt_$DESTINATION.yaml"' in script
    assert 'write_config.py --destination "$DESTINATION"' in script
    assert not re.search(r"--destination snowflake|/inputs/", script)


def test_the_lookup_is_the_only_place_that_names_a_real_destination():
    """destination.py imports snowflake.py inside `make_destination` only, so the interface itself
    stays free of any warehouse's packages."""
    text = Path(destination_module.__file__).read_text()
    assert text.count("from elt_env.snowflake import") == 1
    assert text.index("from elt_env.snowflake import") > text.index("def make_destination")


# ---------------------------------------------------------------------------
# What every login on the warehouse can do: asked of any warehouse before anything is made
# ---------------------------------------------------------------------------

def groups_environments(tmp_path, monkeypatch, destination):
    """Set up a group on `destination`. Returns what it raised, or None, and the stand-ins."""
    import elt_env.env as env_module
    from elt_env.env import EltEnvGroupBuilder
    from elt_env.standins import StandInAirbyte, StandInHost
    host, airbyte = StandInHost(), StandInAirbyte(destination)
    group = EltEnvGroupBuilder(task=TASK, group_size=2, model_name="Qwen/Qwen4-35B-A3B:peft:262144", host=host,
                               destination=destination, airbyte=airbyte, ground_truth_dir=tmp_path)
    try:
        envs = asyncio.run(group.make_envs())
        assert len(envs) == 2
        return None, host, airbyte
    except destination_module.WarehouseIsOpen as refused:
        return refused, host, airbyte


@pytest.mark.parametrize("warehouse", BENCHMARK_WAREHOUSES)
def test_no_rollout_starts_on_a_warehouse_that_gives_every_login_too_much(warehouse, tmp_path, monkeypatch):
    """The same code for every warehouse: the environment asks, the destination answers."""
    from elt_env.standins import StandInDestination
    destination = StandInDestination(name=warehouse)
    destination.excess = ["a database every login may write to"]
    refused, host, airbyte = groups_environments(tmp_path, monkeypatch, destination)
    assert warehouse in str(refused) and "a database every login may write to" in str(refused)
    assert f"scripts/{warehouse}/lock_down.sql" in str(refused)
    assert not destination.databases and not airbyte.workspaces and not host.commands          # nothing was made

    destination.excess = []
    assert groups_environments(tmp_path, monkeypatch, destination)[0] is None


def test_a_warehouse_that_does_not_answer_is_refused_like_one_that_is_open(tmp_path, monkeypatch):
    """Forgetting the question must not read as "nothing to worry about"."""
    from elt_env.standins import StandInDestination

    class Forgot(StandInDestination):
        excess_rights = None                                    # the method was never written

    class LeftEmpty(StandInDestination):
        def excess_rights(self):                                # copied from the interface and not filled in
            """What a rollout's login could do ..."""

    for destination in (Forgot(name="redshift"), LeftEmpty(name="redshift")):
        monkeypatch.setenv("ELT_ACCEPT_OPEN_ACCOUNT", "1")      # this accepts rights that were named, not a missing answer
        refused, host, airbyte = groups_environments(tmp_path, monkeypatch, destination)
        assert "does not say" in str(refused) and not destination.databases and not airbyte.workspaces


def test_an_owner_who_will_not_change_the_account_can_go_on_knowingly(tmp_path, monkeypatch, caplog):
    from elt_env.standins import StandInDestination
    destination = StandInDestination(name="databricks")
    destination.excess = ["AI functions"]
    monkeypatch.setenv("ELT_ACCEPT_OPEN_ACCOUNT", "1")
    assert groups_environments(tmp_path, monkeypatch, destination)[0] is None
    assert "Going on" in caplog.text and "AI functions" in caplog.text


def test_the_sources_of_a_task_are_the_same_whatever_the_warehouse():
    """source_fingerprint.py reads them from any warehouse's copy of the task."""
    tasks = [path.name for path in (official.benchmark_dir() / "elt-bench" / "snowflake").iterdir() if path.is_dir()]
    for task in tasks:
        copies = [{kind: official.task_config(task, warehouse).get(kind) for kind in ("postgres", "mongodb", "aws_s3")}
                  for warehouse in BENCHMARK_WAREHOUSES]
        assert copies[0] == copies[1] == copies[2], task
    assert '"inputs"' not in (VM_SCRIPTS / "source_fingerprint.py").read_text()
