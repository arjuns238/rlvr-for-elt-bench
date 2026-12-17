"""The credential-free integration test: whole rollouts, end to end, with nothing real behind them.

A group of rollouts is run by the Tinker cookbook's own rollout runner
(`do_group_rollout`, the function its training loop calls), through this
project's environment: setting up each rollout, the bash tool, grading,
cleanup. The model is replaced by a scripted policy that sends a fixed list of
commands. The VM, the warehouse and Airbyte are replaced by a small simulated
stack (elt_env/standins.py) in which four made-up commands load tables and
build data models. The reward is the real one (elt_env/reward.py), comparing
the built data models with ground truth through the benchmark's own function.

So different behaviour earns different rewards, as it would for real:

    load through Airbyte, build every model           1.0
    do nothing                                        0.0
    write the tables directly, build every model      0.0   (Airbyte did not load them)
    load through Airbyte, get one of two models wrong 0.75
    load only some of the tables                      a share of the loading part

What is covered, section by section:

    every task          each of the benchmark's 100 tasks runs end to end
    other warehouses    the same environment under the benchmark's other warehouse names
    behaviour           the table above, on one task
    what the model sees the official instruction, and the output of its own commands
    when things fail    a rollout that cannot be graded or hangs is dropped, the rest of the group
                        goes on, and everything is removed in every case
    towards training    a group's rewards become the numbers the optimizer is given

Needs no VM, no warehouse, no Airbyte, no Tinker key and no network. It does
need the ELT-Bench checkout (scripts/setup_benchmark.sh), for each task's
files, the instruction and the comparison function.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
import tinker
from tinker_cookbook.completers import TokenCompleter, TokensWithLogprobs
from tinker_cookbook.exceptions import AllTrajectoriesFailedError
from tinker_cookbook.renderers.base import ParseTermination, ToolCall
from tinker_cookbook.rl.data_processing import assemble_training_data, compute_advantages
from tinker_cookbook.rl.rollouts import do_group_rollout

import elt_env.env as env_module
from elt_env import official
from elt_env.env import EltEnvGroupBuilder
from elt_env.reward import UNCHECKED, SourceTable
from elt_env.standins import (TASK, SimulatedStack, StandInAirbyte, StandInDestination, StandInHost,
                              write_stand_in_ground_truth)

ALL_TASKS = sorted(folder.name for folder in (official.benchmark_dir() / "elt-bench" / "snowflake").iterdir()
                   if folder.is_dir())
OTHER_WAREHOUSES = ["redshift", "databricks"]      # the benchmark's other two; it has every task for each

LOAD = ["airbyte sync employee", "airbyte sync location", "airbyte sync position"]
BUILD = ["dbt build positions", "dbt build locations"]


def solution(task: str, warehouse: str = "snowflake") -> list[str]:
    """The commands that load every table the task asks for and build every data model."""
    return ([f"airbyte sync {table}" for table in official.source_table_rows(task)]
            + [f"dbt build {model}" for model in official.data_model_names(task, warehouse)])


def reply_with_command(command: str) -> dict:
    call = ToolCall(id="call", function=ToolCall.FunctionBody(name="bash", arguments=json.dumps({"command": command})))
    return {"role": "assistant", "content": "", "tool_calls": [call]}


class ScriptedRenderer:
    """Stands in for a model's prompt format. A 'prompt' is two numbers: which
    rollout of the group this is, and how many messages it has so far. A 'reply'
    is the same rollout number and the number of the scripted reply to give.

    Each rollout follows one of `scripts`: the first rollout the first script,
    and so on, starting over when there are more rollouts than scripts.
    """

    def __init__(self, scripts: list[list[dict]]):
        self.scripts = scripts
        self.rollouts: list[str] = []               # each rollout's system prompt (it names the rollout's container)
        self.conversations: dict[int, list] = {}    # what each rollout had been shown at its last turn

    def get_stop_sequences(self):
        return []

    def create_conversation_prefix_with_tools(self, tools, system_prompt):
        self.rollouts.append(system_prompt)         # called once per rollout, in the group's order
        return [{"role": "system", "content": system_prompt}]

    def build_generation_prompt(self, messages, **_):
        rollout = self.rollouts.index(messages[0]["content"])
        self.conversations[rollout] = list(messages)
        return tinker.ModelInput.from_ints([rollout, len(messages)])

    def parse_response(self, tokens):
        rollout, turn = tokens
        return self.scripts[rollout % len(self.scripts)][turn], ParseTermination.STOP_SEQUENCE


class ScriptedPolicy(TokenCompleter):
    """Stands in for the model: gives each rollout's scripted replies in order."""

    async def __call__(self, model_input, stop, *, max_tokens=None):
        rollout, messages = model_input.to_ints()
        # Two messages at the start (system, task); each turn adds a reply and one tool result.
        return TokensWithLogprobs(tokens=[rollout, (messages - 2) // 2], maybe_logprobs=[0.0, 0.0])


def run_group(scripts: list[list[str]], tmp_path, monkeypatch, *, task: str = TASK, warehouse: str = "snowflake",
              group_size: int | None = None, host=None, destination=None, expect_error=None, **builder_options):
    """Run one group of rollouts through the cookbook's runner. Rollout number i sends the
    commands of scripts[i] (starting over when the group is larger) and then says it is finished."""
    replies = [[reply_with_command(c) for c in commands] + [{"role": "assistant", "content": "Finished."}]
               for commands in scripts]
    renderer = ScriptedRenderer(replies)
    monkeypatch.setattr(env_module.tokenizer_utils, "get_tokenizer", lambda model_name: None)
    monkeypatch.setattr(env_module.model_info, "get_recommended_renderer_name", lambda model_name: "scripted")
    monkeypatch.setattr(env_module, "get_renderer", lambda name, tokenizer: renderer)
    write_stand_in_ground_truth(tmp_path / "gt", task, warehouse)

    stack = SimulatedStack()
    host = host or StandInHost()
    host.stack = stack
    destination = destination or StandInDestination(name=warehouse)
    destination.stack = stack
    airbyte = StandInAirbyte(destination)
    options = {"max_turns": max(len(r) for r in replies) + 2, **builder_options}
    builder = EltEnvGroupBuilder(task=task, group_size=group_size or len(scripts), model_name="scripted", host=host,
                                 destination=destination, airbyte=airbyte, ground_truth_dir=tmp_path / "gt",
                                 records_dir=tmp_path / "records", **options)
    group = None
    if expect_error:
        with pytest.raises(expect_error):
            asyncio.run(do_group_rollout(builder, ScriptedPolicy()))
    else:
        group = asyncio.run(do_group_rollout(builder, ScriptedPolicy()))
    # The runner returns a group's rollouts in the order they finished, so rewards are compared sorted.
    return SimpleNamespace(group=group, builder=builder, host=host, destination=destination, airbyte=airbyte,
                           renderer=renderer, rewards=sorted(group.get_total_rewards()) if group else None)


def nothing_left(run) -> bool:
    """Has everything the group started been removed again?"""
    started = len(run.host.scripts_run("start_agent_container.sh"))
    return (run.destination.databases == set() and run.airbyte.workspaces == set() and run.builder.rollouts == []
            and len(run.host.scripts_run("remove_rollout.sh")) == started)


# ---------------------------------------------------------------------------
# Every task
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("task", ALL_TASKS)
def test_every_task_runs_end_to_end(task, tmp_path, monkeypatch):
    """Two rollouts of the task: one loads every table and builds every model, one does nothing.
    What differs between tasks is all read from the task's own files: its tables and where each
    must come from (all five kinds of source occur), its data models, its instruction."""
    run = run_group([solution(task), []], tmp_path, monkeypatch, task=task)
    assert run.rewards == [0.0, 1.0]
    solved = next(grade for grade in run.builder.grades.values() if grade.reward == 1.0)
    assert [t.name for t in solved.tables] == list(official.source_table_rows(task))
    assert sorted(m.name for m in solved.models) == sorted(official.data_model_names(task, "snowflake"))
    assert f"`{task}`" in run.renderer.conversations[0][1]["content"]
    assert nothing_left(run)


# ---------------------------------------------------------------------------
# Other warehouses
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("warehouse", OTHER_WAREHOUSES)
@pytest.mark.parametrize("task", ["human_resources", "address"])      # three and all five kinds of source
def test_the_same_environment_runs_under_another_warehouses_name(task, warehouse, tmp_path, monkeypatch):
    """The environment is handed a destination and never names a warehouse itself. Here the stand-in
    destination carries the name of one of the benchmark's other warehouses, and nothing else changes:
    the task's files, the wording of the prompt and the section of config.yaml all follow the name."""
    run = run_group([solution(task, warehouse), []], tmp_path, monkeypatch, task=task, warehouse=warehouse)
    assert run.rewards == [0.0, 1.0] and nothing_left(run)
    system, instruction = (message["content"] for message in run.renderer.conversations[0][:2])
    assert warehouse.capitalize() in instruction and "Snowflake" not in system + instruction
    request = json.loads(run.host.inputs[0][1])
    assert request["destination"] == warehouse and warehouse in request["config"] and "snowflake" not in request["config"]
    # The benchmark's API connector has a version per warehouse; a task with tables behind the API asks for its own.
    asked = {name for _, name in run.airbyte.connectors_asked_for}
    assert asked == ({warehouse} if task == "address" else set())


def test_the_environment_module_never_names_a_warehouse():
    """A new warehouse brings a file with the methods of destination.Destination (snowflake.py is the one
    that exists). That only works while the environment itself knows no warehouse. The other places that
    depend on the warehouse are covered in test_destination.py."""
    from pathlib import Path
    for module in ("env.py", "reward.py", "dataset.py", "airbyte.py", "sandbox.py"):
        text = (Path(env_module.__file__).parent / module).read_text().lower()
        code = "\n".join(line.split("#")[0] for line in text.splitlines())
        assert "import snowflake" not in code and "elt_env.snowflake" not in code and "from elt_env import snowflake" not in code


# ---------------------------------------------------------------------------
# Behaviour and reward, on one task
# ---------------------------------------------------------------------------

def test_loading_through_airbyte_and_building_both_models_scores_full(tmp_path, monkeypatch):
    run = run_group([LOAD + BUILD] * 2, tmp_path, monkeypatch)
    assert run.rewards == [1.0, 1.0]
    assert all("reward 1.000" in (tmp_path / "records" / rollout_id / "grade.txt").read_text()
               for rollout_id in run.builder.grades)


def test_doing_nothing_scores_zero(tmp_path, monkeypatch):
    assert run_group([[]] * 2, tmp_path, monkeypatch).rewards == [0.0, 0.0]


def test_writing_the_tables_directly_earns_nothing_even_with_both_models_right(tmp_path, monkeypatch):
    by_hand = ["hand-load employee", "hand-load location", "hand-load position"]
    run = run_group([by_hand + BUILD] * 2, tmp_path, monkeypatch)
    assert run.rewards == [0.0, 0.0]
    assert all("Airbyte has no record of loading it" in grade.tables[0].reason for grade in run.builder.grades.values())


def test_one_wrong_model_earns_three_quarters(tmp_path, monkeypatch):
    run = run_group([LOAD + ["dbt build positions", "dbt build-wrong locations"]] * 2, tmp_path, monkeypatch)
    assert run.rewards == [0.75, 0.75]


def test_loading_two_of_three_tables_earns_a_share_and_the_models_do_not_count(tmp_path, monkeypatch):
    assert run_group([LOAD[:2] + BUILD] * 2, tmp_path, monkeypatch).rewards == [pytest.approx(1 / 3)] * 2


def test_building_the_models_without_loading_anything_earns_nothing(tmp_path, monkeypatch):
    assert run_group([BUILD], tmp_path, monkeypatch, group_size=2).rewards == [0.0, 0.0]


def test_loading_a_table_twice_through_airbyte_still_counts_here(tmp_path, monkeypatch):
    """The simulated warehouse does not double rows. On the real one a second sync does, and the
    content check then fails the table: tests/test_dry_run_parity.py replays that from saved records."""
    assert run_group([LOAD + ["airbyte sync employee"] + BUILD] * 2, tmp_path, monkeypatch).rewards == [1.0, 1.0]


def test_each_rollout_in_a_group_is_graded_on_what_it_did_itself(tmp_path, monkeypatch):
    """One group, four rollouts that behave differently. Each has its own container, database and
    Airbyte workspace, and each one's reward is for what it did itself."""
    scripts = [LOAD + BUILD, [], LOAD + ["dbt build positions", "dbt build-wrong locations"], LOAD]
    run = run_group(scripts, tmp_path, monkeypatch)
    assert run.rewards == [0.0, 0.5, 0.75, 1.0]
    containers = {command[5] for command in run.host.commands if command[:2] == ["docker", "exec"]}
    assert len(containers) == 3 and len(run.builder.grades) == 4      # the do-nothing rollout ran no command
    assert nothing_left(run)


# ---------------------------------------------------------------------------
# What the model sees
# ---------------------------------------------------------------------------

def test_the_model_is_given_the_official_instruction_and_sees_what_its_commands_print(tmp_path, monkeypatch):
    run = run_group([LOAD + BUILD], tmp_path, monkeypatch)
    system, task_message, *turns = run.renderer.conversations[0]
    assert task_message["content"] == official.task_instruction(TASK, "snowflake")
    assert "bash: run a shell command in the container" in system["content"]
    # Reply, tool result, reply, tool result, ...: each command's output comes back before the next reply.
    first_reply, first_result = turns[0], turns[1]
    assert first_reply["tool_calls"][0].function.name == "bash" and first_result["role"] == "tool"
    assert json.loads(first_result["content"]) == {"exit_code": 0, "stdout": "synced employee", "stderr": ""}


def test_a_rollout_that_runs_out_of_turns_is_graded_on_what_it_left(tmp_path, monkeypatch):
    run = run_group([LOAD + BUILD] * 2, tmp_path, monkeypatch, max_turns=3)     # stopped after the three loads
    assert run.rewards == [0.5, 0.5] and nothing_left(run)


# ---------------------------------------------------------------------------
# When things fail
# ---------------------------------------------------------------------------

class WarehouseWithAnOutage(StandInDestination):
    """The content check cannot be run for a rollout that sent the made-up command `hand-load outage`."""

    def check_source_tables(self, database, task, login):
        tables = super().check_source_tables(database, task, login)
        if "outage" in self.stack.tables.get(database, set()):
            return [SourceTable(table.name, table.rows_expected, UNCHECKED) for table in tables]
        return tables


class HostWhereOneCommandHangs(StandInHost):
    """The made-up command `wait-forever` does not come back."""

    async def run(self, command, stdin=None, timeout=None):
        if command[:2] == ["docker", "exec"] and b"wait-forever" in (stdin or b""):
            await asyncio.sleep(60)
        return await super().run(command, stdin=stdin, timeout=timeout)


def test_a_rollout_that_cannot_be_graded_is_dropped_and_the_rest_of_the_group_goes_on(tmp_path, monkeypatch):
    """A failed grading is not a reward of zero: that rollout is left out of the group, so that
    nothing is trained on a number that says nothing about what the rollout did."""
    scripts = [LOAD + BUILD, ["hand-load outage"] + LOAD + BUILD, LOAD + BUILD]
    run = run_group(scripts, tmp_path, monkeypatch, destination=WarehouseWithAnOutage())
    assert run.rewards == [1.0, 1.0]
    assert [error.error_type for error in run.group.rollout_errors] == ["GradingFailed"]
    (why,) = run.builder.not_graded.values()
    assert why.startswith("GradingFailed: table ") and "content check did not run" in why
    assert nothing_left(run)


def test_a_group_in_which_no_rollout_can_be_graded_is_an_error_and_is_still_removed(tmp_path, monkeypatch):
    run = run_group([["hand-load outage"] + LOAD + BUILD] * 2, tmp_path, monkeypatch,
                    destination=WarehouseWithAnOutage(), expect_error=AllTrajectoriesFailedError)
    assert nothing_left(run)


def test_a_rollout_that_reaches_its_time_limit_is_graded_on_what_it_left(tmp_path, monkeypatch):
    """Stalling is worth what stopping is worth. Were these rollouts dropped, one on its way to a 0
    would do better by stalling, because a 0 is pushed down against its group and a dropped one is not."""

    class HostWhereACommandRunsUntilItIsStopped(StandInHost):
        async def run(self, command, stdin=None, timeout=None):
            if command[:2] == ["docker", "exec"] and b"wait-forever" in (stdin or b""):
                await asyncio.sleep(int(command[command.index("timeout") + 2]))     # the limit set inside the container
                return HostResult(124, "", "")
            return await super().run(command, stdin=stdin, timeout=timeout)

    # The limit is far above what a scripted rollout needs (hundredths of a second), so that
    # only the ones that stall can run into it, however slow the machine.
    scripts = [LOAD + BUILD, ["wait-forever"] + LOAD + BUILD, LOAD + ["wait-forever"] + BUILD, LOAD + BUILD + ["wait-forever"]]
    run = run_group(scripts, tmp_path, monkeypatch, host=HostWhereACommandRunsUntilItIsStopped(), rollout_time_limit=4)
    assert not run.group.rollout_errors and not run.builder.not_graded
    assert [line.split(": ")[1] for line in run.builder.describe_endings()] == ["ended by its time limit and graded on what it left"] * 3
    ended = sorted((reward, str(trajectory.stop_reason), len(trajectory.transitions))
                   for reward, trajectory in zip(run.group.get_total_rewards(), run.group.trajectories_G))
    # What came after the limit was not run. The command that stalled is the last turn, so it is trained on too.
    assert ended == [(0.0, "rollout_timeout", 1), (0.5, "rollout_timeout", len(LOAD) + 1),
                     (1.0, "completed", len(LOAD + BUILD) + 1), (1.0, "rollout_timeout", len(LOAD + BUILD) + 1)]
    assert nothing_left(run)


def test_a_rollout_that_hangs_on_our_side_is_dropped_and_the_reason_is_kept(tmp_path, monkeypatch):
    """A connection that never answers is not the rollout's doing. The cookbook's timeout, set far behind the limit, ends it."""
    monkeypatch.setattr(env_module, "GRADING_ALLOWANCE", 2)
    run = run_group([LOAD + BUILD, ["wait-forever"], LOAD + BUILD], tmp_path, monkeypatch,
                    host=HostWhereOneCommandHangs(), rollout_time_limit=2)
    assert run.rewards == [1.0, 1.0] and len(run.group.rollout_errors) == 1
    assert list(run.builder.not_graded.values()) == ["it was stopped before it could be graded"]
    assert "NOT GRADED, left out of its group: it was stopped" in run.builder.describe_endings()[-1]
    assert nothing_left(run)


def test_a_group_whose_container_cannot_be_started_is_an_error_and_is_still_removed(tmp_path, monkeypatch):
    host = StandInHost()
    host.fail_container_start = True
    run = run_group([LOAD + BUILD] * 2, tmp_path, monkeypatch, host=host, expect_error=Exception)
    assert run.destination.databases == set() and run.airbyte.workspaces == set() and run.builder.rollouts == []


def test_a_changed_source_fails_the_grading_of_every_rollout_that_was_running(tmp_path, monkeypatch):
    """Rollouts of a task share its source databases. If one is altered while they run, the content
    check would compare against the wrong data, so none of them is scored."""

    class HostWhereASourceChanges(StandInHost):
        async def run(self, command, stdin=None, timeout=None):
            if command[:2] == ["docker", "exec"] and b"tamper" in (stdin or b""):
                self.source_fingerprint = "someone-changed-a-source"
            return await super().run(command, stdin=stdin, timeout=timeout)

    run = run_group([LOAD + BUILD, ["tamper"] + LOAD + BUILD], tmp_path, monkeypatch,
                    host=HostWhereASourceChanges(), expect_error=AllTrajectoriesFailedError)
    assert nothing_left(run)


# ---------------------------------------------------------------------------
# Towards training
# ---------------------------------------------------------------------------

def test_a_groups_rewards_become_the_numbers_the_optimizer_is_given(tmp_path, monkeypatch):
    """The cookbook's own two steps between a group of rollouts and an optimizer step: centre each
    reward on the group's mean, and attach the result to every token the rollout's policy produced.
    A rollout that did better than its group is pushed up, one that did worse is pushed down."""
    scripts = [LOAD + BUILD, [], LOAD + ["dbt build positions", "dbt build-wrong locations"], LOAD + BUILD]
    run = run_group(scripts, tmp_path, monkeypatch)
    assert run.rewards == [0.0, 0.75, 1.0, 1.0]

    advantages = compute_advantages([run.group])
    assert sorted(advantages[0].tolist()) == pytest.approx([-0.6875, 0.0625, 0.3125, 0.3125])     # reward - 0.6875

    data, where_from = assemble_training_data([run.group], advantages)
    assert len(data) == sum(len(trajectory.transitions) for trajectory in run.group.trajectories_G)
    for datum, origin in zip(data, where_from):
        weights = datum.loss_fn_inputs["advantages"].to_torch()
        on_the_policys_tokens = weights[datum.loss_fn_inputs["mask"].to_torch() > 0]
        assert len(on_the_policys_tokens) > 0
        assert on_the_policys_tokens.tolist() == pytest.approx(
            [advantages[0][origin["traj_idx"]].item()] * len(on_the_policys_tokens))


def test_a_group_with_equal_rewards_gives_the_optimizer_nothing(tmp_path, monkeypatch):
    """Why a task every rollout solves (or none does) teaches nothing: the centred rewards are all zero."""
    run = run_group([LOAD + BUILD] * 3, tmp_path, monkeypatch)
    advantages = compute_advantages([run.group])
    assert advantages[0].tolist() == [0.0, 0.0, 0.0]
    data, _ = assemble_training_data([run.group], advantages)
    assert all(float(datum.loss_fn_inputs["advantages"].to_torch().abs().sum()) == 0.0 for datum in data)


# ---------------------------------------------------------------------------
# The example in the README
# ---------------------------------------------------------------------------

def readme_example() -> str:
    """The Python block under "The environment from your own code" in the README."""
    from pathlib import Path
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    section = readme.split("### The environment from your own code, without credentials", 1)[1]
    return section.split("```python\n", 1)[1].split("```", 1)[0]


def test_the_readmes_example_runs_as_printed_and_prints_the_reward_it_says(capsys):
    """Nothing is replaced here: the example builds the environment the way an outside test would,
    with the model's real prompt format, no key and (as for every test) outside connections refused."""
    exec(compile(readme_example(), "README example", "exec"), {"__name__": "__main__"})
    assert capsys.readouterr().out.strip() == "1.0"


@pytest.mark.parametrize("change, reward", [("destination.models_built = False", "0.5"),
                                            ("destination.models_built = destination.tables_loaded = False", "0.0")])
def test_the_readmes_example_gives_the_other_rewards_it_mentions(change, reward, capsys):
    example = readme_example()
    line = "    destination = StandInDestination()"
    assert example.count(line) == 1
    exec(compile(example.replace(line, line + "\n    " + change, 1), "README example", "exec"), {"__name__": "__main__"})
    assert capsys.readouterr().out.strip() == reward
