"""The group builder's wiring, with stand-ins for the VM, the warehouse and Airbyte
(elt_env/standins.py).

Needs no VM, no warehouse, no network and no credentials. What is checked is
the order of things: what a rollout is given, when the reward function is
called and what it does with a failed grading, and that cleanup removes
everything in every situation.

The made-up task reuses the names of the real human_resources task, because
the list of source tables and the task instruction are read from the
ELT-Bench checkout.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from tinker_cookbook.renderers.base import ToolCall

import elt_env.env as env_module
from elt_env.env import EltEnvGroupBuilder, GradingFailed
from elt_env.reward import CandidateProblem
from elt_env.standins import TASK, StandInAirbyte, StandInDestination, StandInHost, write_stand_in_ground_truth

class FakeRenderer:
    """Stands in for the model's prompt format, which needs a tokenizer download."""

    def get_stop_sequences(self):
        return []

    def create_conversation_prefix_with_tools(self, tools, system_prompt):
        return [{"role": "system", "content": system_prompt + "\n\nTOOLS: " + json.dumps([t["name"] for t in tools])}]


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A builder for a group of two, wired to the stand-ins."""
    monkeypatch.setattr(env_module.tokenizer_utils, "get_tokenizer", lambda model_name: None)
    monkeypatch.setattr(env_module.model_info, "get_recommended_renderer_name", lambda model_name: "fake")
    monkeypatch.setattr(env_module, "get_renderer", lambda name, tokenizer: FakeRenderer())
    write_stand_in_ground_truth(tmp_path / "gt")
    host, destination = StandInHost(), StandInDestination()
    airbyte = StandInAirbyte(destination)
    builder = EltEnvGroupBuilder(task=TASK, group_size=2, model_name="any", host=host, destination=destination,
                                 airbyte=airbyte, ground_truth_dir=tmp_path / "gt", records_dir=tmp_path / "records")
    return builder, host, destination, airbyte


def bash_call(command: str) -> dict:
    call = ToolCall(id="c1", function=ToolCall.FunctionBody(name="bash", arguments=json.dumps({"command": command})))
    return {"role": "assistant", "content": "", "tool_calls": [call]}


FINISHED = {"role": "assistant", "content": "Finished."}


def run(coroutine):
    return asyncio.run(coroutine)


# ---------------------------------------------------------------------------
# Setting up
# ---------------------------------------------------------------------------

def test_each_rollout_gets_its_own_database_workspace_and_container(world):
    builder, host, destination, airbyte = world
    envs = run(builder.make_envs())
    assert len(envs) == 2
    first, second = builder.rollouts
    assert first.database != second.database and {first.database, second.database} == destination.databases
    assert first.airbyte_workspace != second.airbyte_workspace
    assert first.sandbox.container != second.sandbox.container
    # The container script is told which task, database and Airbyte workspace this rollout has.
    started = host.scripts_run("start_agent_container.sh")
    assert [c[2:] for c in started] == [[r.rollout_id, TASK] for r in (first, second)]
    sent = [json.loads(stdin) for command, stdin in host.inputs if command[1].endswith("start_agent_container.sh")]
    assert [s["destination"] for s in sent] == ["snowflake", "snowflake"]
    assert [s["config"]["snowflake"]["config"]["database"] for s in sent] == [first.database, second.database]
    assert [s["config"]["Airbyte"]["config"]["workspace_id"] for s in sent] == [first.airbyte_workspace, second.airbyte_workspace]


def test_each_rollout_gets_its_own_login_and_it_never_goes_on_a_command_line(world):
    builder, host, destination, _ = world
    run(builder.make_envs())
    first, second = builder.rollouts
    assert first.login.username != second.login.username and first.login.password != second.login.password
    sent = [json.loads(stdin)["config"]["snowflake"]["config"]
            for command, stdin in host.inputs if command[1].endswith("start_agent_container.sh")]
    assert [(s["username"], s["password"], s["role"]) for s in sent] == [
        (r.login.username, r.login.password, r.login.role) for r in (first, second)]
    every_argument = " ".join(word for command in host.commands for word in command)
    assert first.login.password not in every_argument and second.login.password not in every_argument
    # Callers get the passwords so they can blank them out of anything they save.
    assert builder.secrets == [first.login.password, second.login.password]


def test_the_content_check_signs_in_as_the_rollout_being_graded(world):
    builder, _, destination, _ = world
    envs = run(builder.make_envs())
    run(envs[1].message_env.step(FINISHED))
    assert destination.checked_with == builder.rollouts[1].login


def test_the_model_is_shown_the_official_instruction_and_the_one_tool(world):
    builder, *_ = world
    env = run(builder.make_envs())[0]
    system, user = run(env.message_env.initial_observation())
    assert "You are a data engineer" in system["content"]            # the benchmark's own opening
    assert builder.rollouts[0].sandbox.container in system["content"]
    assert "bash" in system["content"] and "/workspace" in system["content"]
    assert "A reply without a tool call ends the task" in system["content"]
    assert user["content"].startswith("Build the ELT pipeline for the `human_resources` now.")
    assert "Databricks" not in system["content"] + user["content"]   # adapted to the warehouse in use


def test_a_tool_call_runs_in_that_rollouts_container(world):
    builder, host, *_ = world
    envs = run(builder.make_envs())
    step = run(envs[1].message_env.step(bash_call("echo hello")))
    assert not step.episode_done
    assert json.loads(step.next_messages[-1]["content"])["stdout"] == "ran: echo hello"
    executed = [c for c in host.commands if c[:2] == ["docker", "exec"]]
    assert len(executed) == 1 and builder.rollouts[1].sandbox.container in executed[0]
    assert "/workspace" in executed[0]


def test_several_commands_in_one_reply_run_one_after_another(world):
    """They share a shell and files, so the second must not start before the first ends."""
    builder, host, *_ = world
    events = []
    plain_run = host.run

    async def slow_first_run(command, stdin=None, timeout=None):
        if command[:2] == ["docker", "exec"]:
            text = stdin.decode()
            events.append(f"start {text}")
            await asyncio.sleep(0.05 if text == "first" else 0)
            events.append(f"end {text}")
        return await plain_run(command, stdin, timeout)

    host.run = slow_first_run
    env = run(builder.make_envs())[0]
    calls = [ToolCall(id=f"c{i}", function=ToolCall.FunctionBody(name="bash", arguments=json.dumps({"command": c})))
             for i, c in enumerate(["first", "second"])]
    run(env.message_env.step({"role": "assistant", "content": "", "tool_calls": calls}))
    assert events == ["start first", "end first", "start second", "end second"]


# ---------------------------------------------------------------------------
# The reward
# ---------------------------------------------------------------------------

def test_a_finished_rollout_is_graded_from_the_evidence(world):
    builder, *_ = world
    env = run(builder.make_envs())[0]
    step = run(env.message_env.step(FINISHED))
    assert step.episode_done and step.reward == 1.0
    assert step.metrics["official_models_matched"] == 2
    saved = builder.records_dir / builder.rollouts[0].rollout_id
    assert "reward 1.000" in (saved / "grade.txt").read_text()
    assert (saved / "airbyte_evidence.json").is_file()


def test_a_rollout_that_built_nothing_scores_zero(world):
    builder, _, destination, _ = world
    destination.tables_loaded = destination.models_built = False
    env = run(builder.make_envs())[0]
    assert run(env.message_env.step(FINISHED)).reward == 0.0


def test_each_rollout_is_graded_on_its_own_database(world):
    """Airbyte's records for one rollout must not count for its sibling."""
    builder, _, _, airbyte = world
    envs = run(builder.make_envs())
    first, second = builder.rollouts
    # Pretend the second rollout's Airbyte wrote into the first one's database.
    airbyte.database_of_workspace[second.airbyte_workspace] = first.database
    assert run(envs[0].message_env.step(FINISHED)).reward == 1.0
    assert run(envs[1].message_env.step(FINISHED)).reward == 0.0
    assert "different database" in builder.grades[second.rollout_id].tables[0].reason


def test_a_failed_grading_raises_instead_of_scoring_zero(world):
    builder, _, destination, _ = world
    destination.check_fails = True
    env = run(builder.make_envs())[0]
    with pytest.raises(GradingFailed, match="content check did not run"):
        run(env.message_env.step(FINISHED))


def test_a_table_the_graders_query_cannot_run_on_is_a_wrong_model_not_a_failed_grading(world):
    """For example a model built without its key column: the official query sorts by it."""
    builder, _, destination, _ = world
    destination.model_error = CandidateProblem("the grader's query failed on this table: invalid identifier 'POSITION_ID'")
    env = run(builder.make_envs())[0]
    step = run(env.message_env.step(FINISHED))
    assert step.reward == 0.5       # every table loaded, no model right
    assert "invalid identifier" in builder.grades[builder.rollouts[0].rollout_id].models[0].reason


def test_a_warehouse_failure_while_reading_a_model_is_a_failed_grading(world):
    builder, _, destination, _ = world
    destination.model_error = ConnectionError("warehouse unreachable")
    env = run(builder.make_envs())[0]
    with pytest.raises(GradingFailed, match="warehouse unreachable"):
        run(env.message_env.step(FINISHED))


def test_a_source_changed_during_the_rollout_is_a_failed_grading(world):
    """Rollouts share the task's source databases; if one was altered, the content check means nothing."""
    builder, host, *_ = world
    env = run(builder.make_envs())[0]
    host.source_fingerprint = "someone-changed-a-source"
    with pytest.raises(GradingFailed, match="a source of human_resources changed"):
        run(env.message_env.step(FINISHED))


def test_after_a_source_changed_no_later_group_of_the_run_is_started(world):
    """The change stays until someone reloads the source, so later rollouts could never load the right data."""
    from elt_env.env import SourcesChanged
    builder, host, destination, airbyte = world[:4]
    run(builder.make_envs())                                    # the run's first look at the sources
    host.source_fingerprint = "someone-changed-a-source"
    later_group = EltEnvGroupBuilder(task=TASK, group_size=2, model_name="any", host=host, destination=destination,
                                     airbyte=airbyte, ground_truth_dir=builder.ground_truth_dir,
                                     sources_seen=builder.sources_seen)
    with pytest.raises(SourcesChanged, match="reload it"):
        run(later_group.make_envs())
    run(later_group.cleanup()); run(builder.cleanup())


def test_a_rollout_stopped_by_the_turn_limit_is_still_graded(world):
    builder, *_ = world
    builder.max_turns = 1
    env = run(builder.make_envs())[0]
    step = run(env.message_env.step(bash_call("echo still working")))
    assert step.episode_done and step.reward == 1.0 and step.metrics["max_turns"] == 1.0


# ---------------------------------------------------------------------------
# Cleaning up
# ---------------------------------------------------------------------------

def test_cleanup_removes_everything_without_any_grading(world):
    builder, host, destination, airbyte = world
    run(builder.make_envs())
    ids = [r.rollout_id for r in builder.rollouts]
    run(builder.cleanup())
    assert destination.databases == set() and airbyte.workspaces == set()
    assert [c[2] for c in host.scripts_run("remove_rollout.sh")] == ids
    assert builder.rollouts == []


def test_cleanup_covers_rollouts_from_a_retry(world):
    """The cookbook calls make_envs again when it retries; the first set must not be forgotten."""
    builder, host, destination, airbyte = world
    run(builder.make_envs())
    run(builder.make_envs())
    assert len(builder.rollouts) == 4 and len(destination.databases) == 4
    run(builder.cleanup())
    assert destination.databases == set() and airbyte.workspaces == set()
    assert len(host.scripts_run("remove_rollout.sh")) == 4


def test_cleanup_covers_a_rollout_whose_setup_stopped_half_way(world):
    builder, host, destination, airbyte = world
    host.fail_container_start = True
    with pytest.raises(RuntimeError, match="could not start the container"):
        run(builder.make_envs())
    assert len(destination.databases) == 1 and len(airbyte.workspaces) == 1    # made before the failure
    run(builder.cleanup())
    assert destination.databases == set() and airbyte.workspaces == set()


def test_cleanup_never_raises(world):
    builder, _, destination, airbyte = world
    run(builder.make_envs())

    def broken(database):
        raise ConnectionError("warehouse unreachable")

    destination.drop_rollout_space = broken
    run(builder.cleanup())      # must not raise; the Airbyte workspaces are still removed
    assert airbyte.workspaces == set()
