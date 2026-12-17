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
import tinker
from tinker_cookbook.renderers.base import ParseTermination, ToolCall, UnparsedToolCall
from tinker_cookbook.rl.types import InitialObservationOverflow

import elt_env.env as env_module
from elt_env.env import EltEnvGroupBuilder, GradingFailed
from elt_env.reward import CandidateProblem
from elt_env.sandbox import HostResult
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


class SlowHost(StandInHost):
    """A VM on which starting and removing a rollout take a while, to see how many run at the same time.

    With `together` set, each start (and each removal) waits until that many are under way before
    it goes on, so a test of "side by side" does not depend on how fast the machine is. If they
    never are (the code runs them one after another), the wait gives up after a few seconds and
    the test's own check fails.
    """

    def __init__(self, together: int = 0):
        super().__init__()
        self.together = together
        self.running_now: dict[str, int] = {}
        self.most_at_once: dict[str, int] = {}
        self.fail_first_start = False

    async def run(self, command, stdin=None, timeout=None) -> HostResult:
        script = command[1].rsplit("/", 1)[-1] if len(command) > 1 else ""
        if script not in ("start_agent_container.sh", "remove_rollout.sh"):
            return await super().run(command, stdin=stdin, timeout=timeout)
        first_start = script == "start_agent_container.sh" and not self.scripts_run(script)
        self.running_now[script] = self.running_now.get(script, 0) + 1
        self.most_at_once[script] = max(self.most_at_once.get(script, 0), self.running_now[script])
        try:
            if self.fail_first_start and first_start:
                self.commands.append(list(command))
                return HostResult(1, "", "docker: no such image")       # fails at once, while the others are busy
            for _ in range(500):                                         # at most five seconds
                if self.most_at_once[script] >= self.together:
                    break
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.01)
            return await super().run(command, stdin=stdin, timeout=timeout)
        finally:
            self.running_now[script] -= 1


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
    # (Rollouts start side by side, so what was sent is matched to its rollout by name, not by position.)
    sent = {command[2]: (command[3], json.loads(stdin)) for command, stdin in host.inputs
            if command[1].endswith("start_agent_container.sh")}
    assert set(sent) == {first.rollout_id, second.rollout_id}
    for rollout in (first, second):
        task, request = sent[rollout.rollout_id]
        assert task == TASK and request["destination"] == "snowflake"
        assert request["config"]["snowflake"]["config"]["database"] == rollout.database
        assert request["config"]["Airbyte"]["config"]["workspace_id"] == rollout.airbyte_workspace


def test_each_rollout_gets_its_own_login_and_it_never_goes_on_a_command_line(world):
    builder, host, destination, _ = world
    run(builder.make_envs())
    first, second = builder.rollouts
    assert first.login.username != second.login.username and first.login.password != second.login.password
    sent = {command[2]: json.loads(stdin)["config"]["snowflake"]["config"]
            for command, stdin in host.inputs if command[1].endswith("start_agent_container.sh")}
    for r in (first, second):
        assert (sent[r.rollout_id]["username"], sent[r.rollout_id]["password"], sent[r.rollout_id]["role"]) == (
            r.login.username, r.login.password, r.login.role)
    every_argument = " ".join(word for command in host.commands for word in command)
    assert first.login.password not in every_argument and second.login.password not in every_argument
    # Callers get the passwords so they can blank them out of anything they save.
    assert sorted(builder.secrets) == sorted([first.login.password, second.login.password])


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


def test_a_groups_rollouts_are_started_side_by_side(world):
    builder, _, destination, airbyte = world
    builder.host, builder.group_size = SlowHost(together=4), 4
    envs = run(builder.make_envs())
    assert len(envs) == 4 and builder.host.most_at_once["start_agent_container.sh"] == 4
    # Each still got a database, a workspace and a container of its own.
    assert len(destination.databases) == len(airbyte.workspaces) == len({r.sandbox.container for r in builder.rollouts}) == 4


def test_when_one_start_fails_the_others_finish_first_and_nothing_is_left(world):
    """The caller cleans up as soon as make_envs raises. A start still under way then would
    create its container after the cleanup, and leave it behind."""
    builder, _, destination, airbyte = world
    host = builder.host = SlowHost()
    builder.group_size, host.fail_first_start = 4, True
    with pytest.raises(RuntimeError, match="could not start the container"):
        run(builder.make_envs())
    assert host.running_now["start_agent_container.sh"] == 0             # nothing is still starting
    assert len(builder.rollouts) == 4 and len(destination.databases) == 4
    assert sum(r.sandbox is not None for r in builder.rollouts) == 3     # the other three did start
    run(builder.cleanup())
    assert destination.databases == set() and airbyte.workspaces == set()
    assert len(host.scripts_run("remove_rollout.sh")) == 4 and builder.rollouts == []


def test_a_run_stopped_while_rollouts_are_being_set_up_leaves_nothing_behind(world):
    """Creating a rollout's database happens in a thread, and a thread cannot be stopped. If the
    start were abandoned at that moment, the database would appear afterwards with nobody knowing."""
    import threading
    builder, _, destination, airbyte = world
    host = builder.host = SlowHost()
    builder.group_size = 3
    create = destination.create_rollout_space
    creating, go_on = threading.Semaphore(0), threading.Event()

    def held_create(database, task):
        creating.release()                      # this creation is under way ...
        assert go_on.wait(timeout=30)           # ... and stays so until the test lets it finish
        return create(database, task)

    destination.create_rollout_space = held_create

    async def stop_during_setup():
        setting_up = asyncio.ensure_future(builder.make_envs())
        for _ in range(3):                      # wait until all three databases are being created
            assert await asyncio.to_thread(creating.acquire, timeout=30)
        assert destination.databases == set()   # none exists yet
        setting_up.cancel()
        await asyncio.sleep(0)                  # the cancellation has reached make_envs
        go_on.set()
        with pytest.raises(asyncio.CancelledError):
            await setting_up
        # Every start was left to finish, so all of it is on record ...
        assert len(destination.databases) == 3 and all(r.login and r.sandbox for r in builder.rollouts)
        await builder.cleanup()                 # ... and all of it is removed.

    run(stop_during_setup())
    assert destination.databases == set() and airbyte.workspaces == set()
    assert len(host.scripts_run("remove_rollout.sh")) == 3


def test_the_sources_are_looked_at_once_per_group(world):
    builder, host, *_ = world
    run(builder.make_envs())
    assert len([c for c in host.commands if c[-2].endswith("source_fingerprint.py")]) == 1
    assert {r.sources_at_start for r in builder.rollouts} == {host.source_fingerprint}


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
    databases_before = set(destination.databases)
    with pytest.raises(SourcesChanged, match="reload it"):
        run(later_group.make_envs())
    # Noticed before anything was created for the later group.
    assert later_group.rollouts == [] and destination.databases == databases_before
    run(builder.cleanup())


def test_the_environments_own_time_is_logged_with_the_grade(world):
    """Setting up and grading, part by part, so a run shows where the environment itself spends time."""
    builder, *_ = world
    env = run(builder.make_envs())[0]
    metrics = run(env.message_env.step(FINISHED)).metrics
    for part in ("setup_fingerprint_seconds", "setup_warehouse_seconds", "setup_airbyte_seconds",
                 "setup_container_seconds", "grading_fingerprint_seconds", "grading_tables_seconds",
                 "grading_airbyte_seconds", "grading_models_seconds"):
        assert metrics[part] >= 0.0


def test_a_rollout_stopped_by_the_turn_limit_is_still_graded(world):
    builder, *_ = world
    builder.max_turns = 1
    env = run(builder.make_envs())[0]
    step = run(env.message_env.step(bash_call("echo still working")))
    assert step.episode_done and step.reward == 1.0 and step.metrics["max_turns"] == 1.0


def test_the_tool_description_names_only_programs_the_agent_image_has():
    """The benchmark's image has a Postgres library for Python and no psql program."""
    from elt_env import official
    import re
    named = re.search(r"All commands — (.*?), etc\.", env_module.TOOL_PARAGRAPH).group(1).split(", ")
    assert named == ["terraform", "dbt", "python", "aws"]
    image = (official.benchmark_dir() / "agents" / "SWE-agent" / "docker" / "elt-swe" / "Dockerfile").read_text()
    assert "postgresql-client" not in image and all(word in image for word in ("terraform", "dbt-core", "awscli", "FROM python"))


# ---------------------------------------------------------------------------
# A rollout the cookbook ends by itself is graded too
# ---------------------------------------------------------------------------
#
# The cookbook ends a rollout without calling the reward function when a reply reaches the
# limit on tokens for a turn, when the conversation no longer fits the context window, and
# when a reply cannot be read. Its own reward for these is -0.1. Here each one is graded on
# the warehouse instead. These tests go through `env.step`, as the cookbook's runner does.

class ScriptedRenderer(FakeRenderer):
    """A prompt format that "reads" each reply as the next message it was given, and whose prompts
    have a chosen length (for the context window)."""

    def __init__(self, replies=(), prompt_tokens=3):
        self.replies = list(replies)
        self.prompt_tokens = prompt_tokens

    def build_generation_prompt(self, messages, **kwargs):
        return tinker.ModelInput.from_ints(list(range(self.prompt_tokens)))

    def parse_response(self, action):
        return self.replies.pop(0)


def cookbook_ended(world, monkeypatch, replies=(), prompt_tokens=3, **builder_options):
    """One rollout's environment, with a prompt format that gives the scripted replies."""
    builder, _, destination, _ = world
    renderer = ScriptedRenderer(replies, prompt_tokens)
    monkeypatch.setattr(env_module, "get_renderer", lambda name, tokenizer: renderer)
    for name, value in builder_options.items():
        setattr(builder, name, value)
    return builder, destination, run(builder.make_envs())[0]


CUT_OFF = {"stop_reason": "length"}      # what the cookbook's runner passes when a reply reached the token limit
UNREADABLE = ({"role": "assistant", "content": "", "unparsed_tool_calls": [
    UnparsedToolCall(raw_text='<tool_call>{"name": "bash", oops', error="Invalid JSON")]}, ParseTermination.STOP_SEQUENCE)
BROKEN_OFF = ({"role": "assistant", "content": "half a rep"}, ParseTermination.MALFORMED)


def test_a_reply_cut_off_at_the_token_limit_ends_the_rollout_with_its_grade(world, monkeypatch):
    """The warehouse holds a finished pipeline; the last reply ran too long. That is still a finished pipeline."""
    builder, _, env = cookbook_ended(world, monkeypatch)
    step = run(env.step([1, 2, 3], extra=CUT_OFF))
    assert step.episode_done and step.reward == 1.0
    assert step.metrics["stop/max_tokens"] == 1.0 and step.metrics["graded_after_cookbook_ended_it"] == 1.0
    assert step.metrics["official_models_matched"] == 2                       # the grade's own numbers are logged
    assert builder.grades[builder.rollouts[0].rollout_id].reward == 1.0
    assert "reward 1.000" in (builder.records_dir / builder.rollouts[0].rollout_id / "grade.txt").read_text()


def test_a_reply_cut_off_before_anything_was_built_scores_zero_not_less(world, monkeypatch):
    builder, destination, env = cookbook_ended(world, monkeypatch)
    destination.tables_loaded = destination.models_built = False
    assert run(env.step([1, 2, 3], extra=CUT_OFF)).reward == 0.0


@pytest.mark.parametrize("reply, why", [(UNREADABLE, "parse_error"), (BROKEN_OFF, "parse_error")],
                         ids=["a tool call that cannot be read", "a reply that broke off"])
def test_a_reply_that_cannot_be_read_ends_the_rollout_with_its_grade(world, monkeypatch, reply, why):
    builder, destination, env = cookbook_ended(world, monkeypatch, replies=[reply])
    destination.models_built = False                                          # tables loaded, no models: 0.5
    step = run(env.step([1, 2, 3]))
    assert step.episode_done and step.reward == 0.5 and step.metrics[why] == 1.0
    assert step.metrics["graded_after_cookbook_ended_it"] == 1.0


def test_with_the_run_scripts_retry_rule_an_unreadable_reply_is_retried_then_graded(world, monkeypatch):
    """train.py, evaluate.py and model_rollout.py let a rollout try again twice after a tool call that cannot
    be read. The tries earn nothing either way, and when they are used up the warehouse is graded."""
    from tinker_cookbook.rl.rollout_limits import ParseErrorPolicy
    builder, destination, env = cookbook_ended(world, monkeypatch, replies=[UNREADABLE] * 3,
                                               parse_error_policy=ParseErrorPolicy(max_consecutive=2))
    destination.models_built = False
    first, second = run(env.step([1])), run(env.step([1]))
    assert not first.episode_done and not second.episode_done and first.reward == second.reward == 0.0
    assert not builder.grades                                                 # nothing is graded while it may still go on
    last = run(env.step([1]))
    assert last.episode_done and last.reward == 0.5 and last.metrics["stop/parse_error"] == 1.0
    assert last.metrics["graded_after_cookbook_ended_it"] == 1.0


def test_a_conversation_that_outgrew_the_context_window_ends_the_rollout_with_its_grade(world, monkeypatch):
    """The first prompt fits; after one command the next prompt would not. The cookbook stops there."""
    builder, _, env = cookbook_ended(world, monkeypatch, replies=[(bash_call("echo hello"), ParseTermination.STOP_SEQUENCE)],
                                     max_trajectory_tokens=10, max_generation_tokens=1)
    env._inner.renderer.prompt_tokens = 50      # the conversation after the command
    step = run(env.step([1, 2, 3]))
    assert step.episode_done and step.reward == 1.0 and step.metrics["context_overflow"] == 1.0


def test_a_task_whose_first_prompt_is_already_too_long_is_graded_as_nothing_done(world, monkeypatch):
    builder, destination, env = cookbook_ended(world, monkeypatch, prompt_tokens=50,
                                               max_trajectory_tokens=10, max_generation_tokens=1)
    destination.tables_loaded = destination.models_built = False
    first = run(env.initial_observation())
    assert isinstance(first, InitialObservationOverflow) and first.reward == 0.0
    assert first.metrics["stop/max_tokens"] == 1.0 and first.metrics["graded_after_cookbook_ended_it"] == 1.0


class Clock:
    """Stands in for `time` in env.py, so a test can let time pass."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now


def test_a_reply_that_comes_after_the_time_limit_is_not_run_and_the_rollout_is_graded(world, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(env_module, "time", clock)
    builder, destination, env = cookbook_ended(world, monkeypatch, replies=[(bash_call("echo hello"), ParseTermination.STOP_SEQUENCE)] * 2,
                                               rollout_time_limit=1800)
    destination.models_built = False
    run(env.initial_observation())
    clock.now += 1799
    assert not run(env.step([1])).episode_done
    clock.now += 2
    step = run(env.step([1]))
    assert step.episode_done and step.reward == 0.5 and step.metrics["stop/rollout_timeout"] == 1.0
    commands = [given for command, given in builder.host.inputs if command[:2] == ["docker", "exec"]]
    assert commands == [b"echo hello"]                  # the first one only


def test_a_command_may_run_no_longer_than_the_rollout_has_left(world, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(env_module, "time", clock)
    builder, _, env = cookbook_ended(world, monkeypatch, replies=[(bash_call("sleep 9999"), ParseTermination.STOP_SEQUENCE)] * 2,
                                     rollout_time_limit=1800)
    run(env.initial_observation())
    run(env.step([1]))
    clock.now += 1750
    run(env.step([1]))
    limits = [command[command.index("timeout") + 2] for command in builder.host.commands if "timeout" in command]
    assert limits == ["600", "50"]                      # the usual limit of one command, then what was left


def test_commands_of_one_reply_that_come_after_the_limit_are_not_run(world, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(env_module, "time", clock)
    both = {**bash_call("first"), "tool_calls": bash_call("first")["tool_calls"] + bash_call("second")["tool_calls"]}
    builder, _, env = cookbook_ended(world, monkeypatch, replies=[(both, ParseTermination.STOP_SEQUENCE)], rollout_time_limit=1800)
    answer = builder.host.run

    async def slow(command, stdin=None, timeout=None):
        if command[:2] == ["docker", "exec"]:
            clock.now += 1801
        return await answer(command, stdin=stdin, timeout=timeout)

    builder.host.run = slow
    run(env.initial_observation())
    step = run(env.step([1]))
    assert step.episode_done and step.metrics["stop/rollout_timeout"] == 1.0 and step.reward == 1.0
    assert [given for command, given in builder.host.inputs if command[:2] == ["docker", "exec"]] == [b"first"]


def test_without_a_time_limit_a_rollout_has_all_the_time_it_needs(world, monkeypatch):
    builder, _, env = cookbook_ended(world, monkeypatch, replies=[(bash_call("echo hello"), ParseTermination.STOP_SEQUENCE)])
    run(env.initial_observation())
    assert not run(env.step([1])).episode_done and builder.rollout_strategy().per_rollout_timeout is None


def test_the_cookbooks_own_timeout_leaves_time_to_grade_a_rollout_that_used_all_of_its_own(world):
    builder, *_ = world
    builder.rollout_time_limit = 1800
    assert builder.rollout_strategy().per_rollout_timeout == 1800 + env_module.GRADING_ALLOWANCE
    # More than the grading's own limits add up to: the fingerprint, the content check twice, Airbyte's records,
    # and the data models, which are read side by side (counted, read, and both once more).
    assert env_module.GRADING_ALLOWANCE >= 600 + 2 * 600 + 300 + 2 * 600


def test_nothing_a_rollout_left_running_goes_on_while_it_is_graded(world):
    builder, host, destination, _ = world
    envs = run(builder.make_envs())
    order = []
    answer, check = host.run, destination.check_source_tables

    async def seen(command, stdin=None, timeout=None):
        order.append(command[:2] + command[-1:])
        return await answer(command, stdin=stdin, timeout=timeout)

    host.run = seen
    destination.check_source_tables = lambda *a: (order.append("the tables are checked"), check(*a))[1]
    run(envs[0].message_env.step(FINISHED))
    assert order[0] == ["docker", "pause", f"agent-{builder.rollouts[0].rollout_id}"]
    assert "the tables are checked" in order[1:]


def test_a_rollout_that_ended_by_itself_is_graded_once(world, monkeypatch):
    """The usual ending already called the reward function; the wrapper must not grade again."""
    builder, _, env = cookbook_ended(world, monkeypatch, replies=[(FINISHED, ParseTermination.STOP_SEQUENCE)])
    gradings = []
    grade_once = builder.collect_and_grade

    async def counted(rollout):
        gradings.append(rollout.rollout_id)
        return await grade_once(rollout)

    builder.collect_and_grade = counted
    step = run(env.step([1, 2, 3]))
    assert step.episode_done and step.reward == 1.0 and len(gradings) == 1
    assert "graded_after_cookbook_ended_it" not in step.metrics


def test_a_rollout_that_goes_on_is_not_graded(world, monkeypatch):
    builder, _, env = cookbook_ended(world, monkeypatch, replies=[(bash_call("echo hello"), ParseTermination.STOP_SEQUENCE)])
    step = run(env.step([1, 2, 3]))
    assert not step.episode_done and step.reward == 0.0 and not builder.grades


def test_a_failed_grading_at_such_an_ending_raises_instead_of_scoring_zero(world, monkeypatch):
    builder, destination, env = cookbook_ended(world, monkeypatch)
    destination.check_fails = True
    with pytest.raises(GradingFailed):
        run(env.step([1, 2, 3], extra=CUT_OFF))


def test_the_cookbooks_own_penalties_are_switched_off(world, monkeypatch):
    """Nothing the cookbook hands out by itself can reach the optimizer: both of its flat rewards are zero."""
    _, _, env = cookbook_ended(world, monkeypatch)
    assert env.failed_parse_reward == 0.0 and env.context_overflow_reward == 0.0
    assert env.message_env.failed_parse_reward == 0.0


# ---------------------------------------------------------------------------
# Cleaning up
# ---------------------------------------------------------------------------

def test_cleanup_removes_everything_without_any_grading(world):
    builder, host, destination, airbyte = world
    run(builder.make_envs())
    ids = [r.rollout_id for r in builder.rollouts]
    run(builder.cleanup())
    assert destination.databases == set() and airbyte.workspaces == set()
    assert sorted(c[2] for c in host.scripts_run("remove_rollout.sh")) == sorted(ids)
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


def test_cleanup_covers_rollouts_whose_setup_stopped_half_way(world):
    builder, host, destination, airbyte = world
    host.fail_container_start = True
    with pytest.raises(RuntimeError, match="could not start the container"):
        run(builder.make_envs())
    # The group's rollouts start side by side, so both got as far as the container.
    assert len(destination.databases) == 2 and len(airbyte.workspaces) == 2
    assert all(r.sandbox is None for r in builder.rollouts)
    run(builder.cleanup())
    assert destination.databases == set() and airbyte.workspaces == set()


def test_cleanup_covers_a_database_whose_creation_failed_part_way(world):
    """Creating a rollout's space is several statements. If one in the middle fails, the database
    made by the first is there although no login was ever handed back."""
    builder, _, destination, airbyte = world

    def create_then_fail(database, task):
        destination.databases.add(database)
        raise ConnectionError("lost the warehouse after `create database`")

    destination.create_rollout_space = create_then_fail
    with pytest.raises(ConnectionError):
        run(builder.make_envs())
    assert len(destination.databases) == 2 and all(r.login is None for r in builder.rollouts)
    run(builder.cleanup())
    assert destination.databases == set() and airbyte.workspaces == set()


def test_rollouts_are_removed_side_by_side_and_each_ones_steps_stay_in_order(world):
    builder, _, destination, airbyte = world
    host = builder.host = SlowHost(together=4)
    builder.group_size = 4
    run(builder.make_envs())
    order: list[str] = []
    delete_workspace, drop = airbyte.delete_workspace, destination.drop_rollout_space

    async def noting_delete(workspace):
        order.append("workspace " + workspace.rsplit("-", 1)[-1].upper())
        await delete_workspace(workspace)

    def noting_drop(database):
        order.append("database " + database.rsplit("_", 1)[-1])
        drop(database)

    airbyte.delete_workspace, destination.drop_rollout_space = noting_delete, noting_drop
    run(builder.cleanup())
    assert host.most_at_once["remove_rollout.sh"] == 4
    for unique in {entry.split()[1] for entry in order}:        # per rollout: workspace first, then database
        assert order.index("workspace " + unique) < order.index("database " + unique)
    assert destination.databases == set() and airbyte.workspaces == set() and builder.cleanup_seconds > 0


def test_cleanup_never_raises(world):
    builder, _, destination, airbyte = world
    run(builder.make_envs())

    def broken(database):
        raise ConnectionError("warehouse unreachable")

    destination.drop_rollout_space = broken
    run(builder.cleanup())      # must not raise; the Airbyte workspaces are still removed
    assert airbyte.workspaces == set()
