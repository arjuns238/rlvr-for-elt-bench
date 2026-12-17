"""The ELT-Bench environment: one task, one group of rollouts.

The episode loop itself is the Tinker cookbook's (`build_agent_tool_env`): it
shows the model the task, runs the tool calls the model makes, and at the end
calls a reward function once. This file supplies what is specific to ELT-Bench:

  setting up   each rollout gets its own warehouse database, its own Airbyte
               workspace and its own container (`_start_rollout`)
  the tool     one bash tool that runs in that container (`BashTool`)
  the reward   collect the evidence the rollout left behind and hand it to
               reward.grade (`_reward_function`), however the rollout ended
               (`GradedHoweverItEnds`)
  cleaning up  remove all three again, whether or not the rollout was graded
               (`cleanup`)

`EltEnvGroupBuilder` is modelled on the cookbook's `HarborEnvGroupBuilder`
(tinker_cookbook/recipes/harbor_rl/harbor_env.py). That one cannot be used as
it is: it grades by running a test script inside the rollout's own container,
and here the grader must stay outside, because it holds the ground truth.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import math
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

import tinker
from tinker_cookbook import model_info, tokenizer_utils
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.renderers.base import Message
from tinker_cookbook.rl.rollout_limits import ParseErrorPolicy
from tinker_cookbook.rl.rollout_presets import RolloutConfig
from tinker_cookbook.rl.rollout_strategy import MinViableGroup, RolloutStrategy
from tinker_cookbook.rl.types import (STOP_METRIC_PREFIX, Env, EnvGroupBuilder, InitialObservationOverflow, StepResult,
                                      StopReason)
from tinker_cookbook.tool_use import ToolResult, build_agent_tool_env, simple_tool_result, tool

from elt_env import official
from elt_env.airbyte import (AirbyteOnHost, allowed_sources, declared_sources, sync_seconds, syncs_from_evidence,
                             without_secrets)
from elt_env.destination import Destination, RolloutLogin, refuse_excess_rights
from elt_env.reward import CandidateProblem, DataModel, Grade, grade
from elt_env.sandbox import DockerHost, DockerSandbox, shorten

logger = logging.getLogger(__name__)

AGENT_IMAGE = "elt-swe"                      # the benchmark's own image for agents
SOURCE_NETWORK = "elt-docker_elt_network"    # the Docker network of the task's source databases
WORKDIR = "/workspace"

# How long one grading may take after a rollout's own time is up, in seconds. Each read has a limit of
# its own (ten minutes for the content check and for each data model), and a read that reaches it
# because of what the rollout built counts against the rollout. So this is only reached when something
# on our side hangs, such as Tinker or the connection to the VM; the rollout is then dropped.
GRADING_ALLOWANCE = 3600

# The benchmark's own sentence names psql here, which its image does not have: 47 of 105 saved
# rollouts spent a command finding that out. The programs named below are all installed.
TOOL_PARAGRAPH = """TOOL USAGE:
  - bash: run a shell command in the container (cwd = `{workdir}`). All commands — terraform, dbt, python, aws, etc. — run here, and files are read and written with shell commands too. A command is stopped after {command_timeout} seconds.

Each reply should say briefly what you are going to do next and then make one tool call. A reply without a tool call ends the task, so only do that when the pipeline is finished or you give up."""


class SourcesChanged(RuntimeError):
    """A task's source data is no longer what it was when this run first looked at it.
    Until it is reloaded (scripts/vm/start_sources.sh <task>), no rollout of the task
    can pass the content check, so none is started."""


class GradingFailed(RuntimeError):
    """The evidence for a rollout could not be collected.

    Raised instead of returning a reward, so the cookbook's rollout strategy
    retries or drops the rollout. A zero here would be trained on as if the
    rollout had failed the task.
    """


class TimeLimit:
    """How long one rollout may still work. The clock starts when the rollout is shown its task."""

    def __init__(self, seconds: float | None):
        self._seconds = seconds
        self._ends_at: float | None = None
        self.ended_the_rollout = False

    def start(self) -> None:
        if self._seconds is not None:
            self._ends_at = time.monotonic() + self._seconds

    def left(self) -> float:
        return math.inf if self._ends_at is None else self._ends_at - time.monotonic()


class GradedHoweverItEnds(Env):
    """The cookbook's environment for one rollout, with one change: a rollout that is ended from
    outside is graded like any other.

    The cookbook's loop calls the reward function when the model stops making tool calls or the
    turns run out. In three other cases it ends the rollout without calling it and hands out a
    flat reward of its own (-0.1 by default):

      - a reply reached the limit on tokens for one turn;
      - the conversation no longer fits the model's context window;
      - a reply could not be read as a tool call.

    That number says the reply was malformed and nothing about the pipeline. The reward here is
    for what is in the warehouse, whatever the last reply looked like, as it already is for a
    rollout that runs out of turns. So when the cookbook ends a rollout that has not been graded,
    the reward function is called and its result replaces the cookbook's number. A rollout cut
    off before it loaded anything scores 0.0; one cut off after finishing scores what it built.
    The cookbook's own note on why the rollout ended (`stop/max_tokens`, `parse_error`) is kept.

    The time limit works the same way. When it has passed, nothing more is run and the rollout is
    graded on what it left. If it were dropped instead, as the cookbook's timeout does, a rollout
    on its way to a 0 would do better by stalling: the 0 is pushed down against its group, and a
    dropped rollout is not. The cookbook has a limit that keeps the rollout
    (RolloutLimits.rollout_timeout_seconds), but it can cut the grading short, it leaves out the
    command that was running, and a rollout that then cannot be graded takes its whole group along.

    If the grading cannot be done it raises, as it does at a normal ending, and the rollout is
    dropped from its group.
    """

    def __init__(self, inner: Env, grade_now, already_graded, time_limit: TimeLimit):
        self._inner = inner
        self._grade_now = grade_now                 # async () -> (reward, metrics)
        self._already_graded = already_graded       # () -> bool: has the reward function been called?
        self._time_limit = time_limit

    def __getattr__(self, name: str):
        # Everything else (`message_env`, the settings the cookbook's runner looks for) is the inner one's.
        if name.startswith("__") or name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)

    async def _graded(self, ended):
        if self._already_graded():
            return ended
        reward, metrics = await self._grade_now()
        return dataclasses.replace(ended, reward=reward,
                                   metrics={**ended.metrics, **metrics, "graded_after_cookbook_ended_it": 1.0})

    def _ended_by_time(self, result: StepResult) -> StepResult:
        self._time_limit.ended_the_rollout = True
        return dataclasses.replace(result, episode_done=True, metrics={
            **result.metrics, f"{STOP_METRIC_PREFIX}{StopReason.ROLLOUT_TIMEOUT}": 1.0})

    async def initial_observation(self):
        self._time_limit.start()
        first = await self._inner.initial_observation()
        return await self._graded(first) if isinstance(first, InitialObservationOverflow) else first

    async def step(self, action, *, extra=None):
        if self._time_limit.left() <= 0:        # the reply came too late: what it asks for is not run
            return await self._graded(self._ended_by_time(StepResult(
                reward=0.0, episode_done=True, next_observation=tinker.ModelInput.empty(), next_stop_condition=[])))
        result = await self._inner.step(action, extra=extra)
        if not result.episode_done and self._time_limit.left() <= 0:
            result = self._ended_by_time(result)
        return await self._graded(result) if result.episode_done else result


class BashTool:
    """The one tool a rollout has: run a shell command in its container."""

    def __init__(self, sandbox: DockerSandbox, command_timeout: int, time_limit: TimeLimit, max_output_chars: int = 16_000):
        self._sandbox = sandbox
        self._command_timeout = command_timeout
        self._time_limit = time_limit
        self._max_output_chars = max_output_chars

    @tool
    async def bash(self, command: Annotated[str, "The bash command to execute."]) -> ToolResult:
        """Run a bash command in the task's container. The working directory is /workspace."""
        left = self._time_limit.left()
        if left <= 0:           # an earlier command of the same reply used up the rollout's time
            return simple_tool_result(json.dumps({"exit_code": None, "stdout": "", "stderr": "not run: the time is up"}))
        # A command still running when the rollout's time is up is stopped then.
        result = await self._sandbox.run_command(command, timeout=math.ceil(min(self._command_timeout, left)))
        return simple_tool_result(json.dumps({
            "exit_code": result.exit_code,
            "stdout": shorten(result.stdout, self._max_output_chars),
            "stderr": shorten(result.stderr, self._max_output_chars),
        }))


def most_rows(expected: int) -> int:
    """The largest data model that is worth reading. A model with other rows than the ground truth is
    wrong whatever is in it; a far larger one could fill the memory of the process that trains."""
    return 10 * expected + 10_000


class Stopwatch:
    """Seconds spent in each named part of some work: call `lap(name)` when a part ends."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}
        self._last = time.monotonic()

    def lap(self, name: str) -> None:
        now = time.monotonic()
        self.seconds[name] = self.seconds.get(name, 0.0) + now - self._last
        self._last = now


@dataclass
class Rollout:
    """What one rollout owns. Filled in as each piece is created, so that
    cleanup can remove exactly what exists if setting up stops half way."""
    rollout_id: str
    database: str
    space_requested: bool = False          # the warehouse was asked for a database (it may exist even if that failed)
    login: RolloutLogin | None = None      # set once the database and its login exist
    sources_at_start: str = ""             # fingerprint of the task's sources when the rollout began
    api_connector: str = ""                # id of the benchmark's API connector in this rollout's Airbyte workspace
    airbyte_workspace: str | None = None
    sandbox: DockerSandbox | None = None
    seconds: dict[str, float] = field(default_factory=dict)   # where the environment's own time went, part by part
    grading_begun: bool = False            # the reward function has been called for this rollout


class EltEnvGroupBuilder(EnvGroupBuilder):
    """Builds `group_size` rollouts of one ELT-Bench task."""

    def __init__(
        self,
        task: str,
        group_size: int,
        model_name: str,
        host: DockerHost,
        destination: Destination,           # e.g. elt_env.snowflake.SnowflakeDestination
        airbyte: AirbyteOnHost,
        ground_truth_dir: Path,             # holds <task>/<model>.csv for this warehouse
        renderer_name: str | None = None,
        max_turns: int = 60,
        command_timeout: int = 600,
        max_trajectory_tokens: int | None = None,
        max_generation_tokens: int | None = None,
        parse_error_policy: ParseErrorPolicy | None = None,    # None: one unparseable tool call ends the rollout
        rollout_time_limit: float | None = None,   # seconds; a rollout still running then is stopped and graded as it is
        host_scripts: str = "elt-env/scripts/vm",   # relative to the login's home folder on the host
        records_dir: Path | None = None,    # where to save each rollout's grade and Airbyte's records
        restricted_network: bool = True,    # the container's internet access is closed (start_agent_container.sh)
        sources_seen: dict[str, str] | None = None,   # task -> fingerprint of its sources when this run first looked;
                                                      # give every group of a run the same dict
    ):
        self.task = task
        self.sources_seen = sources_seen if sources_seen is not None else {}
        self.group_size = group_size
        self.model_name = model_name
        self.host = host
        self.destination = destination
        self.airbyte = airbyte
        self.ground_truth_dir = Path(ground_truth_dir)
        self.renderer_name = renderer_name
        self.max_turns = max_turns
        self.command_timeout = command_timeout
        self.max_trajectory_tokens = max_trajectory_tokens
        self.max_generation_tokens = max_generation_tokens
        self.parse_error_policy = parse_error_policy
        self.rollout_time_limit = rollout_time_limit
        self.host_scripts = host_scripts
        self.records_dir = Path(records_dir) if records_dir else None
        self.restricted_network = restricted_network
        # Every rollout this builder ever started. The cookbook calls make_envs
        # again when it retries a failed rollout, so this list only grows, and
        # cleanup goes through all of it.
        self.rollouts: list[Rollout] = []
        self.grades: dict[str, Grade] = {}
        self.not_graded: dict[str, str] = {}    # rollouts dropped from their group, and why
        self.time_limits: dict[str, TimeLimit] = {}
        self.extra_metrics: dict[str, dict[str, float]] = {}    # per rollout: numbers logged next to the grade
        # Every warehouse password handed to a rollout, so that callers can blank
        # them out of transcripts. The logins themselves are dropped in cleanup.
        self.secrets: list[str] = []
        self.cleanup_seconds = 0.0          # time spent removing this builder's rollouts, all together

    # ---- setting up -------------------------------------------------------

    async def make_envs(self) -> Sequence[Env]:
        tokenizer = tokenizer_utils.get_tokenizer(self.model_name)
        renderer_name = self.renderer_name or model_info.get_recommended_renderer_name(self.model_name)
        renderer = get_renderer(renderer_name, tokenizer)

        # What every login can do on the warehouse a rollout's can do too. Nothing is made while that is too much.
        await asyncio.to_thread(refuse_excess_rights, self.destination)

        # Rollouts of a task read the same source databases, in this group and in later ones.
        # If an earlier rollout changed a source, nothing started now could load the right data.
        # Looked at once for the whole group, before anything is created.
        watch = Stopwatch()
        sources_now = await self._source_fingerprint()
        if sources_now != self.sources_seen.setdefault(self.task, sources_now):
            raise SourcesChanged(f"a source of {self.task} is not what it was when this run started; "
                                 f"reload it (scripts/vm/start_sources.sh {self.task}) and start again")
        watch.lap("setup_fingerprint_seconds")

        # The group's rollouts are started side by side: each has a database, a workspace, a
        # folder and a container of its own, so the starts share nothing. Every start is left
        # to finish or fail before a failure is passed on, because the caller then cleans up,
        # and that must not happen while another start is still creating things.
        starting = asyncio.ensure_future(asyncio.gather(
            *(self._start_rollout(sources_now) for _ in range(self.group_size)), return_exceptions=True))
        try:
            started = await asyncio.shield(starting)
        except asyncio.CancelledError:
            # The run is being stopped (a time limit, Ctrl-C) in the middle of setting up. A start
            # that is abandoned half way has made things that are not on record yet: a database
            # is created in a thread that cannot be stopped, a container by a script on the VM.
            # So the starts are left to finish first; cleanup then knows about everything.
            await starting
            raise
        failures = [outcome for outcome in started if isinstance(outcome, BaseException)]
        if failures:
            raise failures[0]

        envs = []
        for rollout in started:
            rollout.seconds.update(watch.seconds)
            time_limit = self.time_limits[rollout.rollout_id] = TimeLimit(self.rollout_time_limit)
            bash_tool = BashTool(rollout.sandbox, self.command_timeout, time_limit)
            reward_function = self._reward_function(rollout)
            cookbook_env = build_agent_tool_env(
                renderer=renderer,
                tools=[bash_tool.bash],
                initial_messages=self._initial_messages(rollout, renderer, bash_tool),
                reward_fn=reward_function,
                max_turns=self.max_turns,
                max_trajectory_tokens=self.max_trajectory_tokens,
                max_generation_tokens=self.max_generation_tokens,
                # The cookbook's own rewards for a malformed or over-long reply (-0.1 by default).
                # No such reward is given here: a rollout that ends that way is graded on its
                # warehouse (GradedHoweverItEnds), and a reply that fails without ending the
                # rollout earns nothing either way.
                failed_parse_reward=0.0,
                context_overflow_reward=0.0,
                # A model may put several commands in one reply. They share one
                # shell and one set of files, so they run one after another in
                # the order given, not side by side (the cookbook's default).
                rollout_config=RolloutConfig(parse_errors=self.parse_error_policy, tool_execution="sequential"),
            )
            envs.append(GradedHoweverItEnds(
                cookbook_env, grade_now=lambda reward_function=reward_function: reward_function([]),
                already_graded=lambda rollout=rollout: rollout.grading_begun, time_limit=time_limit))
        return envs

    async def _start_rollout(self, sources_at_start: str) -> Rollout:
        unique = uuid.uuid4().hex[:8]
        rollout = Rollout(rollout_id=f"{self.task}-{unique}", database=f"ELT_ROLLOUT_{unique}".upper(),
                          sources_at_start=sources_at_start)
        self.rollouts.append(rollout)       # recorded first, so cleanup knows about it whatever happens next
        watch = Stopwatch()
        rollout.space_requested = True
        rollout.login = await asyncio.to_thread(self.destination.create_rollout_space, rollout.database, self.task)
        self.secrets.append(rollout.login.password)
        watch.lap("setup_warehouse_seconds")
        rollout.airbyte_workspace = await self.airbyte.create_workspace(rollout.rollout_id)
        task_config = official.task_config(self.task, self.destination.name)
        airbyte_values = {"workspace_id": rollout.airbyte_workspace}
        if "custom_api" in task_config:     # tables behind the benchmark's REST API need its connector
            rollout.api_connector = await self.airbyte.publish_api_connector(
                rollout.airbyte_workspace, self.destination.name)
            airbyte_values["custom_api_definition_id"] = rollout.api_connector
        watch.lap("setup_airbyte_seconds")

        # The script copies the task's files into a fresh folder, writes this
        # rollout's values into its config.yaml (the warehouse says which: its
        # database and login; plus the rollout's Airbyte workspace), and starts
        # the container with only that folder mounted. The values go over
        # standard input: command-line arguments show up in process lists.
        # `allowed_sources` is for the rollout's Airbyte gateway: the only
        # sources it will let the rollout have are the ones the task declares.
        request = {
            "destination": self.destination.name,
            "config": {**self.destination.agent_config(rollout.database, self.task, rollout.login),
                       "Airbyte": {"config": airbyte_values}},
            "allowed_sources": allowed_sources(declared_sources(task_config, rollout.api_connector)),
        }
        started = await self.host.run(
            ["bash", f"{self.host_scripts}/start_agent_container.sh", rollout.rollout_id, self.task],
            stdin=json.dumps(request).encode(), timeout=300)
        if started.exit_code != 0:
            raise RuntimeError(f"could not start the container for {rollout.rollout_id}: {started.stderr[-500:]}")
        rollout.sandbox = DockerSandbox(self.host, container=f"agent-{rollout.rollout_id}", workdir=WORKDIR)
        watch.lap("setup_container_seconds")
        rollout.seconds.update(watch.seconds)
        return rollout

    def _initial_messages(self, rollout: Rollout, renderer, bash_tool: BashTool) -> list[Message]:
        """The benchmark's own system prompt and task instruction, plus a
        description of the one tool a rollout has here."""
        system_prompt = (
            official.system_prompt_intro(self.destination.name, container=rollout.sandbox.container,
                                         image=AGENT_IMAGE, network=SOURCE_NETWORK, workdir=WORKDIR)
            + "\n\n" + TOOL_PARAGRAPH.format(workdir=WORKDIR, command_timeout=self.command_timeout))
        if self.restricted_network:
            # The benchmark's own words on what cannot be reached and what is installed instead.
            system_prompt += "\n\n" + official.network_instruction()
        prefix = renderer.create_conversation_prefix_with_tools(
            tools=[bash_tool.bash.to_spec()], system_prompt=system_prompt)
        return prefix + [{"role": "user", "content": official.task_instruction(self.task, self.destination.name)}]

    # ---- the reward -------------------------------------------------------

    def _reward_function(self, rollout: Rollout):
        """The function the cookbook's loop calls once, when the rollout ends."""

        async def reward(history: list[Message]) -> tuple[float, dict[str, float]]:
            rollout.grading_begun = True
            try:
                result = await self.collect_and_grade(rollout)
                if result.reward is None:
                    raise GradingFailed("; ".join(result.could_not_grade))
            except Exception as error:
                self.not_graded[rollout.rollout_id] = f"{type(error).__name__}: {error}"
                raise
            return result.reward, {**result.metrics(), **self.extra_metrics.get(rollout.rollout_id, {})}

        return reward

    async def collect_and_grade(self, rollout: Rollout) -> Grade:
        """Collect what the rollout left behind and score it. Changes nothing in the warehouse or Airbyte."""
        # Nothing the rollout left running may go on working while its result is read. If the container
        # is already gone there is nothing to hold still; if the VM cannot be reached, the next line says so.
        await self.host.run(["docker", "pause", f"agent-{rollout.rollout_id}"], timeout=60)
        # If a source changed while this rollout ran (its own doing or a sibling's),
        # its content check would be against the wrong data.
        watch = Stopwatch()
        if await self._source_fingerprint() != rollout.sources_at_start:
            raise GradingFailed(f"a source of {self.task} changed while {rollout.rollout_id} was running; "
                                "reload it (scripts/vm/start_sources.sh) before the next group")

        watch.lap("grading_fingerprint_seconds")
        tables = await asyncio.to_thread(self.destination.check_source_tables, rollout.database, self.task, rollout.login)
        watch.lap("grading_tables_seconds")

        evidence = await self.airbyte.evidence(rollout.airbyte_workspace)
        declared = declared_sources(official.task_config(self.task, self.destination.name), rollout.api_connector)
        syncs = syncs_from_evidence(
            evidence, lambda settings: self.destination.wrote_into(settings, rollout.database), declared)
        watch.lap("grading_airbyte_seconds")

        async def read(name: str, gold) -> DataModel:
            candidate = unreadable = problem = None
            try:
                candidate = await asyncio.to_thread(self.destination.fetch_data_model, rollout.database, self.task, name,
                                                    most_rows(len(gold)))
            except CandidateProblem as error:       # the rollout's table is at fault: a wrong model
                problem = str(error)
            except Exception as error:              # anything else: the grading is at fault
                unreadable = f"{type(error).__name__}: {error}"
            return DataModel(name, tuple(official.sort_keys(self.task, name)), gold, candidate, unreadable, problem)

        # Read side by side, so that several slow tables take no longer than one.
        models = await asyncio.gather(*(read(name, gold) for name, gold in
                                        official.ground_truth_models(self.ground_truth_dir / self.task).items()))
        if not models:
            raise GradingFailed(f"no ground truth for {self.task} under {self.ground_truth_dir}")
        watch.lap("grading_models_seconds")

        result = grade(tables, models, syncs)
        self.grades[rollout.rollout_id] = result
        durations = sync_seconds(evidence)
        self.extra_metrics[rollout.rollout_id] = {
            "airbyte_syncs": float(len(durations)),
            "airbyte_sync_seconds_max": max(durations, default=0.0),
            # Sync jobs that failed. Why each failed is in the saved evidence (`failures` of each attempt).
            "airbyte_syncs_failed": float(sum(job.get("jobType") == "sync" and job.get("status") == "failed"
                                              for job in evidence.get("jobs", []))),
            # How often the gateway refused to keep a source the task does not declare. Logged, not rewarded.
            "airbyte_sources_refused": float(await self._refused(rollout, "source not declared")),
            # ... and to let Airbyte write to anything but the task's warehouse.
            "airbyte_destinations_refused": float(await self._refused(rollout, "destination not declared")),
            # Where the environment's own time went for this rollout: setting it up, and this grading.
            **rollout.seconds, **watch.seconds,
        }
        if self.records_dir:
            folder = self.records_dir / rollout.rollout_id
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "grade.txt").write_text(result.report() + "\n")
            (folder / "metrics.json").write_text(json.dumps(
                {**result.metrics(), **self.extra_metrics[rollout.rollout_id]}, indent=2) + "\n")
            (folder / "airbyte_evidence.json").write_text(json.dumps(without_secrets(evidence), indent=2) + "\n")
            await self._save_network_record(rollout)
        return result

    async def _source_fingerprint(self) -> str:
        """A fingerprint of the task's source data as it is right now (scripts/vm/source_fingerprint.py).
        The script compares it with what was loaded, for everything the rollouts share, and says so
        with exit code 3 if anything was changed, added or removed since."""
        result = await self.host.run(
            ["elt-venv/bin/python", f"{self.host_scripts}/source_fingerprint.py", self.task],
            timeout=600)        # about 3 s for most tasks; the two largest have some 100 million rows and need minutes
        if result.exit_code == 3:
            raise SourcesChanged(f"{self.task}: {result.stderr.strip()[-400:]}")
        if result.exit_code != 0:
            raise GradingFailed(f"could not fingerprint the sources of {self.task}: {result.stderr.strip()[-200:]}")
        return result.stdout.strip()

    async def _refused(self, rollout: Rollout, reason: str) -> int:
        """How many times the rollout's Airbyte gateway refused something for `reason` (scripts/vm/airbyte_gateway.py).
        The guard writes its record every few seconds, so a refusal in the last moments can be missing."""
        if not self.restricted_network:
            return 0
        record = await self.host.run(["cat", f"rollouts/{rollout.rollout_id}/guard/airbyte_requests.json"], timeout=60)
        with contextlib.suppress(ValueError, AttributeError):
            return sum(event.get("reason") == reason for event in json.loads(record.stdout)["requests"])
        return 0

    async def _save_network_record(self, rollout: Rollout) -> None:
        """Keep the guard's records for this rollout: what the container was
        allowed to reach and every connection it tried, and every request it
        made to Airbyte through its gateway, allowed or refused."""
        if not self.records_dir or not self.restricted_network:
            return
        for name in ("network_policy.json", "airbyte_requests.json"):
            record = await self.host.run(["cat", f"rollouts/{rollout.rollout_id}/guard/{name}"], timeout=60)
            if record.exit_code == 0 and record.stdout.strip():
                folder = self.records_dir / rollout.rollout_id
                folder.mkdir(parents=True, exist_ok=True)
                (folder / name).write_text(record.stdout)

    def describe_endings(self) -> list[str]:
        """For the person who runs this: the rollouts the time limit ended, and those that were not graded
        and why. The second kind should be rare and never the rollout's own doing, so a rise is worth a look."""
        return ([f"{rollout_id}: ended by its time limit and graded on what it left"
                 for rollout_id, limit in self.time_limits.items()
                 if limit.ended_the_rollout and rollout_id not in self.not_graded]
                + [f"{rollout_id}: NOT GRADED, left out of its group: {' '.join(why.split())[:300]}"
                   for rollout_id, why in self.not_graded.items()])

    # ---- cleaning up ------------------------------------------------------

    async def cleanup(self) -> None:
        """Remove everything every rollout of this builder owns.

        Called by the cookbook after the group finishes, fails or is
        cancelled. It does not depend on grading having happened, and it never
        raises: each step is tried on its own and a failure is only logged.
        """
        started = time.monotonic()
        # Rollouts are removed side by side, as they were started; one rollout's steps stay in order.
        for rollout in self.rollouts:
            if rollout.rollout_id not in self.grades:
                self.not_graded.setdefault(rollout.rollout_id, "it was stopped before it could be graded")
        await asyncio.gather(*(self._remove(rollout) for rollout in self.rollouts))
        if self.rollouts:
            self.cleanup_seconds += time.monotonic() - started
        self.rollouts.clear()

    async def _remove(self, rollout: Rollout) -> None:
        """Remove what one rollout owns. Never raises."""
        await self._try(f"keep the network record of {rollout.rollout_id}", self._save_network_record(rollout))
        await self._try(f"remove container and files of {rollout.rollout_id}", self._remove_on_host(rollout))
        if rollout.airbyte_workspace:
            await self._try(f"remove Airbyte workspace of {rollout.rollout_id}",
                            self.airbyte.delete_workspace(rollout.airbyte_workspace))
        if rollout.space_requested:         # also when creating it failed part way: dropping what is not there is harmless
            await self._try(f"drop database and login of {rollout.rollout_id}",
                            asyncio.to_thread(self.destination.drop_rollout_space, rollout.database))

    async def _remove_on_host(self, rollout: Rollout) -> None:
        removed = await self.host.run(["bash", f"{self.host_scripts}/remove_rollout.sh", rollout.rollout_id], timeout=120)
        if removed.exit_code != 0:
            raise RuntimeError(removed.stderr.strip()[-300:])

    @staticmethod
    async def _try(what: str, step) -> None:
        try:
            await step
        except Exception as error:
            logger.warning("cleanup: could not %s: %s", what, error)

    def rollout_strategy(self) -> RolloutStrategy:
        """A rollout whose grading could not be done is dropped, and the group still
        trains if at least two rollouts were graded. Nothing is retried: the cookbook
        retries by asking for a whole new group, which here would start a database, an
        Airbyte workspace and a container for every member just to use one.

        A rollout that reaches its time limit is not dropped but graded (GradedHoweverItEnds).
        The cookbook's timeout, which drops, is set far behind that and ends only what hangs."""
        timeout = None if self.rollout_time_limit is None else self.rollout_time_limit + GRADING_ALLOWANCE
        return MinViableGroup(min_successful=min(2, self.group_size), max_retries=0, per_rollout_timeout=timeout)

    def logging_tags(self) -> list[str]:
        return ["elt_bench", self.task]
