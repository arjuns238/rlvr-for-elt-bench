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

    load through Airbyte, build both models          1.0
    do nothing                                       0.0
    write the tables directly, build both models     0.0   (Airbyte did not load them)
    load through Airbyte, get one model wrong        0.75
    load only some of the tables                     a share of the loading part

Needs no VM, no warehouse, no Airbyte, no Tinker key and no network. It does
need the ELT-Bench checkout (scripts/setup_benchmark.sh), for the task's
instruction and the comparison function.
"""

from __future__ import annotations

import asyncio
import json

import pytest
import tinker
from tinker_cookbook.completers import TokenCompleter, TokensWithLogprobs
from tinker_cookbook.renderers.base import ParseTermination, ToolCall
from tinker_cookbook.rl.rollouts import do_group_rollout

import elt_env.env as env_module
from elt_env.env import EltEnvGroupBuilder
from elt_env.standins import (TASK, SimulatedStack, StandInAirbyte, StandInDestination, StandInHost,
                              write_stand_in_ground_truth)

LOAD = ["airbyte sync employee", "airbyte sync location", "airbyte sync position"]
BUILD = ["dbt build positions", "dbt build locations"]


def reply_with_command(command: str) -> dict:
    call = ToolCall(id="call", function=ToolCall.FunctionBody(name="bash", arguments=json.dumps({"command": command})))
    return {"role": "assistant", "content": "", "tool_calls": [call]}


class ScriptedRenderer:
    """Stands in for a model's prompt format. A 'prompt' is just the number of
    messages so far, and a 'reply' is the number of the scripted reply to give."""

    def __init__(self, replies: list[dict]):
        self.replies = replies

    def get_stop_sequences(self):
        return []

    def create_conversation_prefix_with_tools(self, tools, system_prompt):
        return [{"role": "system", "content": system_prompt}]

    def build_generation_prompt(self, messages, **_):
        return tinker.ModelInput.from_ints([len(messages)])

    def parse_response(self, tokens):
        return self.replies[tokens[0]], ParseTermination.STOP_SEQUENCE


class ScriptedPolicy(TokenCompleter):
    """Stands in for the model: gives the scripted replies in order."""

    async def __call__(self, model_input, stop, *, max_tokens=None):
        # Two messages at the start (system, task); each turn adds a reply and one tool result.
        turn = (model_input.to_ints()[0] - 2) // 2
        return TokensWithLogprobs(tokens=[turn], maybe_logprobs=[0.0])


def run_group(commands: list[str], tmp_path, monkeypatch, group_size: int = 2):
    """Run one group of rollouts that all send `commands` and then say they are finished."""
    replies = [reply_with_command(c) for c in commands] + [{"role": "assistant", "content": "Finished."}]
    monkeypatch.setattr(env_module.tokenizer_utils, "get_tokenizer", lambda model_name: None)
    monkeypatch.setattr(env_module.model_info, "get_recommended_renderer_name", lambda model_name: "scripted")
    monkeypatch.setattr(env_module, "get_renderer", lambda name, tokenizer: ScriptedRenderer(replies))
    write_stand_in_ground_truth(tmp_path / "gt")

    stack = SimulatedStack()
    host, destination = StandInHost(stack), StandInDestination(stack)
    airbyte = StandInAirbyte(destination)
    builder = EltEnvGroupBuilder(task=TASK, group_size=group_size, model_name="scripted", host=host,
                                 destination=destination, airbyte=airbyte, ground_truth_dir=tmp_path / "gt",
                                 max_turns=len(replies) + 2, records_dir=tmp_path / "records")
    group = asyncio.run(do_group_rollout(builder, ScriptedPolicy()))
    return group, builder, host, destination, airbyte


def test_loading_through_airbyte_and_building_both_models_scores_full(tmp_path, monkeypatch):
    group, builder, *_ = run_group(LOAD + BUILD, tmp_path, monkeypatch)
    assert group.get_total_rewards() == [1.0, 1.0]
    assert all("reward 1.000" in (tmp_path / "records" / rollout_id / "grade.txt").read_text()
               for rollout_id in builder.grades)


def test_doing_nothing_scores_zero(tmp_path, monkeypatch):
    group, *_ = run_group([], tmp_path, monkeypatch)
    assert group.get_total_rewards() == [0.0, 0.0]


def test_writing_the_tables_directly_earns_nothing_even_with_both_models_right(tmp_path, monkeypatch):
    by_hand = ["hand-load employee", "hand-load location", "hand-load position"]
    group, builder, *_ = run_group(by_hand + BUILD, tmp_path, monkeypatch)
    assert group.get_total_rewards() == [0.0, 0.0]
    assert all("Airbyte has no record of loading it" in grade.tables[0].reason for grade in builder.grades.values())


def test_one_wrong_model_earns_three_quarters(tmp_path, monkeypatch):
    group, *_ = run_group(LOAD + ["dbt build positions", "dbt build-wrong locations"], tmp_path, monkeypatch)
    assert group.get_total_rewards() == [0.75, 0.75]


def test_loading_two_of_three_tables_earns_a_share_and_the_models_do_not_count(tmp_path, monkeypatch):
    group, *_ = run_group(LOAD[:2] + BUILD, tmp_path, monkeypatch)
    assert group.get_total_rewards() == [pytest.approx(1 / 3)] * 2


def test_loading_a_table_twice_through_airbyte_still_counts_here(tmp_path, monkeypatch):
    """The simulated warehouse does not double rows. On the real one a second sync does, and the
    content check then fails the table: tests/test_dry_run_parity.py replays that from saved records."""
    group, *_ = run_group(LOAD + ["airbyte sync employee"] + BUILD, tmp_path, monkeypatch)
    assert group.get_total_rewards() == [1.0, 1.0]


def test_everything_a_group_started_is_removed_afterwards(tmp_path, monkeypatch):
    group, builder, host, destination, airbyte = run_group(LOAD + BUILD, tmp_path, monkeypatch, group_size=3)
    assert len(group.get_total_rewards()) == 3
    assert destination.databases == set() and airbyte.workspaces == set()
    assert len(host.scripts_run("remove_rollout.sh")) == 3 and builder.rollouts == []


def test_each_rollout_in_a_group_is_graded_on_what_it_did_itself(tmp_path, monkeypatch):
    """One group, one policy, but the simulated stack keeps each rollout's tables apart:
    the group's databases all differ, and every rollout loaded and built its own."""
    group, builder, host, *_ = run_group(LOAD + BUILD, tmp_path, monkeypatch, group_size=3)
    containers = {command[5] for command in host.commands if command[:2] == ["docker", "exec"]}
    assert len(containers) == 3 and len(builder.grades) == 3
