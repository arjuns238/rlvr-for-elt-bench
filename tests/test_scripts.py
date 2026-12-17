"""The scripts' own logic that is worth money or a conclusion when wrong: how a training run is cut
short and what is left behind when it is, how a measurement is summarised, and how a run's time is
split up. The scripts' functions are imported directly; nothing here calls Tinker."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

import evaluate
import time_breakdown
import train

FINISHED = {"role": "assistant", "content": "Finished."}


# ---------------------------------------------------------------------------
# Cutting a training run short (scripts/train.py)
# ---------------------------------------------------------------------------

def finished_group(*rewards):
    """What the stop rule looks at in a group that has been graded and cleaned up."""

    async def cleanup():
        pass

    return SimpleNamespace(grades={f"rollout-{i}": SimpleNamespace(reward=r) for i, r in enumerate(rewards)},
                           rollouts=[], cleanup=cleanup)


def test_a_run_that_ends_by_itself_is_reported_as_finished():
    async def training():
        return None

    assert asyncio.run(train.run_with_limits(training(), [], time_limit=5)) == "finished"


def test_a_run_past_its_time_limit_is_stopped():
    assert asyncio.run(train.run_with_limits(asyncio.sleep(600), [], time_limit=0.05)) == "stopped by the 0.05 s time limit"


def test_an_error_in_the_loop_is_reported_not_raised():
    async def training():
        raise ValueError("no such model")

    assert asyncio.run(train.run_with_limits(training(), [], time_limit=5)) == "stopped by an error: ValueError: no such model"


def test_groups_with_different_rewards_do_not_stop_the_run():
    groups = []

    async def training():
        for rewards in [(1.0, 1.0), (1.0, 0.5), (1.0, 1.0), (0.0, 0.0)]:     # never three equal groups in a row
            groups.append(finished_group(*rewards))
            await asyncio.sleep(0.03)

    outcome = asyncio.run(train.run_with_limits(training(), groups, time_limit=60, stop_after_equal_groups=3, check_every=0.01))
    assert outcome == "finished" and len(groups) == 4


def test_equal_groups_in_a_row_stop_the_run():
    groups = []

    async def training():
        while True:                             # would go on for ever: only the stop rule ends it
            groups.append(finished_group(1.0, 1.0, 1.0, 1.0))
            await asyncio.sleep(0.01)

    outcome = asyncio.run(train.run_with_limits(training(), groups, time_limit=60, stop_after_equal_groups=3, check_every=0.01))
    assert outcome.startswith("stopped: the last 3 groups each had all rewards equal") and len(groups) >= 3


@pytest.mark.parametrize("rewards, equal", [((1.0, 1.0), True), ((0.5, 0.5, None), True), ((1.0, 0.5), False),
                                            ((None, None), False), ((1.0, None, None), False), ((), False)])
def test_a_group_that_could_not_be_graded_is_not_a_group_with_equal_rewards(rewards, equal):
    assert train.all_equal(finished_group(*rewards)) is equal


def test_a_run_stopped_in_the_middle_of_a_group_leaves_nothing_behind(stand_ins):
    """The stop rule fires while the next group's rollouts are already running: their databases,
    Airbyte workspaces and containers exist at that moment and must be removed."""
    groups = []

    async def training():
        for _ in range(3):                      # three groups in which every rollout scores the same
            group = stand_ins.make_group()
            groups.append(group)
            for env in await group.make_envs():
                assert (await env.message_env.step(FINISHED)).reward == 1.0
            await group.cleanup()
        group = stand_ins.make_group()          # the fourth is still running when the run is stopped
        groups.append(group)
        await group.make_envs()
        await asyncio.sleep(60)

    outcome = asyncio.run(train.run_with_limits(training(), groups, time_limit=120, stop_after_equal_groups=3, check_every=0.01))
    assert outcome.startswith("stopped: the last 3 groups")
    assert len(groups) == 4 and all(group.rollouts == [] for group in groups)
    assert stand_ins.destination.databases == set() and stand_ins.airbyte.workspaces == set()
    started = len(stand_ins.host.scripts_run("start_agent_container.sh"))
    assert started >= 6 and len(stand_ins.host.scripts_run("remove_rollout.sh")) == started


def test_a_run_stopped_by_its_time_limit_leaves_nothing_behind(stand_ins):
    groups = []

    async def training():
        groups.append(stand_ins.make_group(group_size=3))
        await groups[-1].make_envs()
        await asyncio.sleep(600)

    assert asyncio.run(train.run_with_limits(training(), groups, time_limit=0.2)).startswith("stopped by the")
    assert stand_ins.destination.databases == set() and stand_ins.airbyte.workspaces == set()


def test_passwords_are_blanked_in_every_saved_file(tmp_path):
    (tmp_path / "deep").mkdir()
    (tmp_path / "deep" / "transcript.txt").write_text("password: hunter2-long-secret\nother line\n")
    (tmp_path / "metrics.json").write_text('{"reward": 1.0}')
    (tmp_path / "weights.bin").write_bytes(b"\xff\xfe\x00binary")
    assert train.blank_secrets_in(tmp_path, ["hunter2-long-secret", "", "abc"]) == 1       # short strings are not treated as secrets
    assert (tmp_path / "deep" / "transcript.txt").read_text() == "password: <secret>\nother line\n"
    assert (tmp_path / "metrics.json").read_text() == '{"reward": 1.0}'


# ---------------------------------------------------------------------------
# Summarising a measurement (scripts/evaluate.py)
# ---------------------------------------------------------------------------

def graded(reward, tables_loaded, columns_matched, turns):
    return {"reward": reward, "tables_total": 3.0, "tables_loaded": tables_loaded, "columns_total": 16.0,
            "columns_matched": columns_matched, "turns": turns}


def test_a_tasks_rollouts_are_summarised_over_the_graded_ones():
    summary = evaluate.summarise([graded(1.0, 3.0, 16.0, 20), graded(0.75, 3.0, 12.0, 30), graded(0.0, 0.0, 0.0, 50)])
    assert summary["rollouts_graded"] == 3 and summary["rewards"] == [1.0, 0.75, 0.0]
    assert summary["mean_reward"] == pytest.approx(0.5833, abs=1e-4) and summary["rewards_differ"] is True
    assert summary["tables_loaded_share"] == pytest.approx(6 / 9)
    assert summary["columns_matched_share"] == pytest.approx(28 / 48)
    assert summary["mean_turns"] == pytest.approx(100 / 3)


def test_equal_rewards_are_flagged_as_giving_no_signal():
    assert evaluate.summarise([graded(1.0, 3.0, 16.0, 20)] * 4)["rewards_differ"] is False


def test_a_task_with_no_graded_rollout_has_no_mean():
    summary = evaluate.summarise([])
    assert summary["rollouts_graded"] == 0 and summary["mean_reward"] is None and summary["rewards_differ"] is False


# ---------------------------------------------------------------------------
# Where a run's time went (scripts/time_breakdown.py)
# ---------------------------------------------------------------------------

def span(name, start, end):
    return {"name": name, "duration": end - start, "wall_start": start, "wall_end": end}


def test_each_rollouts_replies_and_commands_are_put_back_in_order():
    # Two rollouts whose turns interleave: A replies 10-14 and runs a command 14-20; B replies 10-12, runs 12-13, ...
    spans = [span("policy_sample", 10.0, 14.0), span("env_step", 14.0, 20.0), span("policy_sample", 20.0, 21.0),
             span("env_step", 21.0, 22.0),
             span("policy_sample", 10.1, 12.0), span("env_step", 12.0, 13.0), span("policy_sample", 13.0, 15.0),
             span("env_step", 15.0, 115.0), span("policy_sample", 115.0, 116.0), span("env_step", 116.0, 117.0)]
    chains = sorted(time_breakdown.chains_of(spans), key=len)
    assert [len(chain) for chain in chains] == [2, 3]
    assert [round(command["duration"]) for _, command in chains[1]] == [1, 100, 1]
    assert sum(reply["duration"] for reply, _ in chains[0]) == pytest.approx(5.0)


@pytest.mark.parametrize("command, kind", [
    ("python3 /workspace/check_job_status.py --server 172.19.0.1:1 --username rollout", "waiting for syncs"),
    ("sleep 120; curl -s http://airbyte/api/public/v1/jobs", "waiting for syncs"),
    ("cd /workspace/elt && terraform apply -auto-approve", "terraform"),
    ("cd /workspace/elt/dbt && dbt run", "dbt"),
    ("python -c 'import snowflake.connector'", "warehouse queries"),
    ("cat /workspace/config.yaml", time_breakdown.OTHER),
])
def test_a_command_is_sorted_into_a_kind_by_its_text(command, kind):
    assert time_breakdown.kind_of(command) == kind


def test_the_breakdown_reads_a_runs_records(tmp_path, capsys, monkeypatch):
    spans = [span("policy_sample", 30.0, 34.0), span("env_step", 34.0, 94.0), span("policy_sample", 94.0, 95.0),
             span("env_step", 95.0, 105.0), span("do_group_rollout_and_filter_constant_reward", 0.0, 120.0),
             span("do_train_step_and_get_sampling_client", 120.0, 137.0)]
    (tmp_path / "timing_spans.jsonl").write_text(json.dumps({"step": 0, "spans": spans}) + "\n")
    (tmp_path / "iteration_000000").mkdir()
    turns = [{"logs": {"tool_call_0": 'bash({"command": "terraform apply"})'}},
             {"logs": {"tool_call_0": 'bash({"command": "python3 check_job_status.py"})'}}]
    (tmp_path / "iteration_000000" / "train_rollout_summaries.jsonl").write_text(
        json.dumps({"steps": turns, "total_reward": 1.0}) + "\n")
    monkeypatch.setattr("sys.argv", ["time_breakdown.py", str(tmp_path)])
    time_breakdown.main()
    printed = capsys.readouterr().out
    assert "setting up 30 s, slowest rollout done at 105 s, cleaning up 15 s, optimizer step 17 s" in printed
    assert "2 turns, reward 1.0" in printed and "model's replies 5; terraform 60; waiting for syncs 10" in printed


# ---------------------------------------------------------------------------
# The page for reading a run's rollouts (scripts/rollouts_page.py)
# ---------------------------------------------------------------------------

def a_saved_run(folder, password="p4ssW0rdGenerated99", account="myorg-acct42"):
    """A run folder with one rollout of two turns, as the training loop and the environment save them.
    The password shows up the ways a rollout really writes it: in its config, on a curl line, as a flag."""
    config = f"Airbyte:\n  config:\n    password: {password}\nsnowflake:\n  config:\n    account: {account}\n    database: ELT_ROLLOUT_AB12CD34\n"
    steps = [
        {"ac_len": 40, "logs": {"assistant_content": "I'll look around.",
                                "tool_call_0": 'bash({"command": "cat /workspace/config.yaml"})',
                                "tool_result_0": json.dumps({"exit_code": 0, "stdout": config, "stderr": ""})}},
        {"ac_len": 90, "logs": {"tool_call_0": 'bash(' + json.dumps({"command": f"curl -s -u rollout:{password} http://x/api/public/v1/jobs"}) + ')',
                                "tool_result_0": json.dumps({"exit_code": 7, "stdout": "", "stderr": f"host {account}.snowflakecomputing.com"}),
                                "tool_call_1": 'bash(' + json.dumps({"command": f"snowsql --password {password} -q 'select 1'"}) + ')',
                                "tool_result_1": json.dumps({"exit_code": 0, "stdout": "x" * 20000, "stderr": ""})}},
    ]
    (folder / "iteration_000000").mkdir(parents=True)
    (folder / "iteration_000000" / "train_rollout_summaries.jsonl").write_text(json.dumps(
        {"iteration": 0, "group_idx": 0, "traj_idx": 0, "tags": ["elt_bench", "human_resources"], "total_reward": 0.5, "steps": steps}) + "\n")
    rollout = folder / "rollouts" / "human_resources-ab12cd34"
    rollout.mkdir(parents=True)
    (rollout / "grade.txt").write_text("reward 0.500\n  model m right no  wrong values in A\n")
    (rollout / "metrics.json").write_text(json.dumps({"models_right": 0, "models_total": 1, "tables_loaded": 2, "tables_total": 2}))
    return password, account


def test_the_rollouts_page_shows_each_turn_and_its_grade(tmp_path):
    import rollouts_page
    a_saved_run(tmp_path)
    (rollout,) = rollouts_page.read_run(tmp_path)["rollouts"]
    assert rollout["id"] == "ab12cd34" and rollout["reward"] == 0.5 and "wrong values in A" in rollout["grade"]
    assert rollout["models"] == [0, 1] and rollout["tokens"] == 130
    looked, queried = rollout["turns"]
    assert looked["says"] == "I'll look around." and looked["kind"] == "looks around" and not looked["failed"]
    assert queried["kind"] == "airbyte" and queried["failed"] and [run["exit"] for run in queried["runs"]] == [7, 0]
    long_output = queried["runs"][1]
    assert len(long_output["out"]) < 9000 and long_output["cut"] == 20000 - rollouts_page.MAX_OUTPUT_CHARS and long_output["size"] == 20000


def test_the_rollouts_page_masks_secrets_wherever_they_appear(tmp_path, monkeypatch):
    import rollouts_page
    password, account = a_saved_run(tmp_path)
    monkeypatch.setattr("sys.argv", ["rollouts_page.py", str(tmp_path)])
    rollouts_page.main()
    page = (tmp_path / "rollouts.html").read_text()
    assert password not in page and account not in page
    assert "rollout:<masked>" in page and "--password <masked>" in page and "<account>.snowflakecomputing.com" not in page
    assert "ELT_ROLLOUT_AB12CD34" in page and "I'll look around." in page       # the rest is still there


# ---------------------------------------------------------------------------
# Which loss a training run uses (scripts/train.py)
# ---------------------------------------------------------------------------

def run_train(*arguments):
    import subprocess
    import sys
    from pathlib import Path
    script = Path(__file__).resolve().parents[1] / "scripts" / "train.py"
    return subprocess.run([sys.executable, str(script), *arguments], capture_output=True, text=True, timeout=120)


def test_the_default_loss_is_the_clipped_one_every_real_run_used():
    """The README's training command names no loss, so the default has to be the one the recorded runs used."""
    from pathlib import Path
    assert train.DEFAULT_LOSS == "ppo" and set(train.LOSSES) == {"ppo", "importance_sampling"}
    source = Path(train.__file__).read_text()
    assert 'add_argument("--loss-fn", default=DEFAULT_LOSS, choices=tuple(LOSSES)' in source
    readme = (Path(train.__file__).resolve().parents[1] / "README.md").read_text()
    commands = [line for line in readme.splitlines() if "scripts/train.py" in line and line.startswith("uv run")]
    assert commands and all("--loss-fn" not in line for line in commands)


def test_the_help_says_what_each_loss_is_and_that_the_names_are_tinkers():
    said = " ".join(run_train("--help").stdout.split()).replace("- ", "-")      # argparse breaks lines at hyphens
    assert "by Tinker's name for it" in said and "ppo = the policy-gradient loss with the probability ratio clipped" in said
    assert "the objective GRPO uses" in said and "importance_sampling = the same loss without the clip" in said
    assert "Default: ppo" in said


@pytest.mark.parametrize("name", ["grpo", "PPO", "cross_entropy"])
def test_a_loss_that_has_not_been_run_here_is_refused_before_anything_starts(name):
    done = run_train("--stand-ins", "--loss-fn", name)
    assert done.returncode == 2 and "invalid choice" in done.stderr
