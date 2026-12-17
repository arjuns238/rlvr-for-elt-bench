"""Measure a model on ELT-Bench tasks without training it.

Runs rollouts of each task from the base model, or from weights a training run
saved (--checkpoint), through the same environment and the same cookbook
rollout runner as training (`do_group_rollout`), and prints each task's
rewards. Nothing is trained.

    uv run --extra snowflake python scripts/evaluate.py --host azureuser@<ip> --task human_resources --rollouts 8
    uv run --extra snowflake python scripts/evaluate.py --host azureuser@<ip> --task human_resources --rollouts 8 \\
        --checkpoint tinker://<run>/sampler_weights/final

Two uses:

  before training   which tasks are worth training on? Rewards are compared
                    within a group of rollouts of one task, so a task where
                    every rollout scores the same (all right, or all wrong
                    the same way) gives the optimizer nothing. Look for tasks
                    with a mean well inside 0..1 and rewards that differ.
  after training    the same command with --checkpoint (the `sampler_path` in
                    the run's checkpoints.jsonl) is the "after" to put next
                    to the "before". Keep every other setting the same.

With few rollouts the mean is rough: the reward takes a handful of values, so
eight rollouts cannot tell 0.6 from 0.75. The table also shows the share of
data-model columns matched and the number of turns, which move in smaller steps.

Needs what scripts/train.py needs, and spends Tinker credit for sampling. To
try the script with nothing real behind it:

    uv run python scripts/evaluate.py --stand-ins --rollouts 4 --max-turns 2

Records go under runs/eval/<time>/ (git-ignored), with warehouse passwords
replaced by <secret> as in training.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import tempfile
import time
from pathlib import Path

import tinker
from tinker_cookbook import tokenizer_utils
from tinker_cookbook.completers import TinkerTokenCompleter
from tinker_cookbook.rl.rollout_limits import ParseErrorPolicy
from tinker_cookbook.rl.rollouts import do_group_rollout

from elt_env.airbyte import AirbyteOnHost
from elt_env.dataset import check_tasks_are_supported
from elt_env.destination import DESTINATIONS, ground_truth_dir, make_destination
from elt_env.env import EltEnvGroupBuilder
from elt_env.leftovers import describe, find_leftovers
from elt_env.sandbox import DockerHost
from train import blank_secrets_in, load_env_file      # the same helpers the training script uses

REPO_ROOT = Path(__file__).resolve().parents[1]

# What is kept of each rollout's grade (see Grade.metrics in elt_env/reward.py).
KEPT = ("reward", "load_share", "model_share", "tables_total", "tables_loaded", "models_total", "models_right",
        "columns_total", "columns_matched")


def summarise(rows: list[dict]) -> dict:
    """One task's rollouts as a few numbers. `rows` holds only rollouts that were graded."""
    rewards = [row["reward"] for row in rows]
    columns = sum(row["columns_total"] for row in rows)
    return {
        "rollouts_graded": len(rows),
        "rewards": rewards,
        "mean_reward": statistics.fmean(rewards) if rewards else None,
        "rewards_differ": len(set(rewards)) > 1,
        "tables_loaded_share": (sum(r["tables_loaded"] for r in rows) / sum(r["tables_total"] for r in rows)) if rows else None,
        "columns_matched_share": (sum(r["columns_matched"] for r in rows) / columns) if columns else None,
        "mean_turns": statistics.fmean(row["turns"] for row in rows) if rows else None,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--host", help="SSH login of the machine running Docker and Airbyte, e.g. azureuser@1.2.3.4")
    where.add_argument("--stand-ins", action="store_true", help="no VM and no warehouse: try this script only")
    parser.add_argument("--task", action="append", help="task to measure; repeat for several (default: human_resources)")
    parser.add_argument("--destination", default="snowflake", choices=DESTINATIONS,
                        help="the warehouse rollouts load into (elt_env/destination.py lists what exists)")
    parser.add_argument("--rollouts", type=int, default=4, help="rollouts per task")
    parser.add_argument("--at-once", type=int, default=4,
                        help="rollouts run side by side; about 4 CPUs each on the VM for a three-table task")
    parser.add_argument("--model-name", default="Qwen/Qwen4-35B-A3B:peft:262144")
    parser.add_argument("--checkpoint", default=None,
                        help="sample from these saved weights (a tinker:// sampler path) and not from the base model")
    parser.add_argument("--renderer-name", default=None, help="prompt format; default: the one the cookbook recommends")
    # The defaults below are those of scripts/train.py, so that a measurement matches what training sees.
    parser.add_argument("--max-turns", type=int, default=50)
    parser.add_argument("--max-tokens-per-turn", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--command-timeout", type=int, default=600)
    parser.add_argument("--rollout-time-limit", type=int, default=1800, help="seconds; a rollout still running then is stopped and graded on what it left")
    args = parser.parse_args()
    tasks = args.task or ["human_resources"]

    load_env_file(REPO_ROOT / ".env")
    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit("TINKER_API_KEY is not set (put it in .env)")
    service = tinker.ServiceClient()
    limits = {m.model_name: m.max_context_length for m in (await service.get_server_capabilities_async()).supported_models}
    if args.model_name not in limits:
        raise SystemExit(f"Tinker does not offer {args.model_name}")
    context_window = limits[args.model_name]
    if args.checkpoint:
        sampling_client = await service.create_sampling_client(model_path=args.checkpoint)
    else:
        sampling_client = await service.create_sampling_client(base_model=args.model_name)
    policy = TinkerTokenCompleter(sampling_client=sampling_client, max_tokens=args.max_tokens_per_turn,
                                  temperature=args.temperature, context_window=context_window)
    tokenizer = tokenizer_utils.get_tokenizer(args.model_name)

    if args.stand_ins:
        from elt_env.standins import StandInAirbyte, StandInDestination, StandInHost, write_stand_in_ground_truth
        host, destination = StandInHost(), StandInDestination()
        destination.mixed_results = True
        airbyte = StandInAirbyte(destination)
        ground_truth = Path(tempfile.mkdtemp()) / "gt"
        for task in tasks:
            write_stand_in_ground_truth(ground_truth, task)
    else:
        host = DockerHost(ssh_target=args.host)
        destination = make_destination(args.destination, REPO_ROOT)
        airbyte = AirbyteOnHost(host)
        ground_truth = ground_truth_dir(destination.name, REPO_ROOT)
        check_tasks_are_supported(tasks, destination.name)

    folder = REPO_ROOT / "runs" / ("eval_stand_ins" if args.stand_ins else "eval") / time.strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
    weights = args.checkpoint or "the base model"
    print(f"measuring {args.model_name} ({weights}): {args.rollouts} rollouts of each of {tasks}, "
          f"{args.at_once} at once; records in {folder}", flush=True)

    summary: dict[str, dict] = {}
    secrets: list[str] = []
    sources_seen: dict[str, str] = {}
    started = time.monotonic()
    try:
        for task in tasks:
            rows, not_graded = [], 0
            for first in range(0, args.rollouts, args.at_once):
                size = min(args.at_once, args.rollouts - first)
                builder = EltEnvGroupBuilder(
                    task=task, group_size=size, model_name=args.model_name, renderer_name=args.renderer_name,
                    host=host, destination=destination, airbyte=airbyte, ground_truth_dir=ground_truth,
                    max_turns=args.max_turns, command_timeout=args.command_timeout,
                    max_trajectory_tokens=context_window, max_generation_tokens=args.max_tokens_per_turn,
                    parse_error_policy=ParseErrorPolicy(max_consecutive=2),
                    rollout_time_limit=args.rollout_time_limit, records_dir=folder / "rollouts",
                    sources_seen=sources_seen)
                group_started = time.monotonic()
                try:
                    group = await do_group_rollout(builder, policy)     # sets up, runs, grades and cleans up
                except Exception as error:      # e.g. fewer than two of the group could be graded
                    print(f"  {task}: a group of {size} was lost: {type(error).__name__}: {str(error)[:200]}", flush=True)
                    not_graded += size
                    continue
                finally:
                    secrets.extend(builder.secrets)
                    for line in builder.describe_endings():
                        print(f"  {line}", flush=True)
                not_graded += size - len(group.trajectories_G)
                for number, (trajectory, reward) in enumerate(zip(group.trajectories_G, group.get_total_rewards())):
                    last = trajectory.transitions[-1]
                    if "reward" not in last.metrics:    # stopped by the cookbook's loop without being graded
                        not_graded += 1
                        continue
                    rows.append({**{key: last.metrics[key] for key in KEPT}, "turns": len(trajectory.transitions),
                                 "reward_paid": reward})
                    # The whole conversation as the model saw it, in its own prompt format.
                    text = tokenizer.decode(last.ob.to_ints() + list(last.ac.tokens))
                    (folder / f"{task}_conversation_{first + number}.txt").write_text(text + "\n")
                print(f"  {task}: group of {size} done in {time.monotonic() - group_started:.0f} s; rewards so far "
                      f"{[round(row['reward'], 2) for row in rows]}", flush=True)
            summary[task] = {**summarise(rows), "rollouts_not_graded": not_graded}
    finally:
        changed = blank_secrets_in(folder, secrets)
        (folder / "summary.json").write_text(json.dumps(
            {"model": args.model_name, "checkpoint": args.checkpoint, "max_turns": args.max_turns,
             "temperature": args.temperature, "tasks": summary}, indent=2) + "\n")

    print(f"\ndone in {time.monotonic() - started:.0f} s; secrets blanked in {changed} file(s)\n")
    print(f"{'task':<28}{'graded':>7}{'mean':>7}{'differ':>8}{'tables':>8}{'columns':>9}{'turns':>7}  rewards")
    for task, s in summary.items():
        if not s["rollouts_graded"]:
            print(f"{task:<28}{0:>7}   (no rollout was graded; {s['rollouts_not_graded']} lost)")
            continue
        print(f"{task:<28}{s['rollouts_graded']:>7}{s['mean_reward']:>7.2f}{'yes' if s['rewards_differ'] else 'no':>8}"
              f"{s['tables_loaded_share']:>8.0%}{s['columns_matched_share']:>9.0%}{s['mean_turns']:>7.1f}  "
              f"{[round(r, 2) for r in s['rewards']]}"
              + (f"  ({s['rollouts_not_graded']} not graded)" if s["rollouts_not_graded"] else ""))
    print("\n" + describe(await find_leftovers(host, destination)))


if __name__ == "__main__":
    asyncio.run(main())
