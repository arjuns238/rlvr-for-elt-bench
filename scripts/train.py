"""Train a model on ELT-Bench rollouts with the Tinker cookbook's RL loop.

Each step runs one or more groups of rollouts of a task, grades every rollout
on the warehouse state it left (elt_env/reward.py), centres the rewards within
each group, and takes one optimizer step on Tinker. Step 2 samples from the
weights step 1 produced.

    uv run --extra snowflake python scripts/train.py --host azureuser@<ip> --steps 2 --group-size 4

Needs: TINKER_API_KEY in .env, the VM running with Airbyte, the task's sources
and the agent image, and snowflake_credential.json. This spends Tinker credit
for sampling and for training.

To try the training loop itself first, with nothing real behind it (no VM, no
warehouse; commands are echoed back and the stand-in rewards mean nothing):

    uv run python scripts/train.py --stand-ins --steps 2 --group-size 4 --max-turns 2

Everything is written under runs/train/<time>/ (git-ignored): the cookbook's
metrics and transcripts, and each rollout's grade. The model reads the task's
config.yaml, so those transcripts contain each rollout's warehouse password
(a login that is dropped with the rollout); it is replaced with <secret> in
every file after the run. Airbyte's admin password is never given to a rollout. The final checkpoint is deleted unless --keep-checkpoint is given.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import tempfile
import time
from pathlib import Path

import tinker
from tinker_cookbook.rl import train
from tinker_cookbook.rl.rollout_limits import ParseErrorPolicy

from elt_env.airbyte import AirbyteOnHost
from elt_env.dataset import EltDatasetBuilder
from elt_env.env import EltEnvGroupBuilder
from elt_env.leftovers import describe, find_leftovers
from elt_env.sandbox import DockerHost

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_env_file(path: Path) -> None:
    """Put the KEY=value lines of .env into this process's environment (existing values win)."""
    if path.is_file():
        for line in path.read_text().splitlines():
            match = re.match(r"^([A-Z_][A-Z0-9_]*)=(.*)$", line.strip())
            if match:
                os.environ.setdefault(match.group(1), match.group(2).strip().strip('"').strip("'"))


def blank_secrets_in(folder: Path, secrets: list[str]) -> int:
    """Replace each secret with <secret> in every text file under `folder`. Returns how many files changed."""
    secrets = [s for s in secrets if s and len(s) >= 6]
    changed = 0
    for path in folder.rglob("*"):
        if not path.is_file():
            continue
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            continue
        cleaned = text
        for secret in secrets:
            cleaned = cleaned.replace(secret, "<secret>")
        if cleaned != text:
            path.write_text(cleaned)
            changed += 1
    return changed


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--host", help="SSH login of the machine running Docker and Airbyte, e.g. azureuser@1.2.3.4")
    where.add_argument("--stand-ins", action="store_true", help="no VM and no warehouse: try the training loop only")
    parser.add_argument("--task", action="append", help="task to train on; repeat for several (default: human_resources)")
    parser.add_argument("--model-name", default="Qwen/Qwen4-35B-A3B:peft:262144")
    parser.add_argument("--renderer-name", default=None,
                        help="prompt format; default: the one the cookbook recommends for the model. It decides how many "
                             "tokens are trained on: a format that drops earlier reasoning from the conversation makes "
                             "every turn its own training example (e.g. use qwen3_5_preserve_thinking for Qwen3.5)")
    parser.add_argument("--steps", type=int, default=2, help="optimizer steps; one batch of groups per step")
    parser.add_argument("--groups-per-step", type=int, default=1)
    parser.add_argument("--group-size", type=int, default=4, help="rollouts of the same task whose rewards are compared")
    parser.add_argument("--max-turns", type=int, default=50)
    parser.add_argument("--max-tokens-per-turn", type=int, default=8192, help="enough to write a file in one reply")
    parser.add_argument("--command-timeout", type=int, default=600)
    parser.add_argument("--rollout-time-limit", type=int, default=1800, help="seconds; a rollout still running then is dropped")
    parser.add_argument("--time-limit", type=int, default=7200, help="seconds for the whole run")
    parser.add_argument("--learning-rate", type=float, default=1e-5, help="the cookbook's Harbor RL recipe uses 1e-5")
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--loss-fn", default="importance_sampling",
                        help="the cookbook's default for this loop; 'ppo' is the clipped objective GRPO uses")
    parser.add_argument("--keep-checkpoint", action="store_true")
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

    # ---- the environment ----
    secrets: list[str] = []
    if args.stand_ins:
        from elt_env.standins import StandInAirbyte, StandInDestination, StandInHost, write_stand_in_ground_truth
        host, destination = StandInHost(), StandInDestination()
        destination.mixed_results = True        # so that rewards differ within a group
        airbyte = StandInAirbyte(destination)
        ground_truth = Path(tempfile.mkdtemp()) / "gt"
        write_stand_in_ground_truth(ground_truth)
    else:
        from elt_env.snowflake import SnowflakeDestination
        host = DockerHost(ssh_target=args.host)
        destination = SnowflakeDestination(REPO_ROOT / "snowflake_credential.json")
        airbyte = AirbyteOnHost(host)
        ground_truth = REPO_ROOT / "ground_truth" / "gt_snowflake"

    log_path = REPO_ROOT / "runs" / ("train_stand_ins" if args.stand_ins else "train") / time.strftime("%Y%m%d-%H%M%S")
    groups: list[EltEnvGroupBuilder] = []
    sources_seen: dict[str, str] = {}      # shared by every group, so a source changed in one group stops the next

    def make_group(task: str) -> EltEnvGroupBuilder:
        group = EltEnvGroupBuilder(
            task=task, group_size=args.group_size, model_name=args.model_name, renderer_name=args.renderer_name,
            host=host,
            destination=destination, airbyte=airbyte, ground_truth_dir=ground_truth,
            max_turns=args.max_turns, command_timeout=args.command_timeout,
            max_trajectory_tokens=context_window, max_generation_tokens=args.max_tokens_per_turn,
            parse_error_policy=ParseErrorPolicy(max_consecutive=2),
            rollout_time_limit=args.rollout_time_limit, records_dir=log_path / "rollouts",
            sources_seen=sources_seen)
        groups.append(group)
        return group

    config = train.Config(
        model_name=args.model_name,
        recipe_name="elt_bench_rl",
        dataset_builder=EltDatasetBuilder(tasks=tasks, make_group=make_group, n_batches=args.steps,
                                          groups_per_batch=args.groups_per_step, renderer_name=args.renderer_name,
                                          destination=None if args.stand_ins else destination.name),
        renderer_name=args.renderer_name,
        learning_rate=args.learning_rate,
        lora_rank=args.lora_rank,
        loss_fn=args.loss_fn,
        max_tokens=args.max_tokens_per_turn,
        max_steps=args.steps,
        log_path=str(log_path),
        eval_every=0,
        save_every=0,
        catch_group_errors=True,        # a group that cannot be run is skipped; it does not end the run
        num_groups_to_log=args.groups_per_step,
    )

    print(f"training {args.model_name}: {args.steps} steps x {args.groups_per_step} group(s) x {args.group_size} rollouts "
          f"on {tasks}; loss {args.loss_fn}; logs in {log_path}", flush=True)
    started = time.monotonic()
    outcome = "finished"
    try:
        await asyncio.wait_for(train.main(config), timeout=args.time_limit)
    except asyncio.TimeoutError:
        outcome = f"stopped by the {args.time_limit} s time limit"
    except Exception as error:
        outcome = f"stopped by an error: {type(error).__name__}: {str(error)[:300]}"
    finally:
        for group in groups:            # normally already done by the loop; repeated in case the run was cut short
            await group.cleanup()
            secrets.extend(group.secrets)
        changed = blank_secrets_in(log_path, secrets) if log_path.exists() else 0
    print(f"\n{outcome} after {time.monotonic() - started:.0f} s; secrets blanked in {changed} log file(s)")

    # ---- what happened ----
    print("\nrollouts and their grades (group by group, in the order the groups were made):")
    for number, group in enumerate(groups, start=1):
        rewards = [f"{rollout_id.split('-')[-1]}: " + ("none" if g.reward is None else f"{g.reward:.2f}")
                   for rollout_id, g in group.grades.items()]
        print(f"  group {number} ({group.task}): {rewards or 'no rollout was graded'}")

    metrics_file = log_path / "metrics.jsonl"
    if metrics_file.is_file():
        wanted = ("step", "env/all/reward/total", "env/all/by_group/frac_mixed", "env/all/by_group/frac_all_good",
                  "env/all/by_group/frac_all_bad", "optim/kl_sample_train_v1", "optim/entropy",
                  "tokens/sampled", "cost/cumulative_usd", "time/total")
        print("\nfrom the cookbook's metrics, one line per step:")
        for line in metrics_file.read_text().splitlines():
            row = json.loads(line)
            shown = {key: (round(value, 4) if isinstance(value, float) else value) for key, value in row.items() if key in wanted}
            if shown:
                print("  ", shown)

    # ---- were the conversations trained on once, or once per turn? ----
    summaries = sorted(log_path.glob("iteration_*/train_rollout_summaries.jsonl"))
    if metrics_file.is_file() and summaries:
        final_prompts = sum(int(json.loads(line)["final_ob_len"]) for path in summaries
                            for line in path.read_text().splitlines())
        trained = max((json.loads(line).get("tokens/cumulative/trained", 0)
                       for line in metrics_file.read_text().splitlines()), default=0)
        if final_prompts:
            ratio = trained / final_prompts
            print(f"\ntokens trained on: {trained}; the rollouts' final prompts add up to {final_prompts} "
                  f"({ratio:.1f} times)")
            if ratio > 2:
                print("WARNING: every turn was trained on as its own example, which multiplies the training cost. "
                      "This prompt format changes earlier parts of the conversation between turns; "
                      "pick one that keeps them with --renderer-name.")

    # ---- the final checkpoint ----
    checkpoints = log_path / "checkpoints.jsonl"
    if checkpoints.is_file() and not args.keep_checkpoint:
        rest = service.create_rest_client()
        for line in checkpoints.read_text().splitlines():
            for key, value in json.loads(line).items():
                if key.endswith("_path") and isinstance(value, str) and value.startswith("tinker://"):
                    try:
                        await rest.delete_checkpoint_from_tinker_path_async(value)
                        print(f"deleted checkpoint {value}")
                    except Exception as error:
                        print(f"could not delete checkpoint {value}: {type(error).__name__}: {str(error)[:120]}")

    # ---- nothing left behind ----
    print("\n" + describe(await find_leftovers(host, destination)))


if __name__ == "__main__":
    asyncio.run(main())
