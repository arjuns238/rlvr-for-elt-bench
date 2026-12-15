"""Run one rollout of an ELT-Bench task with a model sampled from Tinker, and grade it.

The model is shown the benchmark's own instruction and has one tool, bash, in
the task's container. It works until it replies without a tool call, or a
limit stops it. Then the warehouse and Airbyte are read and the rollout is
graded, whatever stopped it.

    uv run --extra snowflake python scripts/model_rollout.py --host azureuser@<ip>

Needs: TINKER_API_KEY in .env, the VM running with Airbyte, the task's sources
and the agent image, and snowflake_credential.json. This spends Tinker credit
(prompt and generated tokens; nothing is trained).

To try the model against the real prompt first, with nothing real behind it
(no VM, no warehouse; commands are echoed back, and the stand-in grade is not
a result):

    uv run python scripts/model_rollout.py --stand-ins --max-turns 2

What the environment pays and what the rollout is worth can differ: the
cookbook's loop pays -0.1 without grading when a rollout runs out of context,
when one reply hits the token limit, or when a tool call cannot be parsed.
This script prints both.

Secrets: the model reads /workspace/config.yaml, so the rollout's warehouse
password passes through its prompts to Tinker. That login exists only for this
rollout and is dropped at the end; it is also replaced with <secret> in
everything this script prints or saves. Airbyte's admin password is never given
to the rollout: it talks to a gateway with a throwaway password of its own.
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
from tinker_cookbook.completers import TinkerTokenCompleter
from tinker_cookbook.rl.rollout_limits import ParseErrorPolicy
from tinker_cookbook.rl.rollouts import do_single_rollout
from tinker_cookbook.rl.types import STOP_METRIC_PREFIX

from elt_env.airbyte import AirbyteOnHost
from elt_env.destination import DESTINATIONS, ground_truth_dir, make_destination
from elt_env.env import EltEnvGroupBuilder
from elt_env.leftovers import describe, find_leftovers
from elt_env.sandbox import DockerHost

REPO_ROOT = Path(__file__).resolve().parents[1]

# USD per million tokens for Qwen/Qwen4-35B-A3B, from Tinker's price page on 2026-12-13.
# Only used to print an estimate; the bill is Tinker's.
PREFILL_PRICE, CACHED_PREFILL_PRICE, SAMPLE_PRICE = 0.12, 0.012, 0.96


def load_env_file(path: Path) -> None:
    """Put the KEY=value lines of .env into this process's environment (existing values win)."""
    if path.is_file():
        for line in path.read_text().splitlines():
            match = re.match(r"^([A-Z_][A-Z0-9_]*)=(.*)$", line.strip())
            if match:
                os.environ.setdefault(match.group(1), match.group(2).strip().strip('"').strip("'"))


def redactor(secrets: list[str]):
    """A function that replaces each of `secrets` in a text with <secret>.

    The list is read each time, so secrets added to it later are covered too.
    """

    def redact(text: str) -> str:
        for secret in secrets:
            if secret and len(secret) >= 6:
                text = text.replace(secret, "<secret>")
        return text

    return redact


def message_text(message: dict) -> str:
    """One conversation message as plain text, tool calls included."""
    content = message.get("content")
    parts = [content if isinstance(content, str) else json.dumps(content, default=str)]
    for call in message.get("tool_calls") or []:
        parts.append(f"[tool call] {call.function.name}({call.function.arguments})")
    for call in message.get("unparsed_tool_calls") or []:
        parts.append(f"[tool call that could not be parsed] {call.raw_text}")
    return "\n".join(p for p in parts if p)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--host", help="SSH login of the machine running Docker and Airbyte, e.g. azureuser@1.2.3.4")
    where.add_argument("--stand-ins", action="store_true", help="no VM and no warehouse: try the model against the prompt only")
    parser.add_argument("--task", default="human_resources")
    parser.add_argument("--destination", default="snowflake", choices=DESTINATIONS,
                        help="the warehouse rollouts load into (elt_env/destination.py lists what exists)")
    parser.add_argument("--model-name", default="Qwen/Qwen4-35B-A3B:peft:262144")
    parser.add_argument("--renderer-name", default=None, help="prompt format; default: the one the cookbook recommends for the model")
    parser.add_argument("--max-turns", type=int, default=60)
    parser.add_argument("--max-tokens-per-turn", type=int, default=4096, help="enough to write a file in one reply")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--command-timeout", type=int, default=600)
    parser.add_argument("--time-limit", type=int, default=2700,
                        help="seconds for the whole rollout; when it runs out the rollout is stopped, graded and cleaned up")
    parser.add_argument("--keep", action="store_true", help="skip cleanup, to look at what the rollout left")
    args = parser.parse_args()

    load_env_file(REPO_ROOT / ".env")
    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit("TINKER_API_KEY is not set (put it in .env)")

    # ---- the model ----
    service = tinker.ServiceClient()
    limits = {m.model_name: m.max_context_length for m in (await service.get_server_capabilities_async()).supported_models}
    if args.model_name not in limits:
        raise SystemExit(f"Tinker does not offer {args.model_name}")
    context_window = limits[args.model_name]
    sampling_client = await service.create_sampling_client(base_model=args.model_name)
    policy = TinkerTokenCompleter(sampling_client=sampling_client, max_tokens=args.max_tokens_per_turn,
                                  temperature=args.temperature, context_window=context_window)

    # ---- the environment ----
    secrets: list[str] = []
    if args.stand_ins:
        from elt_env.standins import StandInAirbyte, StandInDestination, StandInHost, write_stand_in_ground_truth
        host, destination = StandInHost(), StandInDestination()
        airbyte = StandInAirbyte(destination)
        ground_truth = Path(tempfile.mkdtemp()) / "gt"
        write_stand_in_ground_truth(ground_truth, args.task)
    else:
        host = DockerHost(ssh_target=args.host)
        destination = make_destination(args.destination, REPO_ROOT)
        airbyte = AirbyteOnHost(host)
        ground_truth = ground_truth_dir(destination.name, REPO_ROOT)
    redact = redactor(secrets)

    records = REPO_ROOT / "runs" / ("model_rollouts_stand_ins" if args.stand_ins else "model_rollouts")
    builder = EltEnvGroupBuilder(
        task=args.task, group_size=1, model_name=args.model_name, renderer_name=args.renderer_name,
        host=host, destination=destination, airbyte=airbyte, ground_truth_dir=ground_truth,
        max_turns=args.max_turns, command_timeout=args.command_timeout,
        # Stop before the prompt outgrows the model, and leave room for one more reply.
        max_trajectory_tokens=context_window, max_generation_tokens=args.max_tokens_per_turn,
        # One unparseable tool call gets an error message back, as it would from a real tool; two in a row end the rollout.
        parse_error_policy=ParseErrorPolicy(max_consecutive=2),
        records_dir=records)

    started = time.monotonic()
    trajectory = None
    stopped_by = "the rollout ended by itself"
    try:
        env = (await builder.make_envs())[0]
        rollout = builder.rollouts[-1]
        secrets.extend(builder.secrets)
        print(f"model {args.model_name} (context {context_window} tokens), rollout {rollout.rollout_id}, "
              f"database {rollout.database}; set up in {time.monotonic() - started:.0f} s", flush=True)

        try:
            trajectory = await asyncio.wait_for(do_single_rollout(policy, env), timeout=args.time_limit)
        except asyncio.TimeoutError:
            stopped_by = f"the {args.time_limit} s time limit"
        except Exception as error:      # for example a failed grading; what was done is still reported below
            stopped_by = redact(f"an error: {type(error).__name__}: {error}")
        rollout_seconds = time.monotonic() - started

        # ---- what happened, turn by turn ----
        history = list(env.message_env.history)
        first = len(env.message_env.initial_messages)
        folder = records / rollout.rollout_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "transcript.txt").write_text(redact("\n\n".join(
            f"===== {message['role']} =====\n{message_text(message)}" for message in history)) + "\n")
        print(f"\n{len([m for m in history[first:] if m['role'] == 'assistant'])} model turns in {rollout_seconds:.0f} s; "
              f"stopped by: {stopped_by}")
        for message in history[first:]:
            text = redact(message_text(message)).replace("\n", " ")
            print(f"  {message['role']:<9} {text[:260]}{' ...' if len(text) > 260 else ''}")

        # ---- tokens and what the environment paid ----
        if trajectory is not None:
            prompt = [t.ob.length for t in trajectory.transitions]
            sampled = [len(t.ac.tokens) for t in trajectory.transitions]
            new_prompt = prompt[-1] if prompt else 0      # roughly: tokens seen for the first time
            cost_cached = ((sum(prompt) - new_prompt) * CACHED_PREFILL_PRICE + new_prompt * PREFILL_PRICE
                           + sum(sampled) * SAMPLE_PRICE) / 1e6
            cost_uncached = (sum(prompt) * PREFILL_PRICE + sum(sampled) * SAMPLE_PRICE) / 1e6
            last = trajectory.transitions[-1].metrics if trajectory.transitions else {}
            stop_reasons = [key.removeprefix(STOP_METRIC_PREFIX) for key in last if key.startswith(STOP_METRIC_PREFIX)]
            paid = sum(t.reward for t in trajectory.transitions)
            print(f"\ntokens: {sum(prompt)} prompt over {len(prompt)} turns (largest prompt {max(prompt, default=0)}), "
                  f"{sum(sampled)} generated; estimated cost ${cost_cached:.2f} if repeated prompt is cached, "
                  f"${cost_uncached:.2f} if not")
            print(f"the environment's stop reason: {stop_reasons or 'none recorded'}; reward it paid: {paid}")
            (folder / "tokens.json").write_text(json.dumps(
                {"prompt_tokens_per_turn": prompt, "generated_tokens_per_turn": sampled, "seconds": rollout_seconds,
                 "stop_reasons": stop_reasons, "reward_paid": paid}, indent=2) + "\n")

        # ---- what the rollout left behind is worth, whatever stopped it ----
        result = builder.grades.get(rollout.rollout_id)
        if result is None:
            try:
                result = await builder.collect_and_grade(rollout)
            except Exception as error:
                print(redact(f"\ncould not grade: {type(error).__name__}: {error}"))
        if result is not None:
            print("\ngrade of what was left behind" + (" (stand-ins: not a result)" if args.stand_ins else "") + ":")
            print(result.report())
        print(f"\nfull transcript, with secrets blanked: {folder / 'transcript.txt'}")
    finally:
        if args.keep:
            print("\n--keep given: nothing was cleaned up")
        else:
            await builder.cleanup()
            print("\ncleaned up: " + describe(await find_leftovers(host, destination)))


if __name__ == "__main__":
    asyncio.run(main())
