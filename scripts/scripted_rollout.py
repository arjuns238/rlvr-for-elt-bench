"""Run one rollout through the real environment with a script in place of the model.

This exercises everything between the model and the reward on the real stack:
setting up a rollout (database, Airbyte workspace, container), running
commands through the cookbook's tool-calling loop, collecting the evidence,
grading it, and cleaning up. No model is sampled and no Tinker key is used.

Two scripts are available:

  --policy nothing    replies once without a tool call. The rollout ends at
                      once and must score 0.
  --policy solution   writes a saved solution into the container and runs its
                      commands. A correct solution must score 1.

The solution is not part of this repository. `--solution-dir` is a folder of
files to write under /workspace/elt, and `--commands-file` lists the commands
to run, one per line, in /workspace.

Usage (the VM must be running, with Airbyte, the task's sources and the agent image set up):

    uv run --extra snowflake python scripts/scripted_rollout.py --host azureuser@<ip> --policy nothing
    uv run --extra snowflake python scripts/scripted_rollout.py --host azureuser@<ip> --policy solution \\
        --solution-dir runs/dry_run_human_resources/elt --commands-file runs/dry_run_human_resources/commands.txt

`--parallel N` runs N such rollouts of the task at the same time, each with its
own database, Airbyte workspace and container. That shows whether the VM can
carry a training group, without spending anything on a model.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from tinker_cookbook.renderers.base import ToolCall

from elt_env.airbyte import AirbyteOnHost
from elt_env.destination import DESTINATIONS, ground_truth_dir, make_destination
from elt_env.env import EltEnvGroupBuilder
from elt_env.leftovers import describe, find_leftovers
from elt_env.sandbox import DockerHost

REPO_ROOT = Path(__file__).resolve().parents[1]
END_OF_FILE = "ELT_ENV_END_OF_FILE"     # heredoc marker; must not appear in any solution file


def solution_commands(solution_dir: Path, commands_file: Path) -> list[str]:
    """The commands the script 'model' will send: write the files, then run the saved commands."""
    files = sorted(path for path in solution_dir.rglob("*") if path.is_file())
    writes = []
    for path in files:
        content = path.read_text()
        if END_OF_FILE in content:
            raise SystemExit(f"{path} contains the heredoc marker")
        target = f"elt/{path.relative_to(solution_dir)}"
        writes.append(f"mkdir -p \"$(dirname '{target}')\" && cat > '{target}' <<'{END_OF_FILE}'\n"
                      f"{content.rstrip(chr(10))}\n{END_OF_FILE}")
    runs = [line.strip() for line in commands_file.read_text().splitlines()
            if line.strip() and not line.startswith("#")]
    return ["\n".join(writes) + f"\necho wrote {len(files)} files"] + runs


def tool_call_message(command: str, number: int) -> dict:
    """An assistant turn that calls the bash tool, as the cookbook's loop would parse one from a model."""
    call = ToolCall(id=f"call_{number}",
                    function=ToolCall.FunctionBody(name="bash", arguments=json.dumps({"command": command})))
    return {"role": "assistant", "content": f"Step {number}.", "tool_calls": [call]}


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--host", required=True, help="SSH login of the machine running Docker and Airbyte, e.g. azureuser@1.2.3.4")
    parser.add_argument("--task", default="human_resources")
    parser.add_argument("--destination", default="snowflake", choices=DESTINATIONS,
                        help="the warehouse rollouts load into (elt_env/destination.py lists what exists)")
    parser.add_argument("--policy", choices=["nothing", "solution"], required=True)
    parser.add_argument("--solution-dir", type=Path)
    parser.add_argument("--commands-file", type=Path)
    parser.add_argument("--model-name", default="Qwen/Qwen3.5-4B",
                        help="only used to format the prompt the way that model would see it")
    parser.add_argument("--command-timeout", type=int, default=600)
    parser.add_argument("--parallel", type=int, default=1, help="rollouts to run at the same time")
    parser.add_argument("--keep", action="store_true", help="skip cleanup, to look at what the rollout left")
    args = parser.parse_args()

    commands: list[str] = []
    if args.policy == "solution":
        if not (args.solution_dir and args.commands_file):
            parser.error("--policy solution needs --solution-dir and --commands-file")
        commands = solution_commands(args.solution_dir, args.commands_file)

    host = DockerHost(ssh_target=args.host)
    destination = make_destination(args.destination, REPO_ROOT)
    airbyte = AirbyteOnHost(host)
    records = REPO_ROOT / "runs" / "scripted_rollouts"
    builder = EltEnvGroupBuilder(
        task=args.task, group_size=args.parallel, model_name=args.model_name, host=host, destination=destination,
        airbyte=airbyte, ground_truth_dir=ground_truth_dir(destination.name, REPO_ROOT),
        max_turns=len(commands) + 5, command_timeout=args.command_timeout, records_dir=records)

    started = time.monotonic()

    async def run_one(env, rollout) -> None:
        """Send the script's commands to one rollout, end it, and print what it scored."""
        label = rollout.rollout_id.split("-")[-1]
        message_env = env.message_env
        await message_env.initial_observation()
        step = None
        for number, command in enumerate(commands, start=1):
            began = time.monotonic()
            step = await message_env.step(tool_call_message(command, number))
            answer = json.loads(step.next_messages[-1]["content"])
            shown = command.splitlines()[0][:80] + (" ..." if "\n" in command or len(command) > 80 else "")
            print(f"[{label} {number}] exit {answer['exit_code']} after {time.monotonic() - began:.0f} s: {shown}", flush=True)
            print(f"[{label} {number}]   output ends: {(answer['stdout'] + answer['stderr']).strip()[-300:]!r}", flush=True)
            if step.episode_done:
                break
        if step is None or not step.episode_done:
            began = time.monotonic()
            step = await message_env.step({"role": "assistant", "content": "Finished."})
            print(f"[{label}] ended; grading took {time.monotonic() - began:.0f} s", flush=True)
        print(f"[{label}] reward {step.reward} after {time.monotonic() - started:.0f} s\n"
              + "\n".join(f"[{label}]   " + line for line in builder.grades[rollout.rollout_id].report().splitlines()), flush=True)

    try:
        envs = await builder.make_envs()
        print(f"{len(envs)} rollout(s) set up in {time.monotonic() - started:.0f} s: "
              + ", ".join(f"{r.rollout_id} in {r.database}" + (" (API connector published)" if r.api_connector else "")
                          for r in builder.rollouts), flush=True)
        first_messages = await envs[0].message_env.initial_observation()
        print(f"the model would be shown {len(first_messages)} messages, "
              f"{sum(len(str(m['content'])) for m in first_messages)} characters in all\n", flush=True)
        outcomes = await asyncio.gather(*(run_one(env, rollout) for env, rollout in zip(envs, builder.rollouts)),
                                        return_exceptions=True)
        for rollout, outcome in zip(builder.rollouts, outcomes):
            if isinstance(outcome, Exception):
                print(f"[{rollout.rollout_id.split('-')[-1]}] FAILED: {type(outcome).__name__}: {str(outcome)[:300]}")
        print(f"records saved under {records}")
    finally:
        if args.keep:
            print("\n--keep given: nothing was cleaned up")
        else:
            await builder.cleanup()
            print(f"\ncleaned up after {time.monotonic() - started:.0f} s in all: "
                  + describe(await find_leftovers(host, destination)))


if __name__ == "__main__":
    asyncio.run(main())
