"""Where the time of each rollout of a training run went.

    python3 scripts/time_breakdown.py runs/train/<time>

Reads only the cookbook's records of a run (timing_spans.jsonl and each step's
train_rollout_summaries.jsonl). For every rollout it prints the seconds spent
waiting for the model's replies and the seconds spent in commands, sorted into
kinds by the command's text (see KINDS: rough, a command counts under the
first kind it matches).

The records time each reply and each command but do not say which rollout they
belong to. A rollout is a chain: a command starts when its reply ends and the
next reply starts when that command ends, so the chains are rebuilt from the
clock times, and a chain is given to the rollout with the same number of
turns. Two rollouts of one step with the same number of turns may be swapped.

Grading happens inside a rollout's last command. Setting up comes before the
first reply and cleaning up after the last command; both are per group.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

KINDS = [("waiting for syncs", r"check_job_status|sleep|/jobs|jobType"), ("terraform", r"terraform"),
         ("dbt", r"\bdbt\b"), ("warehouse queries", r"snowflake|snowsql")]
OTHER = "reading and writing files"


def kind_of(command: str) -> str:
    return next((kind for kind, pattern in KINDS if re.search(pattern, command)), OTHER)


def chains_of(spans: list[dict]) -> list[list[tuple[dict, dict | None]]]:
    """Each rollout's (reply, command) pairs in order, rebuilt from clock times."""
    replies = sorted((s for s in spans if s["name"] == "policy_sample"), key=lambda s: s["wall_start"])
    commands = [s for s in spans if s["name"] == "env_step"]
    first_turn = replies[0]["wall_start"]

    def take(pool: list[dict], at: float) -> dict | None:
        nearest = min(pool, key=lambda s: abs(s["wall_start"] - at), default=None)
        if nearest is None or abs(nearest["wall_start"] - at) > 0.5:
            return None
        pool.remove(nearest)
        return nearest

    chains = []
    for reply in [r for r in replies if r["wall_start"] - first_turn < 1.0]:
        replies.remove(reply)
        chain = []
        while reply is not None:
            command = take(commands, reply["wall_end"])
            chain.append((reply, command))
            reply = take(replies, command["wall_end"]) if command else None
        chains.append(chain)
    return chains


def main() -> None:
    run = Path(sys.argv[1])
    for step, line in enumerate((run / "timing_spans.jsonl").read_text().splitlines()):
        spans = json.loads(line)["spans"]
        if not any(s["name"] == "policy_sample" for s in spans):
            continue
        rollouts = [json.loads(row) for row in
                    (run / f"iteration_{step:06d}" / "train_rollout_summaries.jsonl").read_text().splitlines()]
        first_turn = min(s["wall_start"] for s in spans if s["name"] == "policy_sample")
        group_end = max(s["wall_end"] for s in spans if s["name"].startswith("do_group_rollout"))
        chains = sorted(chains_of(spans), key=len)
        last_command = max(command["wall_end"] for chain in chains for _, command in chain if command)
        optimizer = sum(s["duration"] for s in spans if s["name"] == "do_train_step_and_get_sampling_client")
        print(f"\nstep {step}: setting up {first_turn:.0f} s, slowest rollout done at {last_command:.0f} s, "
              f"cleaning up {group_end - last_command:.0f} s, optimizer step {optimizer:.0f} s")
        for chain in chains:
            rollout = next((r for r in rollouts if len(r["steps"]) == len(chain)), None)
            by_kind: dict[str, float] = {}
            if rollout:
                rollouts.remove(rollout)
                for (_, command), turn in zip(chain, rollout["steps"]):
                    if command:
                        calls = " ".join(v for k, v in turn["logs"].items() if k.startswith("tool_call"))
                        by_kind[kind_of(calls)] = by_kind.get(kind_of(calls), 0.0) + command["duration"]
            ended = max((command["wall_end"] for _, command in chain if command), default=0.0)
            parts = "; ".join(f"{kind} {seconds:.0f}" for kind, seconds in sorted(by_kind.items(), key=lambda kv: -kv[1]))
            print(f"  {len(chain):2d} turns, reward {rollout['total_reward'] if rollout else '?'}, done at {ended:4.0f} s: "
                  f"model's replies {sum(reply['duration'] for reply, _ in chain):.0f}; {parts}")


if __name__ == "__main__":
    main()
