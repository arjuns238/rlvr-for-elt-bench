"""The training data, in the form the Tinker cookbook's training loop takes.

The loop asks a dataset for batch number i and gets a list of group builders;
it runs every group's rollouts, centres each rollout's reward on its group's
mean, and takes one optimizer step per batch. Here a group is `group_size`
rollouts of one ELT-Bench task (see env.py), and a batch is
`groups_per_batch` such groups, each on a different task where there are
enough tasks.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence

import chz
from tinker_cookbook.rl.types import RLDataset, RLDatasetBuilder

from elt_env import official
from elt_env.airbyte import unverified_source_kinds
from elt_env.env import EltEnvGroupBuilder


def check_tasks_are_supported(tasks: list[str], destination: str) -> None:
    """Stop before any rollout if a task uses a kind of source the Airbyte check does not know."""
    problems = {task: kinds for task in tasks
                if (kinds := unverified_source_kinds(official.task_config(task, destination)))}
    if problems:
        raise ValueError(
            "these tasks use kinds of source the Airbyte check is not verified for, so they could never "
            "earn the loading part of the reward: "
            + "; ".join(f"{task} ({', '.join(kinds)})" for task, kinds in sorted(problems.items())))


class EltDataset(RLDataset):
    def __init__(self, batches: list[list[EltEnvGroupBuilder]]):
        self.batches = batches

    def get_batch(self, index: int) -> Sequence[EltEnvGroupBuilder]:
        return self.batches[index]

    def __len__(self) -> int:
        return len(self.batches)


@chz.chz
class EltDatasetBuilder(RLDatasetBuilder):
    """`n_batches` batches of `groups_per_batch` groups.

    Tasks are taken in a random order fixed by `seed`, starting over when the
    list runs out: the cookbook's loop does not shuffle, so the builder has to.
    Every group gets a builder of its own from `make_group`, because a builder
    keeps track of the databases and containers it started.
    """

    tasks: list[str]
    make_group: Callable[[str], EltEnvGroupBuilder]
    n_batches: int
    groups_per_batch: int = 1
    seed: int = 0
    renderer_name: str | None = None
    destination: str | None = None      # the warehouse's name; when given, unsupported tasks are refused

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        if self.destination:
            check_tasks_are_supported(self.tasks, self.destination)
        order = random.Random(self.seed).sample(self.tasks, len(self.tasks))
        needed = self.n_batches * self.groups_per_batch
        tasks = [order[i % len(order)] for i in range(needed)]
        batches = [[self.make_group(task) for task in tasks[b * self.groups_per_batch:(b + 1) * self.groups_per_batch]]
                   for b in range(self.n_batches)]
        return EltDataset(batches), None
