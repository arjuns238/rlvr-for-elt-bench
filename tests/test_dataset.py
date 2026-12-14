"""The training data as the cookbook's loop is given it (elt_env/dataset.py): which task each group of
each step is on, and that a task the environment cannot grade is refused before any rollout is paid for."""

from __future__ import annotations

import asyncio

import pytest

from elt_env import dataset as dataset_module
from elt_env.dataset import EltDatasetBuilder, check_tasks_are_supported

TASKS = ["human_resources", "address", "airline"]


def build(stand_ins, **options):
    made = []

    def make_group(task):
        made.append(stand_ins.make_group(task))
        return made[-1]

    train, test = asyncio.run(EltDatasetBuilder(tasks=options.pop("tasks", TASKS), make_group=make_group, **options)())
    return train, test, made


def test_one_batch_per_step_and_the_asked_number_of_groups_in_each(stand_ins):
    train, test, made = build(stand_ins, n_batches=4, groups_per_batch=2)
    assert len(train) == 4 and test is None
    assert all(len(train.get_batch(i)) == 2 for i in range(4))
    assert len(made) == 8 and len({id(group) for group in made}) == 8      # every group has a builder of its own


def test_tasks_are_taken_in_turn_so_every_task_comes_up_equally_often(stand_ins):
    train, _, _ = build(stand_ins, n_batches=6, groups_per_batch=1)
    order = [train.get_batch(i)[0].task for i in range(6)]
    assert sorted(order[:3]) == sorted(TASKS) and order[3:] == order[:3]


def test_the_groups_of_one_step_are_on_different_tasks_when_there_are_enough(stand_ins):
    train, _, _ = build(stand_ins, n_batches=2, groups_per_batch=3)
    assert all(sorted(group.task for group in train.get_batch(i)) == sorted(TASKS) for i in range(2))


def test_the_order_is_fixed_by_the_seed(stand_ins):
    def order(seed):
        train, _, _ = build(stand_ins, n_batches=3, seed=seed)
        return [train.get_batch(i)[0].task for i in range(3)]

    assert order(0) == order(0)
    assert len({tuple(order(seed)) for seed in range(8)}) > 1


def test_one_task_is_repeated_every_step(stand_ins):
    train, _, _ = build(stand_ins, tasks=["human_resources"], n_batches=3)
    assert [train.get_batch(i)[0].task for i in range(3)] == ["human_resources"] * 3


def test_a_task_with_a_kind_of_source_the_airbyte_check_does_not_know_is_refused_before_any_rollout(stand_ins, monkeypatch):
    real = dataset_module.official.task_config

    def with_an_unknown_kind(task, destination):
        config = dict(real(task, destination))
        if task == "airline":
            config["kafka"] = {"tables": ["events"]}
        return config

    monkeypatch.setattr(dataset_module.official, "task_config", with_an_unknown_kind)
    with pytest.raises(ValueError, match=r"airline \(kafka\)"):
        build(stand_ins, n_batches=1, destination="snowflake")
    assert stand_ins.destination.databases == set()
    check_tasks_are_supported(["human_resources", "address"], "snowflake")     # these two are fine
