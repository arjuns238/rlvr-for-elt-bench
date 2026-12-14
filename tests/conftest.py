"""Shared by every test.

Three things a test run on a fresh machine depends on are settled here, once:

  the ELT-Bench checkout   most tests read the benchmark's own files. Without the
                           checkout the run stops at once and says how to get it.
  no network               every test runs with outside connections refused, so a
                           test that passes did not need one.
  the scripts              scripts/ is put on the import path, so tests can call
                           the scripts' own functions.
"""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

import pytest

from elt_env import official

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

THIS_MACHINE = ("127.0.0.1", "::1", "localhost")


def pytest_sessionstart(session):
    if not (official.benchmark_dir() / official.COMPARATOR_FILE).is_file():
        pytest.exit(
            f"The ELT-Bench checkout was not found at {official.benchmark_dir()}.\n"
            "Run scripts/setup_benchmark.sh first: it fetches the benchmark at the pinned commit "
            "into third_party/ (no account needed).", returncode=2)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Refuse every connection that leaves this machine."""
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex

    def refuse_outside(address):
        if isinstance(address, tuple) and address[0] not in THIS_MACHINE:
            raise AssertionError(f"a test tried to connect to {address[0]}; tests must not need the network")

    def connect(self, address, *rest):
        refuse_outside(address)
        return real_connect(self, address, *rest)

    def connect_ex(self, address, *rest):
        refuse_outside(address)
        return real_connect_ex(self, address, *rest)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)


class PlainRenderer:
    """Stands in for a model's prompt format, which needs a tokenizer download."""

    def get_stop_sequences(self):
        return []

    def create_conversation_prefix_with_tools(self, tools, system_prompt):
        return [{"role": "system", "content": system_prompt + "\n\nTOOLS: " + json.dumps([t["name"] for t in tools])}]


@pytest.fixture
def stand_ins(tmp_path, monkeypatch):
    """The stand-in VM, warehouse and Airbyte, and a function that makes group builders wired to them."""
    from types import SimpleNamespace

    import elt_env.env as env_module
    from elt_env.env import EltEnvGroupBuilder
    from elt_env.standins import TASK, StandInAirbyte, StandInDestination, StandInHost, write_stand_in_ground_truth

    monkeypatch.setattr(env_module.tokenizer_utils, "get_tokenizer", lambda model_name: None)
    monkeypatch.setattr(env_module.model_info, "get_recommended_renderer_name", lambda model_name: "plain")
    monkeypatch.setattr(env_module, "get_renderer", lambda name, tokenizer: PlainRenderer())
    host, destination = StandInHost(), StandInDestination()
    airbyte = StandInAirbyte(destination)

    def make_group(task: str = TASK, group_size: int = 2, **options) -> EltEnvGroupBuilder:
        write_stand_in_ground_truth(tmp_path / "gt", task)
        return EltEnvGroupBuilder(task=task, group_size=group_size, model_name="any", host=host, destination=destination,
                                  airbyte=airbyte, ground_truth_dir=tmp_path / "gt", **options)

    return SimpleNamespace(host=host, destination=destination, airbyte=airbyte, make_group=make_group)
