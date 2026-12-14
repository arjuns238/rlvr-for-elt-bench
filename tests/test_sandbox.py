"""The parts of the sandbox that can be checked without Docker.

Running commands in a real container, including stopping one that runs too
long, is checked on the VM by scripts/vm_sandbox_check.py.
"""

from __future__ import annotations

import asyncio
import sys

from elt_env.sandbox import DockerHost, shorten


def test_short_output_is_left_alone():
    assert shorten("all fine", 100) == "all fine"


def test_long_output_keeps_its_start_and_its_end():
    text = "START" + "." * 1000 + "Error: the thing that went wrong"
    cut = shorten(text, 200)
    assert len(cut) == 200
    assert cut.startswith("START") and cut.endswith("the thing that went wrong")
    assert "characters left out" in cut


def test_a_command_on_this_machine_is_run_as_it_is():
    assert DockerHost().argv(["docker", "ps"]) == ["docker", "ps"]


def test_a_command_for_another_machine_is_quoted_once_for_its_shell():
    argv = DockerHost("user@host").argv(["docker", "exec", "c", "bash", "-c", 'echo "a b" > $HOME/x'])
    assert argv[0] == "ssh" and argv[-2] == "user@host"
    # One string for the remote shell, in which the last word is still one word.
    assert argv[-1] == """docker exec c bash -c 'echo "a b" > $HOME/x'"""


def test_run_returns_output_and_exit_code():
    result = asyncio.run(DockerHost().run([sys.executable, "-c", "import sys; print(sys.stdin.read().upper()); sys.exit(3)"],
                                          stdin=b"hello"))
    assert (result.exit_code, result.stdout.strip()) == (3, "HELLO")


def test_run_gives_up_on_a_command_that_does_not_answer():
    result = asyncio.run(DockerHost().run([sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.5))
    assert result.exit_code == 124 and "no answer" in result.stderr
