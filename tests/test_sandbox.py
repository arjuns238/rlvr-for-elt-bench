"""The parts of the sandbox that can be checked without Docker.

Running commands in a real container, including stopping one that runs too
long, is checked on the VM by scripts/vm_sandbox_check.py.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys

import time

import pytest

from elt_env.sandbox import RUN_SCRIPT_FROM_STDIN, DockerHost, shorten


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


# ---------------------------------------------------------------------------
# What runs inside the container (RUN_SCRIPT_FROM_STDIN), here without one
# ---------------------------------------------------------------------------

def in_container(command: str, keep: int = 1000, limit: int = 20):
    """Run a command the way DockerSandbox does, with this machine in place of the container."""
    started = time.monotonic()
    result = asyncio.run(DockerHost().run(["timeout", "--kill-after=5", str(limit), "bash", "-c", RUN_SCRIPT_FROM_STDIN, "bash", str(keep)],
                                          stdin=command.encode(), timeout=60))
    return result, time.monotonic() - started


def test_a_commands_output_errors_and_exit_code_come_back_as_they_are():
    result, _ = in_container("echo out; echo err >&2; cat; exit 7")
    assert (result.exit_code, result.stdout, result.stderr) == (7, "out\n", "err\n")


@pytest.mark.parametrize("stream", ["1", "2"])
def test_of_a_long_output_only_the_start_and_the_end_leave_the_container(stream):
    result, _ = in_container(f"(echo START; head -c 30000000 /dev/zero | tr '\\0' x; echo END) >&{stream}")
    got = result.stdout if stream == "1" else result.stderr
    assert got.startswith("START\nxxx") and got.endswith("xxxEND\n") and len(got) == 2000
    assert result.exit_code == 0


def test_an_output_of_exactly_what_is_kept_is_complete():
    for size in (999, 1000, 1001, 1999, 2000):
        assert len(in_container(f"head -c {size} /dev/zero | tr '\\0' x")[0].stdout) == size


def test_a_command_stopped_at_its_limit_still_shows_the_end_of_what_it_printed():
    result, took = in_container("echo START; head -c 5000 /dev/zero | tr '\\0' x; echo; echo LAST; sleep 30", limit=1)
    assert result.exit_code == 124 and took < 6
    assert result.stdout.startswith("START") and result.stdout.endswith("LAST\n")


def test_a_command_that_prints_without_end_is_stopped_at_its_limit_and_stays_small():
    result, took = in_container("yes", limit=1)
    assert result.exit_code == 124 and took < 6 and len(result.stdout) == 2000


def test_something_left_running_in_the_background_does_not_hold_up_the_answer():
    """The script answers about two seconds after the command itself has ended, with what was printed until then."""
    script = ["timeout", "20", "bash", "-c", RUN_SCRIPT_FROM_STDIN, "bash", "1000"]
    started = time.monotonic()
    process = subprocess.Popen(script, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    process.stdin.write(b"sleep 15 & echo started")
    process.stdin.close()
    assert process.stdout.readline() == b"started\n" and process.wait() == 0
    assert time.monotonic() - started < 10
