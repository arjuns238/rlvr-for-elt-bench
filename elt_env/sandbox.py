"""Run a rollout's commands inside its Docker container.

The container runs on the machine that also runs Airbyte and the task's source
databases (the VM). This code can run on that machine, or on another one and
reach it over SSH. Running it elsewhere keeps the grading credentials off the
machine where model-written commands execute.

`DockerSandbox` implements the Tinker cookbook's `SandboxInterface`
(tinker_cookbook/sandbox/sandbox_interface.py), so the cookbook's tool-calling
loop can use it like its own sandboxes.
"""

from __future__ import annotations

import asyncio
import shlex
from dataclasses import dataclass
from typing import Sequence

from tinker_cookbook.sandbox.sandbox_interface import SandboxResult

DEFAULT_MAX_OUTPUT_BYTES = 128 * 1024

# Exit codes `timeout` uses when it had to stop the command: 124 after the
# polite signal, 137 when it had to kill it.
TIMEOUT_EXIT_CODES = (124, 137)


def shorten(text: str, limit: int) -> str:
    """Cut long output down to `limit` characters, keeping the start and the end.

    The end is kept because that is where tools such as Terraform and dbt print
    the error.
    """
    if len(text) <= limit:
        return text
    note = f"\n[... {len(text) - limit} characters left out ...]\n"
    head = (limit - len(note)) // 2
    tail = limit - len(note) - head
    if head <= 0 or tail <= 0:
        return text[:limit]
    return text[:head] + note + text[-tail:]


@dataclass(frozen=True)
class HostResult:
    exit_code: int
    stdout: str
    stderr: str


@dataclass(frozen=True)
class DockerHost:
    """The machine whose Docker runs the rollouts' containers.

    With `ssh_target` empty that is this machine. Otherwise it is a login such
    as "azureuser@203.0.113.7", and every command is sent there over SSH. The
    SSH options reuse one connection, so each command does not pay for a new
    login.
    """
    ssh_target: str = ""
    ssh_options: tuple[str, ...] = (
        "-o", "BatchMode=yes",
        "-o", "ControlMaster=auto", "-o", "ControlPath=~/.ssh/elt-env-%C", "-o", "ControlPersist=600",
    )

    def argv(self, command: Sequence[str]) -> list[str]:
        """The local command line that runs `command` on the host."""
        if not self.ssh_target:
            return list(command)
        # ssh hands the remote shell one string, so quote the words once here.
        return ["ssh", *self.ssh_options, self.ssh_target, shlex.join(command)]

    async def run(self, command: Sequence[str], stdin: bytes | None = None,
                  timeout: float | None = None) -> HostResult:
        """Run `command` on the host and wait for it.

        If it is still running after `timeout` seconds, the local process is
        stopped and exit code 124 is returned. That does not stop anything the
        command started on the host, so callers that need a hard limit on the
        host side must build one into the command (see `DockerSandbox.run_command`).
        """
        process = await asyncio.create_subprocess_exec(
            *self.argv(command),
            stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(process.communicate(stdin), timeout)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            return HostResult(124, "", f"no answer from the host after {timeout:.0f} s")
        return HostResult(process.returncode or 0, out.decode(errors="replace"), err.decode(errors="replace"))


# Runs inside the container, with the number of bytes to keep as its argument. The command text
# arrives on standard input and is saved to a file first, for two reasons: a command of any length
# works, and the command itself gets an empty standard input instead of the rest of its own text.
#
# Of what the command prints, only the start and the end leave the container. Without that, a command
# that prints without end would fill the memory of the process that trains, which reads it all.
# The start is passed on as it comes, so it is not lost if the output never ends.
KEEP_START_AND_END = r"""
import os, sys
keep = left = int(sys.argv[1])
end = b""
while piece := os.read(0, 65536):
    sys.stdout.buffer.write(piece[:left])
    sys.stdout.buffer.flush()
    end = (end + piece[left:])[-keep:]
    left -= min(left, len(piece))
sys.stdout.buffer.write(end)
"""
RUN_SCRIPT_FROM_STDIN = r"""
dir=$(mktemp -d) && cat > "$dir/command" && mkfifo "$dir/out" "$dir/err" || exit 1
keep() { trap '' TERM; python3 -I -S -c '""" + KEEP_START_AND_END + r"""' "$1"; }
keep "$1" < "$dir/out" & out=$!
keep "$1" < "$dir/err" >&2 & err=$!
trap : TERM         # at the time limit all of this is told to stop; the end of the output is still passed on
bash "$dir/command" < /dev/null > "$dir/out" 2> "$dir/err"; code=$?
# The output ends when nothing holds it open any more. Something the command left running in the
# background may hold it for long, so wait two seconds at most.
for _ in $(seq 40); do
  kill -0 "$out" 2>/dev/null || kill -0 "$err" 2>/dev/null || break
  sleep 0.05
done
rm -rf "$dir"
exit $code
"""


class DockerSandbox:
    """One running container, as the cookbook's `SandboxInterface`."""

    def __init__(self, host: DockerHost, container: str, workdir: str = "/workspace"):
        self.host = host
        self.container = container
        self.workdir = workdir

    @property
    def sandbox_id(self) -> str:
        return self.container

    async def send_heartbeat(self, timeout: int = 30) -> None:
        """Nothing to do: the container stays up until `cleanup` removes it."""

    async def run_command(self, command: str, workdir: str | None = None, timeout: int = 60,
                          max_output_bytes: int | None = None) -> SandboxResult:
        """Run a shell command in the container, for at most `timeout` seconds.

        The limit is enforced inside the container by `timeout`, which stops the
        command and everything it started. Stopping only our end of the
        connection would leave the command running there. A command that hits
        the limit returns normally, with a note in stderr, so the model can
        read what happened and carry on.
        """
        limit = max_output_bytes or DEFAULT_MAX_OUTPUT_BYTES
        in_container = ["docker", "exec", "-i", "-w", workdir or self.workdir, self.container,
                        "timeout", "--kill-after=5", str(timeout), "bash", "-c", RUN_SCRIPT_FROM_STDIN, "bash", str(limit)]
        # The extra 30 s is only a backstop for a lost connection.
        result = await self.host.run(in_container, stdin=command.encode(), timeout=timeout + 30)
        stderr = result.stderr
        if result.exit_code in TIMEOUT_EXIT_CODES:
            stderr += f"\n[the command was stopped after the {timeout} s limit]"
        return SandboxResult(stdout=shorten(result.stdout, limit), stderr=shorten(stderr, limit),
                             exit_code=result.exit_code)

    async def read_file(self, path: str, max_bytes: int | None = None, timeout: int = 60) -> SandboxResult:
        reader = ["cat", "--", path] if max_bytes is None else ["head", "-c", str(max_bytes), "--", path]
        result = await self.host.run(["docker", "exec", self.container, *reader], timeout=timeout)
        return SandboxResult(stdout=result.stdout, stderr=result.stderr, exit_code=result.exit_code)

    async def write_file(self, path: str, content: str | bytes, executable: bool = False,
                         timeout: int = 60) -> SandboxResult:
        data = content.encode() if isinstance(content, str) else content
        script = 'mkdir -p "$(dirname "$1")" && cat > "$1"' + (' && chmod +x "$1"' if executable else "")
        result = await self.host.run(["docker", "exec", "-i", self.container, "sh", "-c", script, "sh", path],
                                     stdin=data, timeout=timeout)
        return SandboxResult(stdout=result.stdout, stderr=result.stderr, exit_code=result.exit_code)

    async def cleanup(self) -> None:
        """Remove the container. Never raises: cleanup runs after failures too."""
        try:
            await self.host.run(["docker", "rm", "-f", self.container], timeout=60)
        except Exception:
            pass
