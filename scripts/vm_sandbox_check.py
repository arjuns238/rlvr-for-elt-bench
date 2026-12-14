"""Check the Docker sandbox against a real container on the VM.

Starts a throwaway container from the agent image, runs a handful of commands
through elt_env.sandbox.DockerSandbox, prints what came back, and removes the
container. Touches nothing else: no warehouse, no Airbyte.

What it checks:
  - a plain command returns its output and exit code
  - a command with quotes, a heredoc and a dollar sign arrives unchanged
  - a command gets an empty standard input (it does not swallow its own text)
  - a command that runs past its limit is stopped inside the container, and
    nothing it started is left running
  - long output is cut down, keeping its end
  - a file can be written and read back

Usage:
    uv run python scripts/vm_sandbox_check.py --host azureuser@<ip>
"""

from __future__ import annotations

import argparse
import asyncio
import time

from elt_env.sandbox import DockerHost, DockerSandbox

CONTAINER = "elt-env-sandbox-check"


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--host", required=True, help="SSH login of the machine running Docker")
    args = parser.parse_args()
    host = DockerHost(ssh_target=args.host)

    await host.run(["docker", "rm", "-f", CONTAINER])
    started = await host.run(["docker", "run", "-d", "--init", "--name", CONTAINER, "-w", "/tmp", "elt-swe", "sleep", "infinity"])
    if started.exit_code != 0:
        raise SystemExit(f"could not start a container: {started.stderr}")
    sandbox = DockerSandbox(host, CONTAINER, workdir="/tmp")
    failures = 0

    def check(label: str, passed: bool, detail: str = "") -> None:
        nonlocal failures
        failures += not passed
        print(f"  {'ok  ' if passed else 'FAIL'}  {label}" + (f"   {detail}" if detail else ""))

    try:
        result = await sandbox.run_command("echo hello; exit 7")
        check("plain command", (result.stdout.strip(), result.exit_code) == ("hello", 7), repr(result))

        tricky = "cat > note.txt <<'END'\nit's \"quoted\" and costs $5 & more\nEND\ncat note.txt"
        result = await sandbox.run_command(tricky)
        check("quotes, heredoc and dollar sign arrive unchanged",
              result.stdout.strip() == "it's \"quoted\" and costs $5 & more", repr(result.stdout))

        result = await sandbox.run_command("cat; echo after")
        check("the command's standard input is empty", result.stdout.strip() == "after", repr(result.stdout))

        began = time.monotonic()
        result = await sandbox.run_command("sleep 300 & sleep 300", timeout=5)
        took = time.monotonic() - began
        check("a command past its limit is stopped", result.exit_code in (124, 137) and took < 30,
              f"exit {result.exit_code} after {took:.0f} s; stderr ends {result.stderr.strip()[-60:]!r}")
        left = await sandbox.run_command("ps -eo stat,args | grep -c '[s]leep 300' || true")
        check("nothing it started is left, running or dead", left.stdout.strip() == "0",
              f"'sleep 300' entries in the process list: {left.stdout.strip()}")

        result = await sandbox.run_command("seq 1 100000; echo THE-END", max_output_bytes=2000)
        check("long output is cut, keeping its end",
              len(result.stdout) <= 2000 and result.stdout.rstrip().endswith("THE-END"), f"{len(result.stdout)} characters")

        await sandbox.write_file("/tmp/deep/folder/file.txt", "written\n")
        result = await sandbox.read_file("/tmp/deep/folder/file.txt")
        check("a file can be written and read back", result.stdout == "written\n", repr(result.stdout))
    finally:
        await sandbox.cleanup()
        names = (await host.run(["docker", "ps", "-a", "--format", "{{.Names}}"])).stdout.split()
        check("the container is removed afterwards", CONTAINER not in names)
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    asyncio.run(main())
