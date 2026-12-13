#!/usr/bin/env bash
# Runs ON the VM. Runs ONE shell command inside a rollout's agent container, the
# way the model's shell tool would, and records what a tool call costs:
# duration, exit code and how much output came back.
#
#   agent_exec.sh <run name> '<command>'
#
# The command runs with /workspace as the working directory. Its full output is
# saved to ~/rollouts/<run>/logs/NNN.out, and one line per command is appended
# to ~/rollouts/<run>/commands.tsv:
#   number, start time (UTC), seconds, exit code, output bytes, command
# Prints the last 60 lines of the output (set TAIL=<n> for more or fewer).
set -uo pipefail

RUN="${1:?run name}"; COMMAND="${2:?command}"
RUN_DIR="$HOME/rollouts/$RUN"
LOG="$RUN_DIR/commands.tsv"

touch "$LOG"   # so the first command of a run does not print "No such file"
number=$(printf '%03d' $(( $(wc -l < "$LOG") + 1 )))
output="$RUN_DIR/logs/$number.out"
started="$(date -u +%H:%M:%S)"
start=$SECONDS
docker exec -w /workspace "agent-$RUN" bash -lc "$COMMAND" > "$output" 2>&1
code=$?
seconds=$((SECONDS - start))
printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$number" "$started" "$seconds" "$code" "$(wc -c < "$output")" \
  "$(printf '%s' "$COMMAND" | tr '\n\t' '  ')" >> "$LOG"

tail -n "${TAIL:-60}" "$output" | cut -c1-400
echo "[command $number: ${seconds}s, exit $code, $(wc -c < "$output") bytes of output]"
