#!/usr/bin/env bash
# Runs ON the VM. Builds the container image the agent works in.
#
# This is the benchmark's own shared agent image, `elt-swe`, built from its
# Dockerfile without changes: Python 3.11 with dbt (Snowflake, Databricks and
# Redshift adapters), Terraform, the Snowflake connector, the AWS CLI and psql
# libraries. The benchmark's per-agent images (Claude, Codex, ...) add only
# that agent's own program on top, which we do not need.
#
# Prints how long the build took and the image size.
#
# From the laptop:
#   scp scripts/vm/build_agent_image.sh azureuser@<vm ip>:~/
#   ssh azureuser@<vm ip> 'bash ~/build_agent_image.sh'
set -euo pipefail

BENCH_DIR="$HOME/ELT-Bench"
IMAGE="elt-swe"

start=$SECONDS
docker build -t "$IMAGE" "$BENCH_DIR/agents/SWE-agent/docker/elt-swe"
echo "=== image build: done in $((SECONDS - start)) s"
docker image ls "$IMAGE" --format 'image {{.Repository}}: {{.Size}}'
docker run --rm "$IMAGE" sh -c 'terraform version | head -1; dbt --version | grep -E "installed|snowflake" | head -3; python --version'
