#!/usr/bin/env bash
# Runs ON the VM. Builds the two container images a rollout can work in.
#
# This is the benchmark's own shared agent image, `elt-swe`, built from its
# Dockerfile without changes: Python 3.11 with dbt (Snowflake, Databricks and
# Redshift adapters), Terraform, the Snowflake connector, the AWS CLI and Postgres
# libraries. The benchmark's per-agent images (Claude, Codex, ...) add only
# that agent's own program on top, which we do not need.
#
# On top of it comes `elt-swe:restricted`, the image rollouts normally run in. It is
# the benchmark's own recipe for its restricted-network mode, also unchanged
# (agents/common/offline-deps.Dockerfile): the same image with the Terraform provider
# for Airbyte and the dbt-utils macros already inside, because a rollout's container
# cannot download them.
#
# Prints how long each build took and the image sizes.
#
# From the laptop, once scripts/vm/ has been copied to ~/elt-env/scripts/vm/ (README, "The real stack"):
#   ssh azureuser@<vm ip> 'elt-env/scripts/vm/build_agent_image.sh'
set -euo pipefail

BENCH_DIR="$HOME/ELT-Bench"
IMAGE="elt-swe"

start=$SECONDS
docker build -t "$IMAGE" "$BENCH_DIR/agents/SWE-agent/docker/elt-swe"
echo "=== image build: done in $((SECONDS - start)) s"
docker image ls "$IMAGE" --format 'image {{.Repository}}: {{.Size}}'
docker run --rm "$IMAGE" sh -c 'terraform version | head -1; dbt --version | grep -E "installed|snowflake" | head -3; python --version'

start=$SECONDS
docker build --build-arg BASE_IMAGE="$IMAGE" -f "$BENCH_DIR/agents/common/offline-deps.Dockerfile" \
  -t "$IMAGE:restricted" "$BENCH_DIR/agents/common"
echo "=== restricted image build: done in $((SECONDS - start)) s"
docker image ls "$IMAGE:restricted" --format 'image {{.Repository}}:{{.Tag}}: {{.Size}}'
# With no network at all, the provider and the macros must already be there.
docker run --rm --network none --entrypoint sh "$IMAGE:restricted" -c 'ls /opt/elt/terraform-providers /opt/elt/dbt_utils | head -8'
