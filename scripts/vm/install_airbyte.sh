#!/usr/bin/env bash
# Runs ON the VM, after install_base.sh. Installs Airbyte at the version the benchmark pins.
#
# Why these versions:
#   - ELT-Bench says "Airbyte 1.5.1 runs locally through abctl" (REPRODUCE.md).
#   - Airbyte 1.5.1 is Helm chart version 1.5.1 in Airbyte's older ("V1") chart repository
#     (checked in https://airbytehq.github.io/helm-charts/index.yaml on 2026-12-12).
#   - abctl 0.30.0 and later default to the newer V2 charts, so this pins v0.29.0,
#     the last release before that change.
#   - Airbyte's docs say versions before 2.3 need the MinIO image overridden; that is
#     the values file below.
#
# Low-resource mode is deliberately NOT used: it disables the Connector Builder, which
# the benchmark's setup uses to publish its custom REST API source.
#
# What IS taken from low-resource mode: the settings that make sync jobs reserve no
# CPU or memory up front. Found in the first dry run (2026-12-13): with Airbyte's
# defaults a Postgres sync job reserves 4 CPUs (2 + 1 + 1), and on a 4-CPU machine
# where Airbyte itself reserves 1, that job waits forever ("Insufficient cpu"). The
# settings below are the ones abctl v0.29.0 applies for --low-resource-mode
# (internal/helm/airbyte_values.go), minus the line that turns the Connector Builder
# off. They change how jobs are scheduled, not what they do.
#
# Airbyte's docs say the install can take up to 30 minutes.
# Safe to run again. Prints how long each step took and the memory in use at the end.
#
# From the laptop, once scripts/vm/ has been copied to ~/elt-env/scripts/vm/ (README, "The real stack"):
#   ssh azureuser@<vm ip> 'elt-env/scripts/vm/install_airbyte.sh'
set -euo pipefail

if ! docker info >/dev/null 2>&1; then
  echo "this login may not run docker. If install_base.sh has just run, log out of this machine and in again, then run this again." >&2
  exit 1
fi

ABCTL_VERSION="v0.29.0"
AIRBYTE_CHART_VERSION="1.5.1"
AIRBYTE_PORT=8000
WORK_DIR="$HOME/airbyte-install"

export DO_NOT_TRACK=1   # abctl sends usage telemetry to Airbyte unless this is set

step() {
  local label="$1"; shift
  local start=$SECONDS
  echo "=== $label"
  "$@"
  echo "=== $label: done in $((SECONDS - start)) s"
}

install_abctl() {
  if command -v abctl >/dev/null && abctl version 2>/dev/null | grep -q "${ABCTL_VERSION#v}"; then
    echo "abctl $ABCTL_VERSION is already installed"
    return
  fi
  local name="abctl-${ABCTL_VERSION}-linux-amd64"
  curl -fsSL -o "$WORK_DIR/$name.tar.gz" \
    "https://github.com/airbytehq/abctl/releases/download/${ABCTL_VERSION}/$name.tar.gz"
  tar -xzf "$WORK_DIR/$name.tar.gz" -C "$WORK_DIR"
  sudo install -m 0755 "$WORK_DIR/$name/abctl" /usr/local/bin/abctl
  abctl version
}

write_values() {
  cat > "$WORK_DIR/values.yaml" <<'EOF'
# Required for Airbyte versions before 2.3 (Airbyte docs, abctl page).
minio:
  image:
    repository: airbyte/minio

# Sync, check and discover jobs reserve no CPU or memory up front (see the top of install_airbyte.sh).
global:
  jobs:
    resources:
      requests:
        cpu: 0
        memory: 0
server:
  env_vars:
    JOB_RESOURCE_VARIANT_OVERRIDE: lowresource
workload-launcher:
  env_vars:
    CHECK_JOB_MAIN_CONTAINER_CPU_REQUEST: "0"
    CHECK_JOB_MAIN_CONTAINER_MEMORY_REQUEST: "0"
    DISCOVER_JOB_MAIN_CONTAINER_CPU_REQUEST: "0"
    DISCOVER_JOB_MAIN_CONTAINER_MEMORY_REQUEST: "0"
    SPEC_JOB_MAIN_CONTAINER_CPU_REQUEST: "0"
    SPEC_JOB_MAIN_CONTAINER_MEMORY_REQUEST: "0"
    SIDECAR_MAIN_CONTAINER_CPU_REQUEST: "0"
    SIDECAR_MAIN_CONTAINER_MEMORY_REQUEST: "0"
EOF
}

install_airbyte() {
  # After the first install, Airbyte's database folder belongs to the database's own
  # user. abctl has to read it before changing an existing installation, so re-runs
  # go through sudo, keeping HOME so that abctl finds the installation it made.
  local as_root=()
  if [ -d "$HOME/.airbyte/abctl/data/airbyte-volume-db/pgdata" ]; then
    as_root=(sudo env "HOME=$HOME" "PATH=$PATH" "DO_NOT_TRACK=1")
  fi
  "${as_root[@]}" abctl local install \
    --chart-version "$AIRBYTE_CHART_VERSION" \
    --values "$WORK_DIR/values.yaml" \
    --port "$AIRBYTE_PORT" \
    --no-browser
  # Hand back the small files sudo may have rewritten, so later commands work without it.
  sudo chown "$(id -u):$(id -g)" "$HOME/.airbyte/abctl"/*.kubeconfig 2>/dev/null || true
}

report() {
  abctl local status || true
  echo "--- memory"
  free -h | sed -n 1,2p
  echo "--- containers"
  docker stats --no-stream --format 'table {{.Name}}\t{{.MemUsage}}\t{{.CPUPerc}}'
  echo "--- disk"
  df -h / | tail -1
}

mkdir -p "$WORK_DIR"
step "abctl $ABCTL_VERSION" install_abctl
step "values file" write_values
step "airbyte $AIRBYTE_CHART_VERSION" install_airbyte
step "status and resource use" report
