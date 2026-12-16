#!/usr/bin/env bash
# Runs ON the VM (Ubuntu 22.04), not on the laptop.
#
# Installs what the ELT-Bench stack needs before Airbyte itself:
#   - Docker, from Docker's own package repository
#   - the command-line tools the benchmark's setup scripts call
#     (psql to load Postgres, unzip for the data archives, Python for its helpers)
#
# Safe to run again: steps that are already done are skipped.
# Prints how long each step took, because timing the setup is part of the point.
#
# From the laptop, once scripts/vm/ has been copied to ~/elt-env/scripts/vm/ (README, "The real stack"):
#   ssh azureuser@<vm ip> 'elt-env/scripts/vm/install_base.sh'
set -euo pipefail

step() {
  # step "label" command...   runs the command and reports its duration
  local label="$1"; shift
  local start=$SECONDS
  echo "=== $label"
  "$@"
  echo "=== $label: done in $((SECONDS - start)) s"
}

install_packages() {
  sudo apt-get update -y
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
    ca-certificates curl gnupg unzip jq postgresql-client python3-venv python3-pip
}

install_docker() {
  if command -v docker >/dev/null; then
    echo "docker is already installed"
    return
  fi
  # Steps from https://docs.docker.com/engine/install/ubuntu/
  sudo install -m 0755 -d /etc/apt/keyrings
  sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  sudo chmod a+r /etc/apt/keyrings/docker.asc
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc]" \
       "https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
    | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
  sudo apt-get update -y
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
    docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
  # Lets this user run docker without sudo. Takes effect at the next login.
  sudo usermod -aG docker "$USER"
}

check_docker() {
  sudo docker run --rm hello-world | sed -n 2p
}

step "system packages" install_packages
step "docker" install_docker
step "docker can run a container" check_docker

echo
echo "versions:"
docker --version
docker compose version
psql --version
python3 --version

if ! docker info >/dev/null 2>&1; then
  echo
  echo "NOW LOG OUT OF THIS MACHINE AND IN AGAIN, then go on with install_airbyte.sh."
  echo "This user may run docker from the next login on; in this one the next scripts would fail."
fi
