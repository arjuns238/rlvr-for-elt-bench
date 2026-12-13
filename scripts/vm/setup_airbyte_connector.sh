#!/usr/bin/env bash
# Runs ON the VM, after start_sources.sh and push_snowflake_credential.sh.
#
# Uses the benchmark's own two helpers, unchanged:
#   setup/setup_airbyte.py  publishes the benchmark's custom REST API connector
#                           in Airbyte and records Airbyte's login, workspace id
#                           and the connector's id
#   setup/write_config.py   writes one input folder per task (inputs/<task>/)
#                           with the config.yaml the agent is given
#
# The first helper needs Airbyte's first-login page to have been filled in (the
# benchmark's README says to do that by hand in a browser: "Set your username").
# This script does the same thing through Airbyte's API: it sets a placeholder
# email, which is only a local login name, and turns usage-data collection off.
#
# Prints the generated config for one task with every secret masked.
#
# From the laptop:
#   scp scripts/vm/setup_airbyte_connector.sh azureuser@<vm ip>:~/
#   ssh azureuser@<vm ip> 'bash ~/setup_airbyte_connector.sh human_resources'
set -euo pipefail

TASK="${1:-human_resources}"
BENCH_DIR="$HOME/ELT-Bench"
VENV="$HOME/elt-venv"
AIRBYTE_EMAIL="admin@example.com"
AIRBYTE_URL="http://localhost:8000"

export DO_NOT_TRACK=1

step() {
  local label="$1"; shift
  local start=$SECONDS
  echo "=== $label"
  "$@"
  echo "=== $label: done in $((SECONDS - start)) s"
}

airbyte_password() {
  # Airbyte's generated admin password, read from its own secret store.
  # Only ever captured in a variable; never printed.
  sudo -n docker exec airbyte-abctl-control-plane \
    kubectl --kubeconfig=/etc/kubernetes/admin.conf -n airbyte-abctl \
    get secret airbyte-auth-secrets -o jsonpath='{.data.instance-admin-password}' | base64 -d
}

airbyte_api() {
  # airbyte_api <path> [extra curl arguments]. The login is passed on standard
  # input so that the password does not appear in the process list.
  local path="$1"; shift
  printf 'user = "%s:%s"\n' "$AIRBYTE_EMAIL" "$(airbyte_password)" \
    | curl -sf -K - -H 'Content-Type: application/json' "$@" "$AIRBYTE_URL/api/v1/$path"
}

first_login() {
  # Output is discarded because this command also prints Airbyte's password.
  abctl local credentials --email "$AIRBYTE_EMAIL" >/dev/null 2>&1
  if [ "$(airbyte_api instance_configuration | jq -r .initialSetupComplete)" = "true" ]; then
    echo "first-login setup was already done"
    return
  fi
  airbyte_api instance_configuration/setup -X POST -d '{
    "email": "'"$AIRBYTE_EMAIL"'",
    "anonymousDataCollection": false,
    "initialSetupComplete": true,
    "displaySetupWizard": false,
    "organizationName": "elt-bench"
  }' | jq '{initialSetupComplete, defaultOrganizationEmail, trackingStrategy}'
}

publish_connector() {
  (cd "$BENCH_DIR" && "$VENV/bin/python" setup/setup_airbyte.py)
}

write_task_inputs() {
  (cd "$BENCH_DIR/setup" && "$VENV/bin/python" write_config.py --destination snowflake)
  echo "task input folders written: $(ls "$BENCH_DIR/inputs" | wc -l)"
}

show_task_input() {
  echo "--- files the agent is given for $TASK"
  ls "$BENCH_DIR/inputs/$TASK"
  echo "--- config.yaml (secrets masked)"
  sed -E 's/^( *(password|AWS_SECRET_ACCESS_KEY): ).*/\1<masked>/' "$BENCH_DIR/inputs/$TASK/config.yaml"
}

step "airbyte first-login setup" first_login
step "publish the custom connector" publish_connector
step "write task inputs" write_task_inputs
step "what the agent is given" show_task_input
